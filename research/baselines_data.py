"""Rebuild 100 ms ten-level books from the CC0 recording huggingface.co/datasets/Fahri-5/updown-5m-polymarket-raw,
in the same day format as ``pmlob.prep``. Used only by ``baselines.py``; LOBformer's own books come from PMData.

Books and trades are placed at the exchange's own timestamps, not the recorder's: after NEX went live the recorder fell
behind the feed (median 0.17 s on 17 December, 2.5 s at worst), which would have handed every method stale prices.
Two differences from the PMData pipeline: Bitcoin's price is Binance's, 0.3 s late, because the recording has no Chainlink
prices on some days; and results and fees come from Polymarket's public market records.

    python baselines_data.py outcomes work/outcomes.json
    python baselines_data.py day 2026-12-13 work        (one day: a 1 to 9 GB download, deleted afterwards)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pmlob.book import replay  # noqa: E402
from pmlob.flow import BINANCE_DELAY_US, binance_day, flow_arrays  # noqa: E402

URL = "https://huggingface.co/datasets/Fahri-5/updown-5m-polymarket-raw/resolve/main/polymarket/{}.parquet"
STEPS, MARKETS = 3000, 288
COLUMNS = ["exchangeTimestampMs", "askPrice", "askSize", "bidPrice", "bidSize", "bestAsk", "bestBid"]


def outcomes(dest: str) -> None:
    """{market start: [Up won (1, 0, or -1 if unknown), taker fee rate, market id]} from Polymarket's public API."""
    days = [d for a, b in (("2026-10-17", "2026-11-09"), ("2026-11-19", "2026-12-24")) for d in np.arange(a, b, dtype="datetime64[D]")]
    starts = [int(d.astype("datetime64[s]").astype(int)) + 300 * k for d in days for k in range(MARKETS)]

    def get(some):
        query = "&".join(f"slug=btc-updown-5m-{s}" for s in some)
        request = urllib.request.Request(f"https://gamma-api.polymarket.com/markets?{query}&closed=true&limit=100", headers={"User-Agent": "curl/8"})
        for attempt in range(6):
            try:
                return json.load(urllib.request.urlopen(request, timeout=60))
            except OSError:
                time.sleep(1 + 2 * attempt)
        return []

    out = {}
    with ThreadPoolExecutor(8) as pool:
        for got in pool.map(get, [starts[i:i + 20] for i in range(0, len(starts), 20)]):
            for m in got:
                up = json.loads(m["outcomePrices"])[0]
                out[int(m["slug"].split("-")[-1])] = ({"1": 1, "0": 0}.get(up, -1), (m.get("feeSchedule") or {}).get("rate"), m["conditionId"])
    Path(dest).write_text(json.dumps(out))


def _ticks(x) -> np.ndarray:
    return np.rint(np.nan_to_num(np.asarray(x, float), nan=-0.001) * 1000).astype(np.int16)


def _changes(d: pl.DataFrame, base: int) -> tuple:
    c = {k: d[k].to_numpy().astype(float) for k in COLUMNS[1:]}
    ask = ~np.isnan(c["askPrice"])  # each row changes one ask level or one bid level
    return ((d["exchangeTimestampMs"].to_numpy() - base).astype(np.int32), np.where(ask, _ticks(c["askPrice"]), _ticks(c["bidPrice"])),
            np.where(ask, np.nan_to_num(c["askSize"]), np.nan_to_num(c["bidSize"])).astype(np.float32), ask, _ticks(c["bestAsk"]), _ticks(c["bestBid"]))


def read(path: Path, base: int, opens: dict):
    """The Up book's level changes and snapshots, and all trades. ``opens``: market id to its start in ms.

    A snapshot carries the time of the last change to the book, which can be before the market opens; it counts from the open.
    """
    f, changes, books, trades, lags = pq.ParquetFile(path), [], [], [], []
    for g in range(f.metadata.num_row_groups):
        d = pl.from_arrow(f.read_row_group(g, columns=COLUMNS + ["receivedTimestampMs", "eventType", "outcome", "conditionId", "asks", "bids", "tradeSide", "tradeSize"], use_threads=False))
        up = d.filter(pl.col("outcome") == "UP")
        # A market's last updates can be stamped just after the next one has opened, so rows are matched to markets by id
        opened = pl.col("conditionId").replace_strict(opens, default=None, return_dtype=pl.Int64)
        part = up.filter((pl.col("eventType") == "price_change") & (pl.col("exchangeTimestampMs") // 300_000 * 300_000 == opened))
        if len(part):
            changes.append(_changes(part, base))
            lags.append((part["receivedTimestampMs"] - part["exchangeTimestampMs"]).to_numpy()[::20])
        for t, market, asks, bids in up.filter(pl.col("eventType") == "book").select("exchangeTimestampMs", "conditionId", "asks", "bids").iter_rows():
            if market in opens:
                books.append((max(t, opens[market]) - base, asks or [], bids or []))
        part = d.filter(pl.col("eventType") == "last_trade_price")
        if len(part):
            trades.append(part.select("exchangeTimestampMs", "outcome", "tradeSide", "tradeSize"))
    changes = [np.concatenate(x) for x in zip(*changes)]  # peaks at about 4 GB on the busiest days
    if (np.diff(changes[0]) >= 0).all():
        order = slice(None)
    else:
        order = np.argsort(changes[0], kind="stable")
    lag = np.percentile(np.concatenate(lags), [50, 90, 99])
    print("recorder behind the exchange by (median, 90%, 99%, ms):", lag.round(), flush=True)
    changes = [x[order] for x in changes]
    return changes, sorted(books, key=lambda r: r[0]), pl.concat(trades)


def rebuild_day(changes, books):
    """(markets, STEPS, 40) book samples, which markets have data, and the share of best prices that match the feed."""
    t, px, sz, is_ask, best_ask, best_bid = changes
    snap = np.array([b[0] for b in books])
    out, have, checks = np.zeros((MARKETS, STEPS, 40), np.float32), np.zeros(MARKETS, bool), np.zeros(5, int)
    out[..., 0::2] = -1
    for k in range(MARKETS):
        lo = 300_000 * k
        i, j = np.searchsorted(t, [lo, lo + 300_000])
        a, b = np.searchsorted(snap, [lo, lo + 300_000])
        if j - i < 100 or a == b:
            continue
        shots, n = books[a:b], b - a
        when, kind = np.concatenate([snap[a:b], t[i:j]]).astype(np.int64), np.r_[np.zeros(n, np.int8), np.ones(j - i, np.int8)]
        order = np.argsort(when, kind="stable")
        put = lambda x: np.concatenate([np.zeros(n, x.dtype), x[i:j]])[order]
        levels = []
        for side in (1, 2):
            count = np.zeros(len(when), np.int64)
            count[:n] = [len(s[side]) for s in shots]
            flat = [level for s in shots for level in s[side]]
            levels += [np.r_[0, np.cumsum(count[order])], np.array([round(x["price"] * 1000) for x in flat], np.int32), np.array([x["size"] for x in flat], float)]
        out[k], c = replay(when[order], kind[order], put(px).astype(np.int32), put(sz).astype(float), put(is_ask), put(best_ask).astype(np.int32),
                           put(best_bid).astype(np.int32), *levels, lo + 100 * np.arange(1, STEPS + 1, dtype=np.int64))
        checks += c
        have[k] = True
    return out, have, checks[1:3] / checks[0]


def day(name: str, work: str) -> None:
    began, work, base = time.time(), Path(work), int(np.datetime64(name, "ms").astype(int))
    raw = work / f"{name}.parquet"
    if not raw.exists():
        subprocess.run(["curl", "-sSfL", "--retry", "4", "-o", raw, URL.format(name)], check=True)
    result = json.loads((work / "outcomes.json").read_text())
    changes, books, trades = read(raw, base, {v[2]: 1000 * int(k) for k, v in result.items()})
    book, have, match = rebuild_day(changes, books)
    starts = base // 1000 + 300 * np.arange(MARKETS)
    start = pl.col("exchangeTimestampMs") // 300_000 * 300
    trades = trades.select(market_slug=pl.format("btc-updown-5m-{}", start), local_timestamp=pl.col("exchangeTimestampMs") * 1000,
                           outcome=pl.when(pl.col("outcome") == "UP").then(pl.lit("yes")).otherwise(pl.lit("no")), side="tradeSide", size="tradeSize")
    flow = flow_arrays(name, [(f"btc-updown-5m-{s}", int(s) * 1_000_000) for s in starts], trades, cache=work / "binance")
    coin = binance_day(name, work / "binance")
    grid = base * 1000 + 100_000 * np.arange(1, MARKETS * STEPS + 1)
    spot = coin["price"].to_numpy()[np.clip(np.searchsorted(coin["t"].to_numpy() + BINANCE_DELAY_US, grid, "right") - 1, 0, None)]
    total, i = np.r_[0, np.cumsum(spot)], np.arange(1, len(spot) + 1)
    average = (total[i] - total[np.maximum(i - 600, 0)]) / np.minimum(i, 600)
    spot, twap, strike = spot.reshape(MARKETS, STEPS), average.reshape(MARKETS, STEPS), np.r_[spot[0], average[STEPS - 1:-1:STEPS]]
    won = np.array([result.get(str(s), (-1,))[0] for s in starts], np.int8)
    (work / "days").mkdir(exist_ok=True)
    np.savez(work / "days" / f"{name}.npz", book=book[have], spot=spot[have], twap=twap[have], strike=strike[have], final=twap[have][:, -1],
             start=starts[have], won=won[have], flow=flow[have])
    raw.unlink()
    print(name, "%.0f s" % (time.time() - began), "markets", have.sum(), "best ask and bid match the feed:", match.round(4), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PMLOB_BINANCE_BASE", "https://data.binance.vision")
    {"outcomes": outcomes, "day": day}[sys.argv[1]](*sys.argv[2:])
