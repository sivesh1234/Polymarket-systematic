"""Event files for the market making study: every change and trade in the Up book, in exchange order.

Source: the CC0 recording huggingface.co/datasets/Fahri-5/updown-5m-polymarket-raw (the same one ``baselines_data.py`` uses).
Up and Down share one book on Polymarket, so a Down trade at p is stored as an Up trade at 1 - p.

    python mm_data.py 2026-12-13 work        (one day: a 1 to 9 GB download, deleted afterwards)
"""
from __future__ import annotations

import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

URL = "https://huggingface.co/datasets/Fahri-5/updown-5m-polymarket-raw/resolve/main/polymarket/{}.parquet"
CHANGE, TRADE, CLEAR = 0, 1, 2
FIELDS = dict(t=np.int32, kind=np.int8, px=np.int16, sz=np.float32, ask=np.bool_)
COLUMNS = ["exchangeTimestampMs", "eventType", "outcome", "conditionId", "askPrice", "askSize", "bidPrice", "bidSize", "asks", "bids",
           "tradePrice", "tradeSize", "tradeSide"]


def outcomes(day: str) -> dict:
    """{market id: (start in seconds, Up won: 1, 0 or -1)} from Polymarket's public records."""
    base, out = int(np.datetime64(day, "s").astype(int)), {}
    slugs = [f"btc-updown-5m-{base + 300 * k}" for k in range(288)]
    for i in range(0, 288, 20):
        q = "&".join(f"slug={s}" for s in slugs[i:i + 20])
        request = urllib.request.Request(f"https://gamma-api.polymarket.com/markets?{q}&closed=true&limit=100", headers={"User-Agent": "curl/8"})
        for attempt in range(6):
            try:
                got = json.load(urllib.request.urlopen(request, timeout=60))
                break
            except OSError:
                time.sleep(1 + 2 * attempt)
        for m in got:
            out[m["conditionId"]] = (int(m["slug"].split("-")[-1]), {"1": 1, "0": 0}.get(json.loads(m["outcomePrices"])[0], -1))
    return out


def day(name: str, work: str) -> None:
    late, began, work, base = 0, time.time(), Path(work), int(np.datetime64(name, "ms").astype(int))
    dest = work / "ev" / name
    if (dest / "index.npz").exists():
        return
    known = outcomes(name)
    raw = work / f"{name}.parquet"
    if not raw.exists():
        with urllib.request.urlopen(URL.format(name), timeout=300) as r, open(work / f"{name}.part", "wb") as f:
            shutil.copyfileobj(r, f, 1 << 22)
            size = int(r.headers.get("Content-Length") or 0)
        if size and (work / f"{name}.part").stat().st_size != size:
            raise OSError(f"{name}: the download was cut short")
        (work / f"{name}.part").rename(raw)
    f, held, done, counts = pq.ParquetFile(raw), {}, 0, np.zeros(289, np.int64)

    def flush(before: int):
        """Sort and store every market up to ``before``; a day held whole would not fit in memory."""
        nonlocal done
        for m in range(done, before):
            if m in held:
                e = pl.concat(held.pop(m)).sort("t", maintain_order=True)
                counts[m + 1] = len(e)
                for k in FIELDS:
                    e[k].to_numpy().tofile(files[k])
        done = max(done, before)

    dest.mkdir(parents=True, exist_ok=True)
    files = {k: open(dest / k, "wb") for k in FIELDS}
    # Earliest time in the parts of the file still to be read: 10 December is not in time order (its trades come first)
    column = f.schema_arrow.names.index("exchangeTimestampMs")
    stats = [f.metadata.row_group(g).column(column).statistics for g in range(f.metadata.num_row_groups)]
    ahead = np.minimum.accumulate([s.min if s and s.has_min_max else base for s in stats][::-1])[::-1].tolist() + [base]
    opens = {k: v[0] * 1000 for k, v in known.items()}
    for g in range(f.metadata.num_row_groups):
        d = pl.from_arrow(f.read_row_group(g, columns=COLUMNS, use_threads=False)).with_row_index("row")
        d = d.filter(pl.col("conditionId").is_in(list(opens))).with_columns(start=pl.col("conditionId").replace_strict(opens, default=None, return_dtype=pl.Int64))
        if d.is_empty():  # a stretch of the file with none of the day's markets
            continue
        t = pl.col("exchangeTimestampMs")
        inside = (t >= pl.col("start")) & (t < pl.col("start") + 300_000)
        ask = pl.col("askPrice").is_not_null()
        tick = lambda c: (c * 1000).round().cast(pl.Int16)
        c = d.filter((pl.col("eventType") == "price_change") & (pl.col("outcome") == "UP") & inside).select(
            "row", "start", t=t, kind=pl.lit(CHANGE, pl.Int8), px=tick(pl.when(ask).then("askPrice").otherwise("bidPrice")),
            sz=pl.when(ask).then("askSize").otherwise("bidSize").cast(pl.Float32), ask=ask)
        up = pl.col("outcome") == "UP"
        x = d.filter((pl.col("eventType") == "last_trade_price") & inside).select(
            "row", "start", t=t, kind=pl.lit(TRADE, pl.Int8), px=tick(pl.when(up).then("tradePrice").otherwise(1 - pl.col("tradePrice"))),
            sz=pl.col("tradeSize").cast(pl.Float32), ask=up == (pl.col("tradeSide") == "BUY"))
        rows = [c, x]
        for r, start, when, asks, bids in d.filter((pl.col("eventType") == "book") & up & (t < pl.col("start") + 300_000)).select("row", "start", "exchangeTimestampMs", "asks", "bids").iter_rows():
            asks, bids = asks or [], bids or []
            n, when = len(asks) + len(bids), max(when, start)
            rows.append(pl.DataFrame(dict(row=[r] * (n + 1), start=[start] * (n + 1), t=[when] * (n + 1), kind=[CLEAR] + [CHANGE] * n,
                                          px=[0] + [round(q["price"] * 1000) for q in asks + bids], sz=[0.0] + [q["size"] for q in asks + bids],
                                          ask=[False] + [True] * len(asks) + [False] * len(bids)), schema=c.schema))
        got = pl.concat(rows).sort("row", maintain_order=True)
        got = got.select(m=((pl.col("start") - base) // 300_000).cast(pl.Int16), t=(pl.col("t") - pl.col("start")).cast(pl.Int32), kind="kind", px="px", sz="sz", ask="ask")
        for (m,), e in got.partition_by("m", as_dict=True, maintain_order=True).items():
            if m >= done:
                held.setdefault(m, []).append(e)
            else:
                late += len(e)
        flush(min(int(ahead[g + 1] - base - 60_000) // 300_000, 288))
    flush(288)
    for h in files.values():
        h.close()
    won = np.full(288, -1, np.int8)
    for start, w in known.values():
        won[(start * 1000 - base) // 300_000] = w
    np.savez(dest / "index.npz", offsets=np.cumsum(counts), won=won)
    raw.unlink()
    print(name, "%.0f s" % (time.time() - began), "events", int(counts.sum()), "arrived too late", late, "known results", int((won >= 0).sum()), flush=True)


def load(work: str, name: str):
    """(event arrays as memory maps, market offsets, results)."""
    folder = Path(work) / "ev" / name
    index = np.load(folder / "index.npz")
    return {k: np.memmap(folder / k, v, "r") for k, v in FIELDS.items()}, index["offsets"], index["won"]


if __name__ == "__main__":
    day(*sys.argv[1:])
