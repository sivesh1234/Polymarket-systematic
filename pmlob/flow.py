"""Extra inputs per 100 ms step: tick-by-tick Bitcoin trades on Binance, and trades in the Polymarket market itself.

Binance trades are used ``BINANCE_DELAY_US`` after their exchange time, to allow for the trip from Binance to a
trader near Polymarket. Polymarket trades are used from the moment the recorder received them.
"""
from __future__ import annotations

import io
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

from .prep import STEP_US, STEPS

BINANCE = os.environ.get("PMLOB_BINANCE_BASE", "https://data.binance.vision") + "/data/spot/daily/aggTrades/BTCUSDT"
BINANCE_DELAY_US = 300_000
FLOW = ["btc_move", "btc_net_buying", "btc_volume", "up_buying", "down_buying"]
DAY_STEPS = 86_400_000_000 // STEP_US


FUTURES = os.environ.get("PMLOB_BINANCE_BASE", "https://data.binance.vision") + "/data/futures/um/daily/aggTrades/BTCUSDT"
FUT = ["fut_move", "fut_net_buying", "fut_volume"]


def futures_arrays(day: str, markets: list[int], cache: str | Path | None = None) -> np.ndarray:
    """(markets, STEPS, 3) from Binance's BTCUSDT perpetual future, lined up like ``flow_arrays``. ``markets`` are open times."""
    grid = binance_grid(binance_day(day, cache, FUTURES), day)
    day_start = int(np.datetime64(day, "us").astype(np.int64))
    return np.stack([grid[(t0 - day_start) // STEP_US + 1:][:STEPS] for t0 in markets])


def binance_day(day: str, cache: str | Path | None = None, base: str = BINANCE, symbol: str = "BTCUSDT") -> pl.DataFrame:
    name, base = f"{symbol}-aggTrades-{day}.zip", base.replace("BTCUSDT", symbol)
    path = Path(cache) / name if cache else None
    if path and path.exists():
        blob = path.read_bytes()
    else:
        with urllib.request.urlopen(f"{base}/{name}", timeout=300) as r:
            blob = r.read()
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        blob = z.read(z.namelist()[0])
    raw = pl.read_csv(blob, has_header=blob[:1].isalpha())  # futures files have a header row, spot files do not
    out = raw.select(price=raw.columns[1], qty=raw.columns[2], t=raw.columns[5], buyer_is_maker=raw.columns[6])
    if out["t"][0] < 1e14:  # futures times are in milliseconds
        out = out.with_columns(t=pl.col("t") * 1000)
    return out.with_columns(pl.col("price").cast(pl.Float64), pl.col("qty").cast(pl.Float64), pl.col("buyer_is_maker").cast(pl.Boolean))


def binance_grid(trades: pl.DataFrame, day: str) -> np.ndarray:
    """(DAY_STEPS + 1, 3): move in the last step (basis points), net taker buying and volume (BTC), as known at each step."""
    day_start = int(np.datetime64(day, "us").astype(np.int64))
    t = trades["t"].to_numpy()
    assert 1e15 < t[0] < 1e16, "expected microsecond timestamps"
    step = -((day_start - t - BINANCE_DELAY_US) // STEP_US)  # first grid step at or after the trade becomes known
    keep = (step >= 0) & (step <= DAY_STEPS)
    step, price, qty = step[keep], trades["price"].to_numpy()[keep], trades["qty"].to_numpy()[keep]
    sign = np.where(trades["buyer_is_maker"].to_numpy()[keep], -1.0, 1.0)
    last = np.full(DAY_STEPS + 1, np.nan)
    last[step] = price  # trades are in time order, so the latest in each step wins
    seen = np.maximum.accumulate(np.where(np.isfinite(last), np.arange(DAY_STEPS + 1), 0))
    last = np.where(np.isfinite(last[seen]), last[seen], price[0])
    out = np.zeros((DAY_STEPS + 1, 3), np.float32)
    out[1:, 0] = 1e4 * np.diff(np.log(last))
    out[:, 1] = np.bincount(step, sign * qty, DAY_STEPS + 1)
    out[:, 2] = np.bincount(step, qty, DAY_STEPS + 1)
    return out


def flow_arrays(day: str, markets: list[tuple[str, int]], trades: pl.DataFrame, cache: str | Path | None = None, symbol: str = "BTCUSDT",
                qty_scale: float = 1.0) -> np.ndarray:
    """(markets, STEPS, 5) in the order of ``FLOW``. ``trades`` needs market_slug, local_timestamp, outcome, side, size."""
    grid = binance_grid(binance_day(day, cache, symbol=symbol), day)
    grid[:, 1:] *= qty_scale  # another coin's volume, restated in Bitcoin-sized units
    day_start = int(np.datetime64(day, "us").astype(np.int64))
    trades = trades.select("market_slug", t=pl.col("local_timestamp").to_physical(),
                           up=(pl.col("outcome") == "yes") == (pl.col("side") == "BUY"), size="size")
    by_market = trades.partition_by("market_slug", as_dict=True)
    out = np.zeros((len(markets), STEPS, len(FLOW)), np.float32)
    for i, (slug, t0) in enumerate(markets):
        first = (t0 - day_start) // STEP_US + 1  # row j is the state j+1 steps after the open, as in prepare_day
        out[i, :, :3] = grid[first:first + STEPS]
        d = by_market.get((slug,))
        if d is None:
            continue
        row = -((t0 - d["t"].to_numpy()) // STEP_US) - 1
        ok = (row >= 0) & (row < STEPS)
        up, size = d["up"].to_numpy()[ok], d["size"].to_numpy()[ok]
        out[i, :, 3] = np.bincount(row[ok], size * up, STEPS)
        out[i, :, 4] = np.bincount(row[ok], size * ~up, STEPS)
    return out


def prepare_flow(root: str | Path, day: str, cache: str | Path | None = None) -> np.ndarray:
    """The Hugging Face sample's layout; rows line up with ``prepare_day``."""
    root = Path(root)
    m = pl.read_parquet(root / "markets.parquet").filter(pl.col("start_time").dt.strftime("%Y-%m-%d") == day)
    markets = list(zip(m["market_slug"].to_list(), m["start_time"].dt.timestamp("us").to_list()))
    return flow_arrays(day, markets, pl.read_parquet(root / "trades" / f"date={day}" / "part-0.parquet"), cache)
