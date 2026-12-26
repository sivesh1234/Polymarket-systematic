"""Turn one day of raw files into 100 ms book samples, one row of arrays per market.

Everything at a grid time uses only what had been *received* by then, including the Chainlink price
(which arrives about 1.3 seconds after the moment it describes).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from .book import COLUMNS, rebuild

STEP_US = 100_000
STEPS = 3000  # five minutes
CHUNK = 24
TWAP60_FROM = "2026-08-14"  # docs.polymarket.com/changelog: 30-second average before this, 60-second after


def _chainlink(root: Path, table: str, day: str, pair: str = "BTCUSD") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(observed at, received at, price) for a day, padded with the neighbouring files where they exist."""
    d = np.datetime64(day)
    files = [root / table / f"date={d + k}" / f"{pair}.parquet" for k in (-1, 0, 1)]
    c = pl.concat([pl.read_parquet(f, columns=["observationsTimestamp", "receiveMicrosecondTimestamp", "price"])
                   for f in files if f.exists()])
    c = c.select(o=pl.col("observationsTimestamp").to_physical(), r=pl.col("receiveMicrosecondTimestamp").to_physical(),
                 p=pl.col("price").cast(pl.Float64) / 1e18).unique("o", keep="first").sort("o")
    # A late report never replaces a newer one, so receive times are made non-decreasing.
    return c["o"].to_numpy(), np.maximum.accumulate(c["r"].to_numpy()), c["p"].to_numpy()


def _asof(times: np.ndarray, values: np.ndarray, at: np.ndarray) -> np.ndarray:
    i = np.searchsorted(times, at, "right") - 1
    return np.where(i >= 0, values[np.clip(i, 0, None)], np.nan)


def feeds_for(root: str | Path, day: str, pair: str = "BTCUSD"):
    """Chainlink price (observed, received, value) and the settlement average (same three) around a day."""
    root = Path(root)
    so, sr, sp = _chainlink(root, "chainlink_streams", day, pair)
    if day >= TWAP60_FROM:
        to, tr, tp = _chainlink(root, "chainlink_streams_twap60s", day, pair)
    else:  # settled on a 30-second average, which the dataset does not carry, so it is rebuilt from the price stream
        to, tr = so, sr
        total = np.concatenate([[0.0], np.cumsum(sp - sp[0])])
        first = np.searchsorted(so, so - 30_000_000, "right")
        k = np.arange(1, len(so) + 1)
        tp = (total[k] - total[first]) / (k - first) + sp[0]
    return so, sr, sp, to, tr, tp


def assemble(feeds, markets: list[tuple[str, int]], load) -> dict[str, np.ndarray]:
    """Sample every market. ``markets`` is (slug, start in microseconds); ``load(i, slug)`` gives its raw rows or None."""
    so, sr, sp, to, tr, tp = feeds
    n = len(markets)
    book = np.zeros((n, STEPS, 40), np.float32)
    book[..., 0::2] = -1  # no book at all: every level missing
    spot, twap = np.full((2, n, STEPS), np.nan, np.float64)
    # strike: average at the open, received ~1.3 s later, before any sample is used. final: only for checking outcomes.
    strike, final = np.full((2, n), np.nan)
    start = np.zeros(n, np.int64)
    checks = np.zeros(5, np.int64)
    for i, (slug, t0) in enumerate(markets):
        start[i] = t0
        grid = t0 + STEP_US * np.arange(1, STEPS + 1)  # row j = what was known j+1 steps after the open
        spot[i], twap[i] = _asof(sr, sp, grid), _asof(tr, tp, grid)
        strike[i], final[i] = _asof(to, tp, np.array([t0, t0 + STEPS * STEP_US]))
        d = load(i, slug)
        if d is None or not len(d):
            continue
        book[i], c = rebuild(d, grid)
        checks += c
    return dict(book=book, spot=spot, twap=twap, strike=strike, final=final, start=start, checks=checks)


def prepare_day(root: str | Path, day: str) -> dict[str, np.ndarray]:
    """One day of the Hugging Face sample (one big file per day)."""
    root = Path(root)
    markets = pl.read_parquet(root / "markets.parquet").filter(pl.col("start_time").dt.strftime("%Y-%m-%d") == day)
    lazy = pl.scan_parquet(root / "l2" / f"date={day}" / "part-0.parquet").select(COLUMNS)
    slugs = markets["market_slug"].to_list()
    groups = {}

    def load(i, slug):
        if i % CHUNK == 0:  # a whole day at once needs more than 10 GB
            groups.clear()
            groups.update(lazy.filter(pl.col("market_slug").is_in(slugs[i:i + CHUNK])).collect().partition_by(
                "market_slug", as_dict=True, maintain_order=True))
        return groups.get((slug,))

    out = assemble(feeds_for(root, day), list(zip(slugs, markets["start_time"].dt.timestamp("us").to_list())), load)
    won = markets["winning_outcome"].replace_strict({"yes": 1, "no": 0}, default=-1).fill_null(-1).to_numpy()
    return {**out, "won": won.astype(np.int8)}
