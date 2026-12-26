"""Rebuild the Up-token limit order book from the raw feed.

Prices are integers in tenths of a cent (0..1000), which covers both of
Polymarket's tick sizes (0.01, and 0.001 near 0 and 1).
"""
from __future__ import annotations

import numpy as np
import polars as pl
from numba import njit

LEVELS = 10
GRID = 1001
BOOK, CHANGE = 0, 1

COLUMNS = ["market_slug", "local_timestamp", "event_type", "ask_prices", "ask_sizes", "bid_prices", "bid_sizes",
           "best_ask", "best_bid", "pc_price", "pc_size", "pc_side"]


def _ticks(s: pl.Series) -> np.ndarray:
    return np.rint(s.fill_null(-0.001).to_numpy() * 1000).astype(np.int32)


def market_arrays(d: pl.DataFrame) -> dict[str, np.ndarray]:
    """Turn one market's raw rows (in feed order) into flat arrays for ``replay``."""
    d = d.filter(pl.col("event_type").is_in(["book", "price_change"]))
    out = {
        "t": d["local_timestamp"].to_physical().to_numpy().astype(np.int64),
        "kind": np.where((d["event_type"] == "book").to_numpy(), BOOK, CHANGE).astype(np.int8),
        "px": _ticks(d["pc_price"]),
        "sz": d["pc_size"].fill_null(0.0).to_numpy(),
        "is_ask": (d["pc_side"].fill_null("") == "SELL").to_numpy(),
        "best_ask": _ticks(d["best_ask"]),
        "best_bid": _ticks(d["best_bid"]),
    }
    for side in ("ask", "bid"):
        n = d[f"{side}_prices"].list.len().fill_null(0).to_numpy().astype(np.int64)
        out[f"{side}_off"] = np.concatenate([[0], np.cumsum(n)])
        out[f"{side}_px"] = _ticks(d[f"{side}_prices"].drop_nulls().list.explode(empty_as_null=False, keep_nulls=False))
        out[f"{side}_sz"] = d[f"{side}_sizes"].drop_nulls().list.explode(empty_as_null=False, keep_nulls=False).to_numpy()
    return out


@njit(cache=True)
def _top(ask, bid, row):
    """Write the 10 best non-empty levels a side: ask px, ask size, bid px, bid size. Missing levels are -1 / 0."""
    row[:] = 0
    k = 0
    for p in range(GRID):
        if ask[p] > 0:
            row[4 * k], row[4 * k + 1] = p, ask[p]
            k += 1
            if k == LEVELS:
                break
    for j in range(k, LEVELS):
        row[4 * j] = -1
    k = 0
    for p in range(GRID - 1, -1, -1):
        if bid[p] > 0:
            row[4 * k + 2], row[4 * k + 3] = p, bid[p]
            k += 1
            if k == LEVELS:
                break
    for j in range(k, LEVELS):
        row[4 * j + 2] = -1


@njit(cache=True)
def replay(t, kind, px, sz, is_ask, best_ask, best_bid, ask_off, ask_px, ask_sz, bid_off, bid_px, bid_sz, sample_t):
    """Book as known at each ``sample_t`` (receive time, inclusive), plus checks against the feed.

    Returns (samples, checks); checks = [price changes, best-ask matches, best-bid matches,
    snapshots, snapshots whose top 10 equal the rebuilt top 10].
    """
    ask, bid = np.zeros(GRID), np.zeros(GRID)
    out = np.zeros((len(sample_t), 4 * LEVELS), dtype=np.float32)
    a, b = np.zeros(4 * LEVELS, dtype=np.float32), np.zeros(4 * LEVELS, dtype=np.float32)
    checks = np.zeros(5, dtype=np.int64)
    s, seen = 0, False
    for i in range(len(t)):
        while s < len(sample_t) and sample_t[s] < t[i]:
            _top(ask, bid, out[s])
            s += 1
        if kind[i] == BOOK:
            if seen:
                _top(ask, bid, a)
            ask[:] = 0
            bid[:] = 0
            for j in range(ask_off[i], ask_off[i + 1]):
                ask[ask_px[j]] = ask_sz[j]
            for j in range(bid_off[i], bid_off[i + 1]):
                bid[bid_px[j]] = bid_sz[j]
            if seen:
                _top(ask, bid, b)
                checks[3] += 1
                checks[4] += np.all(np.abs(a - b) < 0.02)
            seen = True
        else:
            (ask if is_ask[i] else bid)[px[i]] = sz[i]
            if i + 1 == len(t) or t[i + 1] != t[i]:  # a message can carry several changes
                checks[0] += 1
                p = 0
                while p < GRID and ask[p] <= 0:
                    p += 1
                q = GRID - 1
                while q >= 0 and bid[q] <= 0:
                    q -= 1
                checks[1] += p == best_ask[i] or (p == GRID and best_ask[i] >= 1000)
                checks[2] += q == best_bid[i] or (q == -1 and best_bid[i] <= 0)
    while s < len(sample_t):
        _top(ask, bid, out[s])
        s += 1
    return out, checks


def rebuild(d: pl.DataFrame, sample_t: np.ndarray):
    return replay(**market_arrays(d), sample_t=sample_t)
