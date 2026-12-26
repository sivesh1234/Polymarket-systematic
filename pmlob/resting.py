"""Trading the lean model with resting orders: bid for the side the model thinks is under-priced, and hold to settlement.

An order rests at the best bid of that side from ``cfg.delay`` steps after the decision and is cancelled ``WAIT`` steps
later. Two fill rules bound the truth, because the recorded book cannot show our place in the queue:
  "harsh":   filled only once the side's best ask has come down to our price (somebody offers to sell there);
  "cleared": filled once the side's best bid has fallen below our price (every bid at our price is gone, by trades
             or by cancellations, so this one is generous).
Makers pay no fee. One filled position per market; one live order at a time.
"""
from __future__ import annotations

import numpy as np

from .config import Config

WAIT, CHECK, MAX_COST = 200, 5, 40.0
MARGINS = (0.02, 0.04, 0.06, 0.08, 0.10, 0.15)
RULES = ("harsh", "cleared")


def side_prices(book: np.ndarray):
    """Best bid and ask in cents for Up and for Down, NaN where missing: arrays (2, markets, steps)."""
    ask, bid = np.where(book[..., 0] >= 0, book[..., 0] / 10, np.nan), np.where(book[..., 2] >= 0, book[..., 2] / 10, np.nan)
    return np.stack([bid, 100 - ask]), np.stack([ask, 100 - bid])


def wanted(book: np.ndarray, chance: np.ndarray, margin: float) -> np.ndarray:
    """+1 (bid for Up), -1 (bid for Down) or 0 at each check: the side whose bid is under the model's chance by ``margin``."""
    bid, _ = side_prices(book.astype(np.float64))
    t = np.arange(chance.shape[1]) * CHECK
    up, down = chance - bid[0][:, t] / 100, (1 - chance) - bid[1][:, t] / 100
    with np.errstate(invalid="ignore"):
        return np.where(np.maximum(up, down) >= margin, np.where(up >= down, 1, -1), 0)


def against(book: np.ndarray, signal: np.ndarray, bar: float, with_market: bool = False) -> np.ndarray:
    """+1/-1/0 from the 30-second signal: its side where it is over ``bar`` and that side is priced under 50c (or over, ``with_market``)."""
    bid, ask = side_prices(book.astype(np.float64))
    t = np.arange(signal.shape[1]) * CHECK
    mid = (bid[0][:, t] + ask[0][:, t]) / 2
    with np.errstate(invalid="ignore"):
        side = np.where(signal >= bar, 1, np.where(signal <= -bar, -1, 0))
        cheap = np.where(side > 0, mid < 50, mid > 50)
    return np.where(cheap != with_market, side, 0) * np.isfinite(mid)


def simulate(book: np.ndarray, won: np.ndarray, chance: np.ndarray, cfg: Config, margin: float, rule: str) -> dict:
    """``chance`` (markets, steps // CHECK): the model's chance that Up wins, NaN where it has none."""
    return place(book, won, wanted(book, chance, margin), cfg, rule)


def place(book: np.ndarray, won: np.ndarray, want: np.ndarray, cfg: Config, rule: str) -> dict:
    """``want`` (markets, steps // CHECK): +1 to bid for Up, -1 for Down, 0 for nothing.

    Returns one row per order placed: market, step, side (1 Up, 0 Down), price, shares, and the profit in dollars had
    the order been on Up and on Down at that moment (0 if not filled), for the null comparisons.
    """
    bid, ask = side_prices(book.astype(np.float64))
    T, rows = book.shape[1], []

    def outcome(m, a, s):
        q = bid[1 - s, m, a]  # index 0 is Up
        if not np.isfinite(q) or q <= 0.5:
            return np.nan, 0.0, 0.0, False
        w = slice(a + 1, min(a + WAIT, T - 1) + 1)
        hit = (ask[1 - s, m, w] <= q) if rule == "harsh" else (bid[1 - s, m, w] < q)
        shares = min(cfg.shares, 100 * MAX_COST / q)
        if not hit.any():
            return q, shares, 0.0, False
        return q, shares, shares * (100.0 * (won[m] if s else 1 - won[m]) - q) / 100, True

    for m in range(len(book)):
        free = 0
        for c in np.flatnonzero(want[m]):
            t = c * CHECK
            a = t + cfg.delay
            if t < free or a >= T - 1:
                continue
            s = 1 if want[m, c] > 0 else 0
            q, shares, pnl, filled = outcome(m, a, s)
            if not np.isfinite(q):
                continue
            other = outcome(m, a, 1 - s)[2]
            rows.append((m, t, s, q, shares, pnl if s else other, other if s else pnl, filled, 1 if bid[0, m, t] + ask[0, m, t] >= 100 else 0))
            free = T if filled else a + WAIT
    r = np.array(rows, float).reshape(-1, 9)
    return dict(market=r[:, 0], step=r[:, 1], side=r[:, 2], price=r[:, 3], shares=r[:, 4], up=r[:, 5], down=r[:, 6], filled=r[:, 7], favourite=r[:, 8])


def take(book: np.ndarray, won: np.ndarray, want: np.ndarray, cfg: Config) -> dict:
    """The first wanted side in each market bought at the asking price (with the taker fee) and held to settlement."""
    from .evaluate import fee
    bid, ask = side_prices(book.astype(np.float64))
    T, rows = book.shape[1], []
    for m in range(len(book)):
        for c in np.flatnonzero(want[m]):
            a, s = c * CHECK + cfg.delay, 1 if want[m, c] > 0 else 0
            if a >= T - 1:
                break
            q = ask[1 - s, m, a]
            if not np.isfinite(q) or q >= 99.5:
                continue
            shares = min(cfg.shares, 100 * MAX_COST / q)
            rows.append((m, c * CHECK, s, q, shares, shares * (100.0 * (won[m] if s else 1 - won[m]) - q - fee(q, cfg.fee_rate)) / 100))
            break
    r = np.array(rows, float).reshape(-1, 6)
    return dict(market=r[:, 0], step=r[:, 1], side=r[:, 2], price=r[:, 3], shares=r[:, 4], pnl=r[:, 5])


def taker(book: np.ndarray, won: np.ndarray, chance: np.ndarray, cfg: Config, margin: float) -> dict:
    """The same signal traded by paying the asking price (with the taker fee), for comparison. One trade per market."""
    from .evaluate import fee
    bid, ask = side_prices(book.astype(np.float64))
    T, rows = book.shape[1], []
    for m in range(len(book)):
        for c in np.flatnonzero(np.isfinite(chance[m])):
            t = c * CHECK
            a = t + cfg.delay
            if a >= T - 1:
                break
            p = chance[m, c]
            edge = (p - ask[0, m, t] / 100, (1 - p) - ask[1, m, t] / 100)
            s = 1 if edge[0] >= edge[1] else 0
            if not max(edge) >= margin:
                continue
            q = ask[1 - s, m, a]
            if not np.isfinite(q) or q >= 99.5:
                continue
            shares = min(cfg.shares, 100 * MAX_COST / q)
            rows.append((m, t, s, q, shares, shares * (100.0 * (won[m] if s else 1 - won[m]) - q - fee(q, cfg.fee_rate)) / 100))
            break
    r = np.array(rows, float).reshape(-1, 6)
    return dict(market=r[:, 0], step=r[:, 1], side=r[:, 2], price=r[:, 3], shares=r[:, 4], pnl=r[:, 5])


def summarise(parts: list[dict], n_days: int, draws: int = 10_000, seed: int = 0) -> dict:
    """``parts``: one ``simulate`` result per day. Profit, fills and the three null tests."""
    cat = lambda k: np.concatenate([p[k] for p in parts]) if parts else np.zeros(0)
    side, up, down, filled, fav, price = (cat(k) for k in ("side", "up", "down", "filled", "favourite", "price"))
    market = np.concatenate([p["market"] + 1000 * i for i, p in enumerate(parts)]).astype(int) if parts else np.zeros(0, int)
    mine, other = np.where(side > 0, up, down), np.where(side > 0, down, up)
    f = filled > 0
    if not f.any():
        return dict(orders=len(side), fills=0)
    rng = np.random.default_rng(seed)
    flips = rng.integers(0, 2, (draws, len(side)), dtype=np.int8) * 2 - 1
    coin = ((mine + other) / 2).sum() + flips @ ((mine - other) / 2)
    fav_pnl = np.where(fav > 0, up, down)
    per = np.bincount(market, mine)[np.unique(market)]
    diff = np.bincount(market, mine - fav_pnl)[np.unique(market)]
    pick = rng.integers(0, len(per), (draws, len(per)))
    boot, boot_diff = per[pick].sum(1), diff[pick].sum(1)
    x = mine[f]
    return dict(orders=len(side), fills=int(f.sum()), fill_rate=round(float(f.mean()), 3), fills_per_day=round(float(f.sum() / n_days), 1), net_per_day=round(float(mine.sum() / n_days), 1),
                per_fill=round(float(x.mean()), 2), win=round(float((x > 0).mean()), 3), avg_win=round(float(x[x > 0].mean()), 2) if (x > 0).any() else 0.0,
                avg_loss=round(float(x[x <= 0].mean()), 2) if (x <= 0).any() else 0.0, avg_price=round(float(price[f].mean()), 1), against_market=round(float((side[f] != fav[f]).mean()), 3),
                coin_flip_per_day=round(float(coin.mean() / n_days), 1), p_vs_coin_flip=float((1 + (coin >= mine.sum() - 1e-9).sum()) / (1 + draws)),
                favourite_per_day=round(float(fav_pnl.sum() / n_days), 1), p_vs_favourite=float((1 + (boot_diff <= 0).sum()) / (1 + draws)),
                p_profit_above_zero=float((1 + (boot <= 0).sum()) / (1 + draws)), low_high_per_day=[round(float(v) / n_days, 1) for v in np.quantile(boot, [0.025, 0.975])])
