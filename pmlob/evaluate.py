"""Trading simulation and the tests against random null hypotheses."""
from __future__ import annotations

import numpy as np

from .config import Config
from .data import Samples


def fee(price, rate):
    """Polymarket taker fee per share, in cents, for a price in cents."""
    return rate * price * (1 - price / 100)


def walk(px, sz, shares, rate, sign):
    """Trade ``shares`` through book levels, best first. Returns (cash per order in cents, shares filled)."""
    size = np.where(px >= 0, sz, 0)
    before = np.cumsum(size, -1) - size
    fill = np.clip(shares[:, None] - before, 0, size)
    return (fill * (px + sign * fee(px, rate))).sum(-1), fill.sum(-1)


def side_profit(data: Samples, m, t, side, cfg: Config) -> np.ndarray:
    """Net profit in cents of a taker order at each (market, step): +1 buys Up, -1 buys Down.

    Orders reach the book ``delay`` steps after the decision, are sold ``hold`` steps later, and anything the
    book cannot absorb on the way out is held to settlement.
    """
    book = data.raw["book"]
    won = data.raw["won"].astype(float)
    won = np.where(won >= 0, won, data.raw["final"] >= data.raw["strike"])
    up = side > 0
    entry = book[m, t + cfg.delay]
    exit_ = book[m, np.minimum(t + cfg.delay + cfg.hold, book.shape[1] - 1)]
    paid, got, back, sold = fills(entry, exit_, up, cfg)
    payoff = 100 * np.where(up, won[m], 1 - won[m])
    return back + (got - sold) * payoff - paid


def fills(entry, exit_, up, cfg: Config):
    """Buy at the ``entry`` books and sell at the ``exit_`` books (rows of 40 values, as stored). ``up``: True buys Up.

    Returns (cents paid with fees, shares bought, cents received after fees, shares sold), one value per order.
    """
    entry, exit_ = np.asarray(entry).reshape(-1, 10, 4).astype(float), np.asarray(exit_).reshape(-1, 10, 4).astype(float)
    flip = lambda p: np.where(p >= 0, 100 - p / 10, -1.0)  # a Down share costs 100 minus the Up bid
    same = lambda p: np.where(p >= 0, p / 10, -1.0)
    u = np.asarray(up)[:, None]
    in_px, in_sz = np.where(u, same(entry[..., 0]), flip(entry[..., 2])), np.where(u, entry[..., 1], entry[..., 3])
    out_px, out_sz = np.where(u, same(exit_[..., 2]), flip(exit_[..., 0])), np.where(u, exit_[..., 3], exit_[..., 1])
    paid, got = walk(in_px, in_sz, np.full(len(entry), cfg.shares), cfg.fee_rate, +1)
    back, sold = walk(out_px, out_sz, got, cfg.fee_rate, -1)
    return paid, got, back, sold


def pick_trades(idx, score, threshold, cfg: Config) -> np.ndarray:
    """Rows of ``idx`` where a trade opens: |score| over the threshold and no position open in that market."""
    out, market, free = [], -1, 0
    for i in np.flatnonzero(np.abs(score) > threshold):
        m, t = idx[i]
        if m != market:
            market, free = m, 0
        if t >= free:
            out.append(i)
            free = t + cfg.delay + cfg.hold
    return np.array(out, dtype=int)


def choose_threshold(data, idx, score, cfg: Config) -> float:
    """Highest total net profit on the validation days among thresholds with enough trades."""
    best, choice = -np.inf, cfg.thresholds[0]
    for th in cfg.thresholds:
        k = pick_trades(idx, score, th, cfg)
        if len(k) < cfg.min_val_trades:
            continue
        total = side_profit(data, idx[k, 0], idx[k, 1], np.sign(score[k]), cfg).sum()
        if total > best:
            best, choice = total, th
    return choice


def _p(observed, draws):
    return float((1 + (draws >= observed - 1e-9).sum()) / (1 + len(draws)))


def _signs(n, draws, rng):
    return rng.integers(0, 2, (draws, n), dtype=np.int8) * 2 - 1


def direction_test(market, score, change, cfg: Config, seed=0) -> dict:
    """Does the up/down score line up with the next move better than a coin flip?

    Statistic: sum of score x mid change. Null: each market's scores are multiplied by a random +1 or -1, which keeps
    their size, timing and clustering but makes their direction luck. Whole markets flip together because samples
    within a market overlap.
    """
    per = np.bincount(market, score * change)
    per = per[np.bincount(market) > 0]
    draws = _signs(len(per), cfg.draws, np.random.default_rng(seed)) @ per
    return dict(statistic=float(per.sum()), p_value=_p(per.sum(), draws), draws=draws)


def swap_test(idx, score, change, n_markets, cfg: Config, seed=0) -> dict:
    """Cross-check: give each market the scores the model produced for another random market at the same second."""
    T = cfg.last_step + 1
    s, y = np.zeros((2, n_markets, T), np.float32)
    s[idx[:, 0], idx[:, 1]], y[idx[:, 0], idx[:, 1]] = score, change
    cross = s @ y.T  # cross[i, j]: market i's scores on market j's moves
    rng, j = np.random.default_rng(seed), np.arange(n_markets)
    draws = np.array([cross[rng.permutation(n_markets), j].sum() for _ in range(cfg.draws)])
    return dict(statistic=float(np.trace(cross)), p_value=_p(np.trace(cross), draws))


def trading_test(data, idx, score, threshold, cfg: Config, seed=0, keep_draws=False) -> dict:
    """Net profit against random traders, and against zero.

    Random trader: same markets, same moments, same size, same fees, but a coin flip picks Up or Down.
    Against zero: whole markets are resampled, since a strategy can beat coin flips and still lose to fees.
    """
    k = pick_trades(idx, score, threshold, cfg)
    if not len(k):
        return dict(trades=0)
    m, t, side = idx[k, 0], idx[k, 1], np.sign(score[k])
    mine, other = side_profit(data, m, t, side, cfg), side_profit(data, m, t, -side, cfg)
    rng = np.random.default_rng(seed)
    draws = ((mine + other) / 2).sum() + _signs(len(k), cfg.draws, rng) @ ((mine - other) / 2)
    per = np.bincount(m, mine)[np.unique(m)]
    boot = np.array([per[rng.integers(0, len(per), len(per))].sum() for _ in range(cfg.draws)])
    free = Config(**{**cfg.dict(), "fee_rate": 0.0})
    extra = dict(random_trader_draws=(draws / 100).round(2).tolist(), resampled_draws=(boot / 100).round(2).tolist()) if keep_draws else {}
    return dict(**extra, trades=len(k), net_dollars=float(mine.sum() / 100), cents_per_share=float(mine.mean() / cfg.shares),
                before_fees_cents_per_share=float(side_profit(data, m, t, side, free).mean() / cfg.shares),
                win_rate=float((mine > 0).mean()), p_vs_random_trader=_p(mine.sum(), draws),
                random_trader_dollars=float(draws.mean() / 100),
                p_profit_above_zero=float((1 + (boot <= 0).sum()) / (1 + cfg.draws)),
                net_dollars_95=[float(x) / 100 for x in np.quantile(boot, [0.025, 0.975])])
