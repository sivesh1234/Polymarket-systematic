"""Ways of trading a given signal: entry threshold, how long to hold, stop loss, take profit, leaving when the signal turns.

Positions are checked every half second (the spacing of the signal). A decision made at one check reaches the book
``cfg.delay`` steps later, like the entry. One position at a time per market; shares the book cannot absorb on the way
out are held to settlement.
"""
from __future__ import annotations

from itertools import product

import numpy as np

from .config import Config
from .evaluate import fee

THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)
HOLDS = (10, 20, 30, 45, 60, None)        # seconds; None holds until the market settles
STOPS = (None, 2.0, 4.0, 6.0, 10.0)       # sell when the price we could sell at is this many cents under the price paid
TAKES = (None, 5.0, 10.0, 15.0)           # sell when it is this many cents over
FADES = (None, 0.0, 0.2)                  # sell when the signal for our side drops under this
RULES = list(product(THRESHOLDS, HOLDS, STOPS, TAKES, FADES))
BASE = (0.5, 30, None, None, None)
CHECK = 5  # steps between checks


def _walk(px, sz, shares, rate, sign):
    size = np.where(px >= 0, sz, 0)
    before = np.cumsum(size, -1) - size
    fill = np.clip(shares[..., None] - before, 0, size)
    return (fill * (px + sign * fee(px, rate))).sum(-1), fill.sum(-1), (fill * px).sum(-1)


def _sides(book, up):
    """(buy price, buy size, sell price, sell size) per level for the token each order holds; prices in cents, -1 if missing."""
    ask, asz, bid, bsz = book[..., 0::4], book[..., 1::4], book[..., 2::4], book[..., 3::4]
    u = up.reshape(up.shape + (1,) * (ask.ndim - up.ndim))
    same, flip = lambda p: np.where(p >= 0, p / 10, -1.0), lambda p: np.where(p >= 0, 100 - p / 10, -1.0)
    return np.where(u, same(ask), flip(bid)), np.where(u, asz, bsz), np.where(u, same(bid), flip(ask)), np.where(u, bsz, asz)


def paths(book: np.ndarray, won: np.ndarray, signal: np.ndarray, cfg: Config, floor: float = min(THRESHOLDS)):
    """Every moment the signal is beyond ``floor``, with what selling at each later check would bring.

    ``book`` (markets, steps, 40), ``won`` (markets,) 1 if Up won, ``signal`` (markets, steps // CHECK), NaN where there is none.
    """
    T = book.shape[1]
    m, c = np.nonzero(np.abs(np.nan_to_num(signal)) > floor)
    t, s = c * CHECK, signal[m, c]
    up = s > 0
    bp, bs, _, _ = _sides(book[m, t + cfg.delay].astype(np.float64), up)
    paid, got, raw = _walk(bp, bs, np.full(len(m), cfg.shares), cfg.fee_rate, +1)
    keep = got > 0
    m, t, s, up, paid, got, raw = m[keep], t[keep], s[keep], up[keep], paid[keep], got[keep], raw[keep]
    K = T // CHECK
    k = np.arange(1, K + 1)
    rows = t[:, None] + CHECK * k  # when each later decision is made
    alive = rows + cfg.delay < T   # the sale still reaches the book before the close
    at = np.minimum(rows, T - 1)
    payoff = 100.0 * np.where(up, won[m], 1 - won[m])
    value, mark = np.empty(rows.shape), np.empty(rows.shape)
    for a in range(0, len(m), 256):  # in pieces, to bound memory
        b = slice(a, a + 256)
        _, _, sp, ss = _sides(book[m[b, None], np.minimum(at[b] + cfg.delay, T - 1)].astype(np.float64), up[b])
        cash, sold, _ = _walk(sp, ss, np.broadcast_to(got[b, None], sp.shape[:2]), cfg.fee_rate, -1)
        value[b] = cash + (got[b, None] - sold) * payoff[b, None]
        seen = _sides(book[m[b, None], at[b]].astype(np.float64), up[b])[2][..., 0]
        mark[b] = np.where(seen >= 0, seen, 0.0)
    sig = np.where(up[:, None], 1, -1) * signal[m[:, None], np.minimum(at // CHECK, signal.shape[1] - 1)]
    return dict(m=m, t=t, s=s, paid=paid, got=got, price=raw / got, settle=got * payoff, value=value, mark=mark, sig=sig, alive=alive, steps=T)


def _first(cond):
    """Index of the first True in each row, or the row length if none."""
    return np.where(cond.any(1), cond.argmax(1), cond.shape[1])


def run_rules(p: dict, cfg: Config, rules=RULES) -> np.ndarray:
    """(rules, 4): net dollars, trades, winning trades, seconds held in total."""
    out = np.zeros((len(rules), 4))
    if not len(p["m"]):
        return out
    K = p["value"].shape[1]
    stop = {x: _first(p["alive"] & (p["mark"] <= p["price"][:, None] - x)) for x in STOPS if x is not None}
    take = {x: _first(p["alive"] & (p["mark"] >= p["price"][:, None] + x)) for x in TAKES if x is not None}
    fade = {x: _first(p["alive"] & (p["sig"] < x)) for x in FADES if x is not None}
    last = p["alive"].sum(1)  # checks left before the close
    key, rows = p["m"] * 100_000 + p["t"], np.arange(len(p["m"]))
    for j, (th, hold, sl, tp, fd) in enumerate(rules):
        k = np.full(len(rows), K if hold is None else hold * 10 // CHECK - 1)
        for table, x in ((stop, sl), (take, tp), (fade, fd)):
            if x is not None:
                k = np.minimum(k, table[x])
        settled = k >= last
        pnl = np.where(settled, p["settle"], p["value"][rows, np.minimum(k, K - 1)]) - p["paid"]
        end = np.where(settled, p["steps"], p["t"] + CHECK * (k + 1) + cfg.delay)
        sel = np.flatnonzero(np.abs(p["s"]) > th)
        keys, free = key[sel], p["m"][sel] * 100_000 + end[sel]
        i, took = 0, []
        while i < len(sel):
            took.append(sel[i])
            i = max(i + 1, int(np.searchsorted(keys, free[i], "left")))
        took = np.array(took, int)
        out[j] = [pnl[took].sum() / 100, len(took), (pnl[took] > 0).sum(), (end[took] - p["t"][took] - cfg.delay).sum() / 10]
    return out


BUCKETS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.01)   # signal strength
AHEAD = np.arange(0, 901, 5)                           # steps after the signal: 0 to 90 seconds
SPLITS = {"time left": (0, 60, 120, 180, 240, 301), "price of the side bought": (0, 20, 40, 60, 80, 101)}


def profile(book: np.ndarray, won: np.ndarray, signal: np.ndarray, cfg: Config) -> dict:
    """What the price did after each signal, in the signal's direction: sums and counts, to be added up over days.

    ``path``: (buckets, len(AHEAD)) change in the mid price of the side the signal points to, cents; after the close
    the settlement value counts. ``splits``: 30-second change for signals over 0.5, by time left and by price.
    """
    from .data import edge_mids
    T = book.shape[1]
    mid = edge_mids(book)
    m, c = np.nonzero(np.abs(np.nan_to_num(signal)) > BUCKETS[0])
    t, s = c * CHECK, signal[m, c]
    side = np.sign(s)
    rows = t[:, None] + cfg.delay + AHEAD
    later = np.where(rows < T, mid[m[:, None], np.minimum(rows, T - 1)], 100.0 * won[m][:, None])
    move = side[:, None] * (later - mid[m, t + cfg.delay][:, None])
    ok = np.isfinite(move).all(1)
    b = np.digitize(np.abs(s), BUCKETS) - 1
    out = dict(path=np.zeros((len(BUCKETS) - 1, len(AHEAD))), count=np.zeros(len(BUCKETS) - 1), splits={})
    for i in range(len(BUCKETS) - 1):
        pick = ok & (b == i)
        out["path"][i], out["count"][i] = move[pick].sum(0), pick.sum()
    strong, j30 = ok & (np.abs(s) > 0.5), int(np.flatnonzero(AHEAD == 300)[0])
    own = np.where(side > 0, mid[m, t + cfg.delay], 100 - mid[m, t + cfg.delay])
    for name, value in (("time left", (T - t) / 10), ("price of the side bought", own)):
        g = np.digitize(value, SPLITS[name]) - 1
        out["splits"][name] = [[float(move[strong & (g == i), j30].sum()), int((strong & (g == i)).sum())] for i in range(len(SPLITS[name]) - 1)]
    out["path"], out["count"] = out["path"].tolist(), out["count"].tolist()
    return out


def summarise(raw: dict) -> dict:
    """Small tables from ``exits_all``'s output: rules are picked on one block of days and checked on later ones."""
    days = sorted(raw)
    R = np.array([raw[d]["rules"] for d in days])  # (days, rules, 4)
    block = {"19 Nov to 2 Dec": [d for d in days if d < "2026-12-03"], "3 to 13 Dec": [d for d in days if "2026-12-03" <= d < "2026-12-14"],
             "14 to 18 Dec": [d for d in days if "2026-12-14" <= d < "2026-12-19"], "19 to 23 Dec": [d for d in days if d >= "2026-12-19"]}
    block["14 to 23 Dec"] = block["14 to 18 Dec"] + block["19 to 23 Dec"]
    block["19 Nov to 13 Dec"] = block["19 Nov to 2 Dec"] + block["3 to 13 Dec"]
    pick = lambda name: np.array([days.index(d) for d in block[name]])
    base = RULES.index(BASE)

    def row(j, name):
        r = R[pick(name), j]
        n = max(r[:, 1].sum(), 1)
        return dict(net_per_day=round(float(r[:, 0].mean()), 1), trades_per_day=round(float(r[:, 1].mean()), 1), win=round(float(r[:, 2].sum() / n), 3),
                    per_trade=round(float(r[:, 0].sum() / n), 3), seconds=round(float(r[:, 3].sum() / n), 1), up_days=int((r[:, 0] > 0).sum()), days=len(r),
                    days_beating_base=int((r[:, 0] > R[pick(name), base, 0]).sum()))

    out = dict(rules=len(RULES), blocks={k: [v[0], v[-1], len(v)] for k, v in block.items()}, base={k: row(base, k) for k in block}, one_change={}, picked={}, profile={})
    names = ("threshold", "hold", "stop", "take", "fade")
    for i, name in enumerate(names):
        levels = sorted({r[i] for r in RULES}, key=lambda v: (v is None, v))
        out["one_change"][name] = [dict(level=v, **{k: row(RULES.index(BASE[:i] + (v,) + BASE[i + 1:]), k) for k in ("19 Nov to 13 Dec", "14 to 23 Dec")}) for v in levels]
    for chosen_on, checked_on in (("19 Nov to 2 Dec", ("3 to 13 Dec", "14 to 23 Dec")), ("19 Nov to 13 Dec", ("14 to 23 Dec",)), ("14 to 18 Dec", ("19 to 23 Dec",))):
        r = R[pick(chosen_on)]
        enough = r[:, :, 1].mean(0) >= 10  # at least 10 trades a day
        order = np.argsort(-np.where(enough, r[:, :, 0].mean(0), -np.inf))[:5]
        out["picked"][chosen_on] = [dict(rule=dict(zip(names, RULES[j])), chosen=row(j, chosen_on), checked={k: row(j, k) for k in checked_on}) for j in order]
        top = np.argsort(-np.where(enough, r[:, :, 0].mean(0), -np.inf))[:50]  # do the 50 best keep any of their lead later?
        out["picked"][chosen_on + " top 50"] = {k: dict(net_per_day=round(float(R[pick(k)][:, top, 0].mean()), 1), beat_base=int((R[pick(k)][:, top, 0].mean(0) > R[pick(k), base, 0].mean()).sum())) for k in checked_on}
    for name in ("19 Nov to 13 Dec", "14 to 23 Dec"):
        path = sum(np.array(raw[d]["profile"]["path"]) for d in block[name])
        count = sum(np.array(raw[d]["profile"]["count"]) for d in block[name])
        splits = {k: [[round(sum(raw[d]["profile"]["splits"][k][i][0] for d in block[name]) / max(sum(raw[d]["profile"]["splits"][k][i][1] for d in block[name]), 1), 2),
                       sum(raw[d]["profile"]["splits"][k][i][1] for d in block[name])] for i in range(len(SPLITS[k]) - 1)] for k in SPLITS}
        out["profile"][name] = dict(path=np.round(path / np.maximum(count, 1)[:, None], 3)[:, ::2].tolist(), count=count.tolist(), splits=splits)
    out["profile_seconds"] = (AHEAD[::2] / 10).tolist()
    out["buckets"], out["split_edges"] = list(BUCKETS), SPLITS
    return out


# ---- Entry rules for a strategy whose wins are small and losses large: a price cap and equal money at risk ----
CAPS = (None, 90.0, 80.0, 70.0, 60.0, 50.0)   # only buy when the side costs less than this many cents
RISK = (None, 20.0)                            # dollars at most in one position (None: always 100 shares)
ENTRY_RULES = list(product((0.5, 0.6), (30, None), CAPS, RISK))


def run_entries(p: dict, cfg: Config, rules=ENTRY_RULES) -> np.ndarray:
    """(rules, 6): net dollars, trades, winners, dollars won by winners, dollars lost by losers, worst trade."""
    out = np.zeros((len(rules), 6))
    if not len(p["m"]):
        return out
    K = p["value"].shape[1]
    last, rows = p["alive"].sum(1), np.arange(len(p["m"]))
    key = p["m"] * 100_000 + p["t"]
    for j, (th, hold, cap, risk) in enumerate(rules):
        k = np.full(len(rows), K if hold is None else hold * 10 // CHECK - 1)
        settled = k >= last
        pnl = (np.where(settled, p["settle"], p["value"][rows, np.minimum(k, K - 1)]) - p["paid"]) / 100
        if risk is not None:  # a smaller position when the share is dear; fills taken as the same prices
            pnl = pnl * np.minimum(1.0, 100 * risk / (p["price"] * cfg.shares))
        end = np.where(settled, p["steps"], p["t"] + CHECK * (k + 1) + cfg.delay)
        sel = np.flatnonzero((np.abs(p["s"]) > th) & (p["price"] < (cap or 1e9)))
        keys, free = key[sel], p["m"][sel] * 100_000 + end[sel]
        i, took = 0, []
        while i < len(sel):
            took.append(sel[i])
            i = max(i + 1, int(np.searchsorted(keys, free[i], "left")))
        x = pnl[np.array(took, int)]
        if len(x):
            out[j] = [x.sum(), len(x), (x > 0).sum(), x[x > 0].sum(), x[x <= 0].sum(), x.min()]
    return out


def summarise_entries(per_day: dict) -> dict:
    days = sorted(per_day)
    R = np.array([per_day[d] for d in days])
    out = {}
    for name, pick in (("19 Nov to 13 Dec", [i for i, d in enumerate(days) if d < "2026-12-14"]), ("14 to 23 Dec", [i for i, d in enumerate(days) if d >= "2026-12-14"])):
        r, rows = R[pick], []
        for j, (th, hold, cap, risk) in enumerate(ENTRY_RULES):
            n, w = r[:, j, 1].sum(), r[:, j, 2].sum()
            rows.append(dict(threshold=th, hold=hold, cap=cap, risk=risk, net_per_day=round(float(r[:, j, 0].mean()), 1), trades_per_day=round(float(n / len(pick)), 1),
                             win=round(float(w / max(n, 1)), 3), avg_win=round(float(r[:, j, 3].sum() / max(w, 1)), 2), avg_loss=round(float(r[:, j, 4].sum() / max(n - w, 1)), 2),
                             worst=round(float(r[:, j, 5].min()), 2), up_days=int((r[:, j, 0] > 0).sum()), days=len(pick), worst_day=round(float(r[:, j, 0].min()), 1)))
        out[name] = rows
    return out


# ---- Keeping the number of trades while balancing wins and losses: a lower bar where the price is near even, a higher
# one where the side is dear, and equal money at risk. Bands are by the price paid: under 50c, 50-70c, 70-85c, over 85c.
BANDS = (50.0, 70.0, 85.0)
BANDED = {
    "live": ((0.5, 0.5, 0.5, 0.5), None),
    "live, $20 at risk": ((0.5, 0.5, 0.5, 0.5), 20.0),
    "live, $40 at risk": ((0.5, 0.5, 0.5, 0.5), 40.0),
    "0.3 under 70c, 0.6 above": ((0.3, 0.3, 0.6, 0.6), None),
    "0.3 under 70c, 0.5 to 85c, 0.7 above": ((0.3, 0.3, 0.5, 0.7), None),
    "0.2 under 70c, 0.5 to 85c, 0.7 above": ((0.2, 0.2, 0.5, 0.7), None),
    "0.2 under 50c, 0.3 to 70c, 0.5 to 85c, 0.6 above": ((0.2, 0.3, 0.5, 0.6), None),
    "0.3 under 70c, 0.5 to 85c, 0.7 above, $40 at risk": ((0.3, 0.3, 0.5, 0.7), 40.0),
    "0.2 under 70c, 0.5 to 85c, 0.7 above, $40 at risk": ((0.2, 0.2, 0.5, 0.7), 40.0),
    "0.3 under 70c, 0.4 to 85c, 0.6 above, $40 at risk": ((0.3, 0.3, 0.4, 0.6), 40.0),
}


def run_banded(p: dict, cfg: Config, rules=BANDED) -> np.ndarray:
    """Held to settlement. (rules, 6 + 4): as ``run_entries``, then trades in each price band."""
    out = np.zeros((len(rules), 10))
    if not len(p["m"]):
        return out
    band = np.digitize(p["price"], BANDS)
    key, pnl0 = p["m"] * 100_000 + p["t"], (p["settle"] - p["paid"]) / 100
    for j, (bars, risk) in enumerate(rules.values()):
        pnl = pnl0 if risk is None else pnl0 * np.minimum(1.0, 100 * risk / (p["price"] * cfg.shares))
        sel = np.flatnonzero(np.abs(p["s"]) > np.array(bars)[band])
        took = sel[np.unique(p["m"][sel], return_index=True)[1]] if len(sel) else sel  # the first one in each market, kept to the end
        x = pnl[took]
        if len(x):
            out[j, :6] = [x.sum(), len(x), (x > 0).sum(), x[x > 0].sum(), x[x <= 0].sum(), x.min()]
            out[j, 6:] = np.bincount(band[took], minlength=4)
    return out


def summarise_banded(per_day: dict) -> dict:
    days = sorted(per_day)
    R = np.array([per_day[d] for d in days])
    out = {}
    blocks = {"19 Nov to 2 Dec": lambda d: d < "2026-12-03", "3 to 13 Dec": lambda d: "2026-12-03" <= d < "2026-12-14", "14 to 18 Dec": lambda d: "2026-12-14" <= d < "2026-12-19",
              "19 to 23 Dec": lambda d: d >= "2026-12-19", "19 Nov to 13 Dec": lambda d: d < "2026-12-14", "14 to 23 Dec": lambda d: d >= "2026-12-14"}
    for name, f in blocks.items():
        pick = [i for i, d in enumerate(days) if f(d)]
        r, rows = R[pick], {}
        for j, rule in enumerate(BANDED):
            n, w = r[:, j, 1].sum(), r[:, j, 2].sum()
            rows[rule] = dict(net_per_day=round(float(r[:, j, 0].mean()), 1), trades_per_day=round(float(n / len(pick)), 1), win=round(float(w / max(n, 1)), 3),
                              avg_win=round(float(r[:, j, 3].sum() / max(w, 1)), 2), avg_loss=round(float(r[:, j, 4].sum() / max(n - w, 1)), 2), up_days=int((r[:, j, 0] > 0).sum()), days=len(pick),
                              worst_day=round(float(r[:, j, 0].min()), 1), by_band=[round(float(v), 1) for v in r[:, j, 6:].sum(0) / len(pick)])
        out[name] = rows
    return out
