"""Momentum, mean reversion and regression in the same simulator as LOBformer, before and after NEX (14 Dec 2026).

Books: the CC0 recording huggingface.co/datasets/Fahri-5/updown-5m-polymarket-raw, rebuilt by ``baselines_data.py``.
Fixed before December was looked at:
  fit   17 Oct to 1 Nov   regression weights, and the quantiles that set the thresholds
  tune  2 to 8 Nov        lookback and threshold of each method: highest net profit with at least 100 trades
  test  10 to 13 Dec (before NEX) and 14 to 23 Dec (after). The recording has no days from 9 Nov to 9 Dec.

    python baselines.py tables <folder of day files> <folder for tables>
    python baselines.py run <folder for tables> results/baselines.json
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pmlob import evaluate as ev  # noqa: E402
from pmlob.config import history  # noqa: E402
from pmlob.data import CONTEXT, context, edge_mids, future_change, mids  # noqa: E402

span = lambda a, b: [str(d) for d in np.arange(a, np.datetime64(b) + np.timedelta64(1, "D"), dtype="datetime64[D]")]
FIT, TUNE = span("2026-10-17", "2026-11-01"), span("2026-11-02", "2026-11-08")
PRE, POST = span("2026-12-10", "2026-12-13"), span("2026-12-14", "2026-12-23")
LOOKBACKS = (1, 2, 5, 10, 30, 60)  # seconds
QUANTILES = (0.5, 0.75, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999)
STRICTER = QUANTILES + (0.9995, 0.9998, 0.9999)  # added after the first run, because most methods had picked the top quantile
FEES, DELAYS = (0.05, 0.07), (1, 3, 10)  # steps of 100 ms
LAGS = np.arange(-10, 51)  # steps around a Bitcoin move


def table(args):
    """One row per decision moment (every 0.5 s): inputs, the 30-second change, and the profit of buying each side."""
    src, dst = args
    raw, cfg = dict(np.load(src)), history()
    mid = mids(raw["book"]).astype(np.float64)
    change = future_change(mid, edge_mids(raw["book"]), cfg.hold, cfg.smooth)
    steps = np.arange(mid.shape[1])
    ok = np.isfinite(mid) & (mid >= cfg.min_mid) & (mid <= cfg.max_mid) & np.isfinite(change)
    ok &= (steps >= cfg.first_step) & (steps <= cfg.last_step) & ((steps - cfg.first_step) % cfg.stride == 0)
    idx = np.argwhere(ok)
    m, t = idx.T
    seen = lambda x, k: x[m, np.maximum(t - k, 0)]
    price = [np.nan_to_num(mid[m, t] - seen(mid, 10 * k)) for k in LOOKBACKS]
    coin = [1e4 * np.log(raw["spot"][m, t] / seen(raw["spot"], 10 * k)) for k in LOOKBACKS]
    size = np.log1p(raw["book"][m, t][:, 1::2])
    ask, bid = size[:, 0::2], size[:, 1::2]
    imbalance = [bid[:, 0] - ask[:, 0], bid[:, :5].mean(1) - ask[:, :5].mean(1), bid.mean(1) - ask.mean(1)]
    total = np.cumsum(np.pad(raw["flow"].astype(np.float64), ((0, 0), (1, 0), (0, 0))), 1)
    flow = []
    for k in (5, 20, 100):
        f = total[m, t + 1] - total[m, np.maximum(t + 1 - k, 0)]
        flow += [np.sign(f[:, 1]) * np.log1p(10 * np.abs(f[:, 1])), np.log1p(f[:, 3]) - np.log1p(f[:, 4])]
    ctx = context(raw, mid)[m, t]
    data = type("Data", (), dict(raw=raw))
    out = dict(market=m, step=t, change=change[m, t], mid=mid[m, t], price=np.stack(price, 1), coin=np.stack(coin, 1),
               x=np.concatenate([np.stack(price + coin + imbalance + flow, 1), ctx], 1),
               spread=(raw["book"][m, t, 0] - raw["book"][m, t, 2]) / 10)
    for d in DELAYS:
        for fee in FEES:
            c = replace(cfg, delay=d, fee_rate=fee)
            for name, side in (("up", 1.0), ("down", -1.0)):
                out[f"{name}|{d}|{fee}"] = ev.side_profit(data, m, t, np.full(len(m), side), c) / 100
    # How fast the market follows Bitcoin: half-second Binance moves, by exchange time (the inputs hold them 0.3 s late)
    log = np.log(raw["spot"]) * 1e4
    known = 3
    jump = np.full(mid.shape, 0.0)
    jump[:, :-known] = log[:, known:] - log[:, np.maximum(steps[known:] - 5, 0)]
    full, w = edge_mids(raw["book"]), (steps >= 100) & (steps <= 2700)
    hit = np.argwhere((np.abs(jump) >= 1.0) & w & np.isfinite(mid) & (mid >= 20) & (mid <= 80))
    keep, last = [], (-1, -99)
    for a, b in hit:  # one event per 5 s
        if a != last[0] or b - last[1] >= 50:
            keep.append((a, b))
            last = (a, b)
    e = np.array(keep, int).reshape(-1, 2)
    path = np.stack([full[e[:, 0], e[:, 1] + k] - full[e[:, 0], e[:, 1] - 10] for k in LAGS], 1) * np.sign(jump[e[:, 0], e[:, 1]])[:, None]
    np.savez(dst, event_market=e[:, 0], event_path=path, **out)
    return Path(src).stem, len(m), len(e)


@njit(cache=True)
def pick(market, step, strong, gap):
    """Same rule as ``pmlob.evaluate.pick_trades``: first signal over the bar, then none until that trade has closed."""
    out, m, free = [], -1, 0
    for i in np.flatnonzero(strong):
        if market[i] != m:
            m, free = market[i], 0
        if step[i] >= free:
            out.append(i)
            free = step[i] + gap
    return np.array(out, np.int64)


class Days:
    def __init__(self, folder, days):
        parts = [dict(np.load(Path(folder) / f"{d}.npz")) for d in days]
        n = [len(p["market"]) for p in parts]
        self.d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        self.day = np.repeat(np.arange(len(days)), n)
        self.d["market"] = self.d["market"] + 1000 * self.day
        self.days, self.event_day = days, np.repeat(np.arange(len(days)), [len(p["event_market"]) for p in parts])

    def trades(self, score, bar, delay=3):
        return pick(self.d["market"], self.d["step"], np.abs(score) > bar, delay + history().hold)

    def profit(self, k, side, delay=3, fee=0.05):
        return np.where(side > 0, self.d[f"up|{delay}|{fee}"][k], self.d[f"down|{delay}|{fee}"][k])


def judge(D, score, bar, delay=3, fee=0.05, draws=10_000):
    k = D.trades(score, bar, delay)
    if not len(k):
        return dict(trades=0)
    side, rng = np.sign(score[k]), np.random.default_rng(0)
    mine, other = D.profit(k, side, delay, fee), D.profit(k, -side, delay, fee)
    favourite = D.profit(k, np.where(D.d["mid"][k] >= 50, 1, -1), delay, fee)
    coin = ((mine + other) / 2).sum() + ev._signs(len(k), draws, rng) @ ((mine - other) / 2)
    _, g = np.unique(D.d["market"][k], return_inverse=True)
    per = np.bincount(g, mine)
    boot = np.array([per[rng.integers(0, len(per), len(per))].sum() for _ in range(draws)])
    n = len(D.days)
    r = lambda x: round(float(x), 2)
    return dict(trades=len(k), dollars=r(mine.sum()), per_day=r(mine.sum() / n), cents_per_share=r(mine.mean()), win=r((mine > 0).mean()),
                p_above_zero=float((1 + (boot <= 0).sum()) / (1 + draws)), range95=[r(v) for v in np.quantile(boot, [0.025, 0.975])],
                p_vs_coin_flip=ev._p(mine.sum(), coin), coin_flip_dollars=r(coin.mean()), favourite_dollars=r(favourite.sum()),
                by_day={d: r(v) for d, v in zip(D.days, np.bincount(D.day[k], mine, n))})


def direction(D, score):
    market, change = D.d["market"], D.d["change"]
    _, g = np.unique(market, return_inverse=True)
    scaled = score / np.abs(score).mean()
    test = ev.direction_test(g, scaled, change, history())
    big = (np.abs(change) > 10) & (score != 0)
    return dict(p=test["p_value"], z=round(float(test["statistic"] / test["draws"].std()), 2),
                right_on_big_moves=round(float((np.sign(score[big]) == np.sign(change[big])).mean()), 4))


def fit_regressions(D):
    """Ridge regression of the 30-second change, and a three-class logistic regression on LOBformer's own label."""
    from sklearn.linear_model import LogisticRegression, Ridge
    x, y = D.d["x"].astype(np.float64), D.d["change"]
    mean, sd = x.mean(0), x.std(0) + 1e-9
    z = lambda E: np.clip((E.d["x"] - mean) / sd, -8, 8)
    X = z(D)
    # every row is also shown from the Down side, as in LOBformer's training: all inputs but time left and volatility change sign
    flip = -np.ones(x.shape[1])
    n = x.shape[1] - len(CONTEXT)
    flip[[n + CONTEXT.index("time_left"), n + CONTEXT.index("spot_vol_60s")]] = 1
    raw2 = np.concatenate([x, x * flip])
    mean, sd = raw2.mean(0), raw2.std(0) + 1e-9
    X, Y = z(D), np.concatenate([y, -y])
    X = np.concatenate([X, np.clip((x * flip - mean) / sd, -8, 8)])
    ridge = Ridge(alpha=1.0).fit(X, Y)
    label = np.where(Y > 10, 2, np.where(Y < -10, 0, 1))
    pick_ = np.random.default_rng(0).permutation(len(Y))[:1_000_000]
    logit = LogisticRegression(max_iter=200).fit(X[pick_], label[pick_])
    return {"linear regression": lambda E: ridge.predict(z(E)),
            "logistic regression": lambda E: (lambda p: p[:, 2] - p[:, 0])(logit.predict_proba(z(E)))}


def run(folder, quantiles=QUANTILES):
    fit, tune, tests = Days(folder, FIT), Days(folder, TUNE), {"before NEX": Days(folder, PRE), "after NEX": Days(folder, POST)}
    column = lambda key, i, sign: (lambda E: sign * E.d[key][:, i])
    methods = {}
    for name, key, sign in (("momentum, share price", "price", 1), ("mean reversion, share price", "price", -1),
                            ("momentum, Bitcoin", "coin", 1), ("mean reversion, Bitcoin", "coin", -1)):
        methods[name] = {f"{s} s": column(key, i, sign) for i, s in enumerate(LOOKBACKS)}
    for name, f in fit_regressions(fit).items():
        methods[name] = {"all inputs": f}
    out = dict(split=dict(fit=[FIT[0], FIT[-1]], tune=[TUNE[0], TUNE[-1]], before=[PRE[0], PRE[-1]], after=[POST[0], POST[-1]]), methods={}, market={}, speed={})
    for name, options in methods.items():
        grid = []
        for look, f in options.items():
            s_fit, s_tune, s_test = f(fit), f(tune), {k: f(D) for k, D in tests.items()}
            for q in quantiles:
                bar = float(np.quantile(np.abs(s_fit), q))
                k = tune.trades(s_tune, bar)
                row = dict(lookback=look, quantile=q, bar=bar, tune_trades=len(k), tune_dollars=float(tune.profit(k, np.sign(s_tune[k])).sum()))
                for p, D in tests.items():
                    j = D.trades(s_test[p], bar)
                    row[p] = [len(j), round(float(D.profit(j, np.sign(s_test[p][j])).sum()), 2)]
                grid.append(row)
        best = max((g for g in grid if g["tune_trades"] >= 100), key=lambda g: g["tune_dollars"])
        f = options[best["lookback"]]
        entry = dict(chosen=best, combinations=len(grid), tune=judge(tune, f(tune), best["bar"]), grid=grid)
        for p, D in tests.items():
            s = f(D)
            entry[p] = dict(direction=direction(D, s), **{f"fee {fee}": judge(D, s, best["bar"], fee=fee) for fee in FEES},
                            delay={d / 10: {k: v for k, v in judge(D, s, best["bar"], delay=d).items() if k != "by_day"} for d in DELAYS})
        out["methods"][name] = entry
        print(name, best["lookback"], best["quantile"], "tune", round(best["tune_dollars"]),
              {p: (entry[p]["direction"], entry[p]["fee 0.05"]["trades"], entry[p]["fee 0.05"]["dollars"], entry[p]["fee 0.05"]["p_above_zero"]) for p in tests}, flush=True)
    for p, D in {"17 Oct to 8 Nov": Days(folder, FIT + TUNE), **tests}.items():
        path = D.d["event_path"]
        out["market"][p] = dict(spread=round(float(D.d["spread"].mean()), 3))
        ok = np.isfinite(path).all(1)
        day = np.array([path[ok & (D.event_day == i)].mean(0) for i in range(len(D.days))])
        out["speed"][p] = dict(events=int(ok.sum()), lag=(LAGS / 10).tolist(), cents=np.round(path[ok].mean(0), 4).tolist(), by_day=np.round(day, 3).tolist())
        print(p, out["market"][p], int(ok.sum()), dict(zip((LAGS / 10).tolist()[8:32:2], np.round(path[ok].mean(0), 2)[8:32:2])))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "tables":
        src, dst = Path(sys.argv[2]), Path(sys.argv[3])
        dst.mkdir(exist_ok=True, parents=True)
        jobs = [(f, dst / f.name) for f in sorted(src.glob("*.npz")) if not (dst / f.name).exists()]
        with ProcessPoolExecutor(2) as ex:
            for r in ex.map(table, jobs):
                print(*r, flush=True)
    else:
        out, more = run(sys.argv[2]), run(sys.argv[2], STRICTER)
        out["stricter bars"] = {name: dict(chosen=m["chosen"], **{p: {k: v for k, v in m[p]["fee 0.05"].items() if k != "by_day"} for p in ("before NEX", "after NEX")})
                                for name, m in more["methods"].items()}
        Path(sys.argv[3]).write_text(json.dumps(out))
