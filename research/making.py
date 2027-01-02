"""Backtest of ``pmlob.making`` on recorded days with the saved LOBformer signals.

    python making.py thin work 2026-12-20         (once a day has been fetched by mm_data.py)
    python making.py signals work live_signals.json
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pmlob import making as mk  # noqa: E402

KEYS = ("t", "kind", "px", "sz", "ask")


def thin_day(work: str, day: str) -> None:
    import mm_data
    e, off, won = mm_data.load(work, day)
    one = lambda m: mk.thin(*(np.ascontiguousarray(e[k][off[m]:off[m + 1]]) for k in KEYS))
    with ThreadPoolExecutor(2) as pool:
        got = list(pool.map(one, range(288)))
    out = Path(work) / "thin"
    out.mkdir(exist_ok=True)
    np.savez(out / f"{day}.npz", won=won, offsets=np.r_[0, np.cumsum([len(g[0]) for g in got])], **{k: np.concatenate([g[i] for g in got]) for i, k in enumerate(KEYS)})
    print(day, "events", int(off[-1]), "kept", sum(len(g[0]) for g in got), flush=True)


def signals(work: str, source: str) -> None:
    """Saved signals (rows of time, signal, chance of a rise, chance of a fall, Up price) as one array per day: (3, 288, 600)."""
    rows = np.array([r for v in json.loads(Path(source).read_text()).values() for r in v])
    day = rows[:, 0] // 86400
    (Path(work) / "sig").mkdir(exist_ok=True)
    for d in np.unique(day):
        r = rows[day == d]
        ms = np.rint((r[:, 0] - d * 86400) * 10).astype(int) - 1  # row of the market's 100 ms grid
        out = np.full((3, 288, 600), np.nan, np.float32)
        out[:, ms // 3000, ms % 3000 // 5] = r[:, 1], r[:, 2] + r[:, 3], r[:, 4]
        name = str(np.datetime64(int(d), "D"))
        np.save(Path(work) / "sig" / f"{name}.npy", out)
        print(name, "signals", len(r), "markets", int(np.isfinite(out[0]).any(1).sum()))


class Day:
    def __init__(self, work, name):
        z = np.load(Path(work) / "thin" / f"{name}.npz")
        self.name, self.won, self.off = name, z["won"], z["offsets"]
        self.e = [z[k] for k in KEYS]
        self.sig = np.load(Path(work) / "sig" / f"{name}.npy").astype(np.float64)
        self.markets = np.flatnonzero(np.isfinite(self.sig[0]).any(1) & (np.diff(self.off) > 100) & (self.won >= 0))

    def market(self, m, P, signal=None, keep=False):
        s = slice(self.off[m], self.off[m + 1])
        fills, mids = np.zeros((mk.ROWS, 6)), np.empty(3000)
        state, low, end = mk.run_market(*(x[s] for x in self.e), self.sig[0, m] if signal is None else signal, self.sig[1, m], bool(self.won[m]), P, fills, mids)
        n = min(int(state[mk.FILLS]), mk.ROWS)
        f = fills[:n]
        after = lambda k: mids[np.minimum((f[:, 0] // 100).astype(int) + k, 2999)]
        side = np.where(f[:, 1] == 0, 1.0, -1.0)
        row = [end / 100, state[mk.REBATE] / 100, state[mk.FILLS], state[mk.VOLUME], low / 100]
        for k in (10, 50, 300):  # cents a share gained against the mid 1, 5 and 30 s later
            row.append(np.nansum(side * (after(k) - f[:, 2] / 10) * f[:, 3]))
        return (row, f.copy(), mids) if keep else row


def run(days, P, change=None, workers=4) -> np.ndarray:
    """(day index, market, profit $, rebate $, fills, shares, most cash used $, mark-outs) per market. ``change(day, m)`` replaces the signal."""
    jobs = [(i, d, m) for i, d in enumerate(days) for m in d.markets]
    with ThreadPoolExecutor(workers) as pool:
        got = list(pool.map(lambda j: [j[0], j[2], *j[1].market(j[2], P, None if change is None else change(j[1], j[2]))], jobs, chunksize=16))
    return np.array(got, float)


def run_many(days, Ps, signals=None, workers=4) -> np.ndarray:
    """(settings, markets, 7): day index, market, profit $, rebate $, fills, shares, most cash used $. ``signals(day, m)``: (signals, moves), one row per setting."""
    Ps, n = np.ascontiguousarray(Ps), len(Ps)

    def one(job):
        i, d, m = job
        s = slice(d.off[m], d.off[m + 1])
        sig, move = (np.repeat(d.sig[k, m][None], n, 0) for k in (0, 1)) if signals is None else signals(d, m)
        got = mk.run_many(*(x[s] for x in d.e), sig, move, bool(d.won[m]), Ps)
        got[:, [0, 1, 4]] /= 100
        return np.column_stack([np.full(n, i), np.full(n, m), got])

    with ThreadPoolExecutor(workers) as pool:
        return np.stack(list(pool.map(one, [(i, d, m) for i, d in enumerate(days) for m in d.markets], chunksize=4)), 1)


def line(r) -> dict:
    n = len(np.unique(r[:, 0]))
    hours = len(r) / 12
    day = np.bincount(r[:, 0].astype(int), r[:, 2] + r[:, 3])
    v = r[:, 5].sum()
    return dict(per_day=round(24 * r[:, 2].sum() / hours, 1), with_rebate=round(24 * (r[:, 2] + r[:, 3]).sum() / hours, 1), up_days=f"{(day > 0).sum()}/{n}",
                fills=round(24 * r[:, 4].sum() / hours), shares=round(24 * v / hours), cents=round(100 * r[:, 2].sum() / v, 3) if v else 0,
                after=[round(float(r[:, c].sum() / v), 2) if v else 0 for c in range(7, r.shape[1])], worst_market=round(float(r[:, 2].min()), 1), most_used=round(float(-r[:, 6].min())))


if __name__ == "__main__":
    {"thin": thin_day, "signals": signals}[sys.argv[1]](*sys.argv[2:])
