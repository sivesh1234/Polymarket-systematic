"""Full 24-hour paper run against random favourite buying, on real live prices and real settlements.

    python paper_null.py        (needs numpy and matplotlib; reads results/, writes results/ and charts/)

results/paper-live-prices.npz holds, for every market in the run, the Up mid price the paper trader saw every 0.5 s
while the market was tradable (5c to 95c, more than 31 s left), and Polymarket's own result. Random trader: pick as
many markets as the model traded, a random moment in the window, buy the side above 50c for about $40 at mid + 0.5c
with the 0.05 fee, hold to settlement. Two ways of picking: each market at most once (as in the 55-trade look) and
with repeats, which also counts the luck of which markets came up.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SIMS = 50_000


def load():
    d = np.load(HERE / "results/paper-live-prices.npz")
    trades = json.loads((HERE / "results/paper-trades.json").read_text())[14:]  # trade 15 on: the current rule
    return d, trades


def null(d, lo, hi, start, end, n, cap=100.0, slip=0.5, seed=1, paths=False):
    rng = np.random.default_rng(seed)
    market = d["time"] // 300 * 300
    left, won_up = market + 300 - d["time"], dict(zip(d["start"].tolist(), d["up_won"].tolist()))
    fav = np.maximum(d["up_mid"], 100 - d["up_mid"])
    ok = (left >= lo) & (left <= hi) & (market >= start) & (market < end) & (fav <= cap)
    market, fav, up = market[ok].astype(int), fav[ok], d["up_mid"][ok] >= 50
    won = np.array([won_up[m] for m in market.tolist()]) == up
    price = np.minimum(fav + slip, 99.9) / 100
    profit = np.minimum(100, np.floor(40 / price)) * (won - price - 0.05 * price * (1 - price))
    by_market = [profit[market == m] for m in np.unique(market)]
    k = len(by_market)
    draws = np.array([p[rng.integers(0, len(p), SIMS)] for p in by_market])
    once = None
    if k >= n:
        once = np.take_along_axis(draws, rng.random((k, SIMS)).argsort(0)[:n], 0).sum(0)
    picked = draws[rng.integers(0, k, (n, SIMS)), np.arange(SIMS)]
    if paths:
        return picked.cumsum(0)
    repeats = picked.sum(0)
    return k, once, repeats


def main():
    d, trades = load()
    pnl = np.array([t["pnl"] for t in trades])
    first = int(trades[0]["slug"].split("-")[-1])
    end, cut = 1798316100, 1798281000  # last market the run could trade in full; the 10:30 look
    rows, keep = {}, {}
    for part, p, a, b in (("full", pnl, first, end), ("first55", pnl[:55], first, cut), ("last47", pnl[55:], cut, end)):
        for name, lo, hi, cap in (("final minute", 30, 60, 100), ("final two minutes", 30, 120, 100), ("final two minutes, under 85c", 30, 120, 85)):
            k, once, rep = null(d, lo, hi, a, b, len(p), cap)
            keep[part, name] = rep
            rows[f"{part}: {name}"] = dict(model=round(float(p.sum()), 2), trades=len(p), tradable_markets=k, random_mean=round(float(rep.mean()), 1),
                                           p_with_repeats=float((rep >= p.sum()).mean()), p_each_market_once=None if once is None else float((once >= p.sum()).mean()))
    boot = pnl[np.random.default_rng(1).integers(0, len(pnl), (SIMS, len(pnl)))].sum(1)
    rows["profit above zero (bootstrap of the trades)"] = dict(p=float((boot <= 0).mean()), low=round(float(np.quantile(boot, .025))), high=round(float(np.quantile(boot, .975))))
    (HERE / "results/paper-null-full-run.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(rows, indent=1))
    chart(pnl.sum(), [(n, keep["full", n], rows[f"full: {n}"]["p_with_repeats"]) for n in ("final minute", "final two minutes")])
    running(pnl, null(d, 30, 120, first, end, len(pnl), paths=True))


def chart(model, panels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(7, 7.6), sharex=True, dpi=170)
    for ax, (name, x, p) in zip(axes, panels):
        ax.hist(x, bins=np.arange(-900, 1000, 40), color="#c9c9c7", rwidth=0.94)
        top = ax.get_ylim()[1] * 1.22
        ax.set_ylim(0, top)
        ax.axvline(x.mean(), color="#52514e", ls="--", lw=1.5, ymax=0.86)
        ax.axvline(model, color="#2a78d6", lw=3, ymax=0.86)
        m = f"{'+' if x.mean() >= 0 else '-'}${abs(x.mean()):.0f}"
        ax.text(x.mean() - 15, top * .88, f"random average {m}", ha="right", color="#52514e", fontsize=11)
        ax.text(model + 15, top * .88, f"the model +${model:.0f}", color="#0b0b0b", fontsize=11, weight="bold")
        ax.set_title(f"Buying the favourite in the {name}:\nrandom does as well {p:.0%} of the time", loc="left", fontsize=13, weight="bold")
        ax.set_yticks([])
        ax.spines[["top", "left", "right"]].set_visible(False)
    axes[1].set_xlabel("Profit over 102 trades, in dollars (50,000 random traders on the same real markets,\n23:25 on 25 December to 20:15 on 26 December, UTC)", fontsize=10)
    fig.tight_layout(h_pad=2)
    fig.savefig(HERE / "charts/paper_vs_random_favourite_full_run.png")



def running(pnl, paths):
    import matplotlib.pyplot as plt

    n = np.arange(len(pnl) + 1)
    (lo, hi), mid = (np.c_[[0, 0], np.quantile(paths, [.05, .95], axis=1)], np.r_[0, paths.mean(1)])
    fig, ax = plt.subplots(figsize=(7, 4.4), dpi=170)
    ax.fill_between(n, lo, hi, color="#e6e5e2", lw=0)
    ax.plot(n, mid, color="#52514e", ls="--", lw=1.5)
    ax.plot(n, np.r_[0, pnl.cumsum()], color="#2a78d6", lw=2.2)
    ax.axhline(0, color="#b5b4b0", lw=0.8)
    ax.text(103, pnl.sum(), f"the model\n+${pnl.sum():.0f}", color="#0b0b0b", fontsize=11, weight="bold", va="center")
    ax.text(103, mid[-1], f"random\naverage\n+${mid[-1]:.0f}", color="#52514e", fontsize=11, va="center")
    ax.text(100, -190, "9 in 10 random traders\nend inside the grey band", color="#52514e", fontsize=10, ha="right")
    ax.set_xlim(0, 122)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.yaxis.set_major_formatter(lambda v, _: f"-${-v:.0f}" if v < 0 else f"${v:.0f}")
    ax.grid(axis="y", color="#efeeeb", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("Trades, in order", fontsize=11)
    ax.set_title("Running profit after fees, 24 hours of paper trading", loc="left", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(HERE / "charts/paper_running_profit.png")


if __name__ == "__main__":
    main()
