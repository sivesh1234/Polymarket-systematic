"""Describe the finished test-day predictions. Nothing here picks or changes a setting."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the shared pmlob package sits one folder up

import modal

from modal_app import image, vol

app = modal.App("polymarket-lob-describe", image=image.add_local_python_source("modal_app"))
V = Path("/data")


@app.function(cpu=2, memory=24_576, timeout=1200, volumes={V: vol})
def describe():
    import numpy as np

    from pmlob import evaluate as ev
    from pmlob.config import Config
    from pmlob.data import Samples, load_days
    cfg = Config()
    d = Samples(load_days(V / "prepared", cfg.test_days), cfg, size_stats=(4, 1))
    res = json.loads((V / "runs/results.json").read_text())
    out = {}
    for name in ("context", "book", "linear"):
        z = np.load(V / "runs" / f"{name}-test.npz")
        idx, p = z["idx"], z["prob"]
        m, t = idx.T
        o = out[name] = {}
        for j, k in enumerate(cfg.horizons):
            s, y = p[:, j, 2] - p[:, j, 0], d.change[m, t, j]
            w = np.isfinite(y)
            edge = (np.sign(s) * y)[w]
            q = np.abs(s)[w]
            o[k] = {f"top {100 - c}%": [round(float(np.quantile(q, c / 100)), 3), round(float(edge[q >= np.quantile(q, c / 100)].mean()), 3)]
                    for c in (0, 50, 80, 90, 95, 99)}
            flat = z["label"][:, j] == 1
            mv = w & ~flat
            pm = 1 - p[:, j, 1]
            o[k]["big-move AUC"] = float(np.mean(np.random.default_rng(0).choice(pm[mv], 200000) > np.random.default_rng(1).choice(pm[w & flat], 200000)))
        s = p[:, 1, 2] - p[:, 1, 0]
        mid = d.mid[m, t]
        o["mean 30s score by mid 5-20,20-40,40-60,60-80,80-95"] = [round(float(s[(mid >= a) & (mid < b)].mean()), 3) for a, b in ((5, 20), (20, 40), (40, 60), (60, 80), (80, 96))]
        k = ev.pick_trades(idx, s, res[name]["threshold"], cfg)
        side = np.sign(s[k])
        pnl = ev.side_profit(d, m[k], t[k], side, cfg) / 100
        paid = np.where(side > 0, mid[k], 100 - mid[k])
        day = m[k] // 288
        o["trades"] = dict(by_day=[[int((day == i).sum()), round(float(pnl[day == i].sum()), 1)] for i in range(3)],
                           avg_win=float(pnl[pnl > 0].mean()), avg_loss=float(pnl[pnl <= 0].mean()),
                           price_paid_quantiles=np.quantile(paid, [.1, .5, .9]).tolist(), markets=int(len(np.unique(m[k]))),
                           pnl=[round(float(x), 2) for x in pnl] if name == "context" else None)
    return out


@app.local_entrypoint()
def main():
    r = describe.remote()
    Path("results/describe.json").write_text(json.dumps(r, indent=1))
    r["context"]["trades"].pop("pnl")
    print(json.dumps(r))
