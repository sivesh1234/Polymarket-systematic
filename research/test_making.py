"""Score chosen settings on days that played no part in choosing them, against the same quotes with a shuffled signal.

Shuffled signal: each market gets the signals LOBformer gave, second by second, in another random market of the same day.
Real prices, trades and queues; only the link between signal and market is broken.

    python test_making.py work out.json '{"pull": 0.2}' 2026-12-19 ...      (draws: 100 per call; SEED env var for more)
"""
import json
import os
import sys

import numpy as np

import making
from pmlob import making as mk

DRAWS = int(os.environ.get("DRAWS", 100))


def main(work, out, settings, *days):
    kw, seed = json.loads(settings), int(os.environ.get("SEED", 0))
    plain = {**kw, "pull": 9.0, "lean": 0.0}
    variants = {"signal": kw, "no signal": plain, "signal, 0.05 s delay": {**kw, "delay": 50.0}, "no signal, 0.05 s delay": {**plain, "delay": 50.0},
                "signal, 20 shares": {**kw, "size": 20.0}, "signal, 1 s delay": {**kw, "delay": 1000.0}}
    P = np.array([mk.params(**v) for v in variants.values()] + [mk.params(**kw)] * DRAWS)
    n, res = len(variants), json.loads(open(out).read()) if os.path.exists(out) else {}
    for name in days:
        d = making.Day(work, name)
        rng = np.random.default_rng([seed, int(name[-2:])])
        other = {}
        for i, m in enumerate(d.markets):
            other[m] = rng.choice(d.markets[d.markets != m], DRAWS)

        def signals(day, m):
            rows = np.r_[np.full(n, m), other[m]]
            return np.ascontiguousarray(day.sig[0][rows]), np.ascontiguousarray(day.sig[1][rows])

        r = making.run_many([d], P, signals)
        harsh = making.run_many([d], np.array([mk.params(**{**kw, "crossed": 1.0})]))[0]  # alone, because it slows every setting beside it
        res[name] = dict(settings=kw, variants={k: dict(making.line(r[i]), by_market=(r[i][:, 2] + r[i][:, 3]).round(2).tolist()) for i, k in enumerate(variants)}, harsh=making.line(harsh),
                         shuffled=(r[n:, :, 2] + r[n:, :, 3]).sum(1).round(2).tolist())
        print(name, {k: v["with_rebate"] for k, v in res[name]["variants"].items()}, "shuffled", np.mean(res[name]["shuffled"]).round(1), flush=True)
        json.dump(res, open(out, "w"), default=float)


if __name__ == "__main__":
    main(*sys.argv[1:])
