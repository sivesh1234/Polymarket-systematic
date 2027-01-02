"""What $1,000 becomes: markets in order, at most half the money left in each, losses never topped up, gains set aside.

    python bankroll_making.py work out.json '{"pull": 0.5}' 2026-12-19 2026-12-20 ...
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import making
from pmlob import making as mk

START = 1000.0


def path(job):
    work, days, kw = job
    made, rebate, rows = 0.0, 0.0, []
    for name in days:
        d = making.Day(work, name)
        for m in d.markets:
            money = min(START, START + made)
            if money <= 0:
                break
            r = d.market(m, mk.params(**{**kw, "capital": money / 2}))
            made, rebate = made + r[0], rebate + r[1]
            rows.append((name, int(m), round(made, 2), round(rebate, 2), int(r[2]), round(r[3], 1), round(-r[4], 2)))
    return rows


if __name__ == "__main__":
    work, out, settings, *days = sys.argv[1:]
    kw = json.loads(settings)
    plain = {**kw, "pull": 9.0, "lean": 0.0}
    cases = {"signal": kw, "no signal": plain, "signal, 0.05 s delay": {**kw, "delay": 50.0}, "no signal, 0.05 s delay": {**plain, "delay": 50.0}}
    with ProcessPoolExecutor(4) as pool:
        got = dict(zip(cases, pool.map(path, [(work, days, v) for v in cases.values()])))
    json.dump(got, open(out, "w"))
    for k, rows in got.items():
        p = np.array([r[2] for r in rows])
        ends = {d: [r[2] for r in rows if r[0] == d][-1] for d in days if any(r[0] == d for r in rows)}
        print(k, "end", p[-1], "rebate", rows[-1][3], "lowest", p.min(), "largest use", max(r[6] for r in rows), "shares", round(sum(r[5] for r in rows)), "markets with fills", sum(r[4] > 0 for r in rows), "of", len(rows), ends)
