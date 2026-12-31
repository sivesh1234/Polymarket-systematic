"""Try every combination of the market maker's settings on some days. Settings are chosen on 14 to 18 December only.

    python tune_making.py work out 2026-12-14 2026-12-15 ...
"""
import itertools
import sys

import numpy as np

import making
from pmlob import making as mk

GRID = dict(delay=(300.0, 50.0), pull=(0.15, 0.2, 0.3, 0.5, 9.0), balance=(0.0, 0.5, 0.6, 0.7, 0.8, 0.9), last=(150_000.0, 270_000.0), lean=(0.0, 10.0, 20.0), edge=(0.5, 1.5))
SETTINGS = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]

if __name__ == "__main__":
    work, out, *days = sys.argv[1:]
    P = np.array([mk.params(**k) for k in SETTINGS])
    for day in days:
        r = making.run_many([making.Day(work, day)], P)
        np.save(f"{out}/{day}.npy", r)
        print(day, r.shape, flush=True)
