"""Checks on made-up data: the baselines must trade exactly like LOBformer's simulator."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import baselines as bl  # noqa: E402
from pmlob import evaluate as ev  # noqa: E402
from pmlob.config import history  # noqa: E402
from test_pilot import fake  # noqa: E402


def test_same_trades_and_profit_as_the_main_simulator(tmp_path):
    raw = fake()
    np.savez(tmp_path / "2026-10-17.npz", **raw)
    (tmp_path / "t").mkdir()
    bl.table((tmp_path / "2026-10-17.npz", tmp_path / "t" / "2026-10-17.npz"))
    D = bl.Days(tmp_path / "t", ["2026-10-17"])
    score = D.d["price"][:, 2]
    k = D.trades(score, 0.5)
    idx = np.stack([D.d["market"], D.d["step"]], 1)
    assert len(k) > 5 and np.array_equal(k, ev.pick_trades(idx, score, 0.5, history()))
    data = type("Data", (), dict(raw=raw))
    side = np.sign(score[k])
    assert np.allclose(D.profit(k, side, 3, 0.07), ev.side_profit(data, *idx[k].T, side, history()) / 100)


def test_inputs_use_only_the_past(tmp_path):
    raw = fake()
    later = {k: v.copy() for k, v in raw.items()}
    for key in ("book", "spot", "twap", "flow"):  # scramble everything after 150 s
        later[key][:, 1501:] = later[key][::-1, 1501:]
    out = []
    for name, r in (("a", raw), ("b", later)):
        np.savez(tmp_path / f"{name}.npz", **r)
        bl.table((tmp_path / f"{name}.npz", tmp_path / f"{name}-t.npz"))
        d = np.load(tmp_path / f"{name}-t.npz")
        out.append(d["x"][d["step"] <= 1190])
    assert np.array_equal(*out)
