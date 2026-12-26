"""Checks on made-up data only: nothing here touches the real dataset."""
import numpy as np
import torch

from pmlob import evaluate as ev
from pmlob.book import replay
from pmlob.config import Config
from pmlob.data import CONTEXT, Samples, future_change
from pmlob.model import build
from pmlob.train import fit, predict

CFG = Config(batch=64, max_epochs=1, draws=2000, tf_dim=32, tf_layers=1, tf_heads=2, tf_ff=64, tf_max_epochs=1)


def fake(n=6, seed=0):
    """Random-walk markets with a full 10-level book, one-cent spread."""
    rng = np.random.default_rng(seed)
    T = 3000
    bid = np.clip(500 + 10 * np.cumsum(rng.integers(-1, 2, (n, T)) * (rng.random((n, T)) < 0.1), 1), 150, 850)
    k = 10 * np.arange(10)
    book = np.zeros((n, T, 40), np.float32)
    book[..., 0::4], book[..., 2::4] = bid[..., None] + 10 + k, bid[..., None] - k
    book[..., 1::2] = rng.uniform(5, 500, (n, T, 20))
    spot = 60000 * np.exp(np.cumsum(rng.normal(0, 1e-5, (n, T)), 1))
    flow = rng.normal(size=(n, T, 5)).astype(np.float32)
    flow[..., 2:] = np.abs(flow[..., 2:])
    return dict(flow=flow, book=book, spot=spot, twap=spot.copy(), strike=spot[:, 0].copy(), final=spot[:, -1].copy(),
                start=np.arange(n), won=(spot[:, -1] >= spot[:, 0]).astype(np.int8))


def test_replay_applies_changes_and_only_past_ones():
    e = np.array([0, 1, 1, 1])
    out, _ = replay(np.array([10, 20, 30]), np.array([0, 1, 1], np.int8), np.array([-1, 520, 510], np.int32),
                    np.array([0.0, 7.0, 0.0]), np.array([False, True, True]), np.array([-1, 510, 520], np.int32),
                    np.array([-1, 490, 490], np.int32), e, np.array([510], np.int32), np.array([5.0]),
                    e, np.array([490], np.int32), np.array([3.0]), np.array([9, 10, 20, 29, 30]))
    assert out[0, 0] == -1 and out[1, 0] == 510 and out[1, 4] == -1
    assert list(out[2, [0, 4]]) == [510, 520] and out[3, 0] == 510 and out[4, 0] == 520 and out[4, 1] == 7


def test_future_change():
    x = np.array([[1.0, 2, 4, np.nan, 8]])
    np.testing.assert_allclose(future_change(x, x, 2, 1)[0], [3, np.nan, 4, np.nan, np.nan])
    np.testing.assert_allclose(future_change(x, x, 2, 2)[0], [2, 2, 4, np.nan, np.nan])


def test_inputs_do_not_see_the_future():
    raw, cut = fake(), 1500
    changed = {k: v.copy() for k, v in raw.items()}
    changed["book"][:, cut + 1:, 1::2] *= 3
    changed["spot"][:, cut + 1:] *= 1.01
    changed["flow"][:, cut + 1:] += 1
    a, b = Samples(raw, CFG, size_stats=(4, 1)), Samples(changed, CFG, size_stats=(4, 1))
    i = torch.tensor([[m, cut] for m in range(6)])
    for x, y in zip(a.batch(i)[:2], b.batch(i)[:2]):
        assert torch.equal(x, y)


def test_mirror_twice_is_identity_and_flips_labels():
    s = Samples(fake(), CFG)
    i = torch.as_tensor(s.index()[:50])
    x, c, y = s.batch(i)
    mx, mc, my = s.batch(i, torch.ones(50, dtype=bool))
    assert torch.equal(my, torch.where(y >= 0, 2 - y, y)) and torch.allclose(mx[..., 0], -x[..., 2]) and torch.allclose(mx[..., 1], x[..., 3])
    assert x.shape[-1] == 45 and torch.allclose(mx[..., 40], -x[..., 40]) and torch.allclose(mx[..., 43], x[..., 44])
    assert torch.allclose(mc * s.sign, c)


def test_models_run_and_size():
    raw = fake()
    plain = Samples({k: v for k, v in raw.items() if k != "flow"}, CFG)
    for name in ("book", "context", "linear", "transformer", "flow"):
        s = Samples(raw, CFG) if name == "flow" else plain
        m, h = fit(name, 0, s, s, CFG, log=lambda *_: None, max_steps=3)
        p = predict(m, s, s.index()[:100])
        assert p.shape == (100, 3, 3) and np.allclose(p.sum(-1), 1, atol=1e-5)
    n = sum(p.numel() for p in build("context", CFG).parameters())
    assert 50_000 < n < 80_000 and len(CONTEXT) == 7


def test_resume_from_checkpoint_matches_uninterrupted(tmp_path):
    from dataclasses import replace
    s, quiet = Samples(fake(), CFG), lambda *_: None
    whole = fit("flow", 0, s, s, replace(CFG, tf_max_epochs=3), log=quiet, max_steps=3)[1]
    fit("flow", 0, s, s, replace(CFG, tf_max_epochs=3), log=quiet, max_steps=3, checkpoint=tmp_path / "c")
    ck = torch.load(tmp_path / "c", weights_only=False)
    assert len(ck["history"]) == 3
    # stop after two passes, then carry on in a new call: the third pass must match the uninterrupted run
    part = tmp_path / "p"
    class Stop(Exception): pass
    def boom():
        if len(torch.load(part, weights_only=False)["history"]) == 2:
            raise Stop
    try:
        fit("flow", 0, s, s, replace(CFG, tf_max_epochs=3), log=quiet, max_steps=3, checkpoint=part, saved=boom)
    except Stop:
        pass
    resumed = fit("flow", 0, s, s, replace(CFG, tf_max_epochs=3), log=quiet, max_steps=3, checkpoint=part)[1]
    assert [e["epoch"] for e in resumed] == [0, 1, 2]
    assert np.allclose([e["val"] for e in resumed], [e["val"] for e in whole], atol=1e-4)


def test_round_trip_costs():
    raw = fake()
    raw["book"][:] = raw["book"][:, :1]  # frozen book: a trade loses the spread and both fees
    raw["book"][..., 1::2] = 1000
    s = Samples(raw, CFG)
    ask, bid = raw["book"][0, 0, 0] / 10, raw["book"][0, 0, 2] / 10
    want = 100 * (bid - ask - 0.07 * (ask * (1 - ask / 100) + bid * (1 - bid / 100)))
    got = ev.side_profit(s, np.array([0]), np.array([500]), np.array([1.0]), CFG)
    np.testing.assert_allclose(got, want, rtol=1e-5)


def test_null_is_fair_and_finds_real_skill():
    rng = np.random.default_rng(1)
    ps = []
    for i in range(300):
        market = np.repeat(np.arange(60), 20)
        drift = np.repeat(rng.normal(size=60), 20)  # samples within a market move together
        ps.append(ev.direction_test(market, np.repeat(rng.normal(size=60), 20), drift + rng.normal(size=1200), CFG, i)["p_value"])
    ps = np.array(ps)
    assert 0.02 < (ps < 0.05).mean() < 0.09 and 0.43 < ps.mean() < 0.57
    y = rng.normal(size=1200)
    assert ev.direction_test(market, y + rng.normal(size=1200), y, CFG)["p_value"] < 0.001


def test_trading_tests_run():
    s = Samples(fake(), CFG)
    idx = s.index()
    score = np.random.default_rng(0).uniform(-1, 1, len(idx))
    r = ev.trading_test(s, idx, score, 0.5, CFG)
    assert r["trades"] > 30 and r["net_dollars"] < 0 and r["p_profit_above_zero"] > 0.9
    k = ev.pick_trades(idx, score, 0.5, CFG)
    same = np.diff(idx[k, 0]) == 0
    assert (np.diff(idx[k, 1])[same] >= CFG.delay + CFG.hold).all()
    change = s.change[idx[:, 0], idx[:, 1], CFG.primary]
    assert 0 < ev.swap_test(idx, score, change, 6, CFG)["p_value"] <= 1


def test_from_days_matches_one_load(tmp_path):
    a, b = fake(3, 1), fake(3, 2)
    np.savez(tmp_path / "d1.npz", **a)
    np.savez(tmp_path / "d2.npz", **b)
    both = Samples({k: np.concatenate([a[k], b[k]]) for k in a}, CFG)
    days = Samples.from_days(tmp_path, ["d1", "missing", "d2"], CFG, flow=True, keep_raw=True, log=lambda *_: None)
    assert days.days == ["d1", "d2"] and list(days.day_of_market) == [0, 0, 0, 1, 1, 1]
    i = torch.as_tensor(both.index()[::7])
    for x, y in zip(both.batch(i), days.batch(i)):
        assert torch.allclose(x, y, atol=2e-3)
    assert np.array_equal(both.ok, days.ok) and np.array_equal(both.raw["book"], days.raw["book"])


def test_history_split_is_in_time_order():
    from pmlob.config import history
    c = history()
    assert (len(c.train_days), len(c.val_days), len(c.test_days)) == (97, 14, 21)
    assert c.train_days[0] == "2026-08-14" and c.train_days[-1] < c.val_days[0] and c.val_days[-1] < c.test_days[0]
    assert c.test_days == tuple(sorted(c.test_days)) and c.test_days[-1] == "2026-12-23"


def test_live_market_matches_file_replay():
    """Feeding events one by one into the live engine gives the same book rows as replaying a file."""
    import polars as pl
    from pmlob.book import rebuild
    from pmlob.live import BtcFeed, Market
    from pmlob.prep import STEP_US, STEPS
    rng = np.random.default_rng(3)
    t0, n = 1_000_000_000_000, 4000
    t = np.sort(rng.integers(t0 - 5_000_000, t0 + STEPS * STEP_US, n))
    rows, m = [], Market(t0)
    events = []
    for i in range(n):
        if i % 500 == 0:
            asks = sorted(rng.choice(np.arange(50, 99), 12, replace=False) / 100)
            bids = sorted(rng.choice(np.arange(1, 50), 12, replace=False) / 100)
            sa, sb = rng.integers(1, 500, 12).astype(float), rng.integers(1, 500, 12).astype(float)
            rows.append(dict(local_timestamp=t[i], event_type="book", ask_prices=list(asks), ask_sizes=list(sa), bid_prices=list(bids), bid_sizes=list(sb),
                             best_ask=None, best_bid=None, pc_price=None, pc_size=None, pc_side=None))
            events.append((t[i], "book", list(zip(asks, sa)), list(zip(bids, sb))))
        else:
            is_ask = bool(rng.integers(2))
            p = float(rng.integers(50, 99) if is_ask else rng.integers(1, 50)) / 100
            s = float(rng.integers(0, 300))
            rows.append(dict(local_timestamp=t[i], event_type="price_change", ask_prices=None, ask_sizes=None, bid_prices=None, bid_sizes=None,
                             best_ask=0.5, best_bid=0.49, pc_price=p, pc_size=s, pc_side="SELL" if is_ask else "BUY"))
            events.append((t[i], "change", p, s, is_ask))
    d = pl.DataFrame(rows, schema_overrides=dict(ask_prices=pl.List(pl.Float64), ask_sizes=pl.List(pl.Float64), bid_prices=pl.List(pl.Float64),
                                                 bid_sizes=pl.List(pl.Float64), best_ask=pl.Float64, best_bid=pl.Float64, pc_price=pl.Float64,
                                                 pc_size=pl.Float64, pc_side=pl.String))
    grid = t0 + STEP_US * np.arange(1, STEPS + 1)
    want, _ = rebuild(d, grid)
    btc, k = BtcFeed(), 0
    for g in grid:
        while k < n and events[k][0] <= g:
            e = events[k]
            m.on_book(e[2], e[3]) if e[1] == "book" else m.on_change(e[2], e[3], e[4])
            k += 1
        m.step(int(g), btc.step(int(g)))
    assert np.array_equal(m.book, want)


def test_live_btc_feed_matches_file_version():
    import polars as pl
    from pmlob.flow import binance_grid, DAY_STEPS
    from pmlob.live import BtcFeed
    from pmlob.prep import STEP_US
    rng = np.random.default_rng(4)
    day0 = int(np.datetime64("2026-12-01", "us").astype(np.int64))
    t = np.sort(rng.integers(day0 + 1_000_000, day0 + 60_000_000, 3000))
    price, qty, bim = 50_000 + np.cumsum(rng.normal(0, 2, 3000)), rng.random(3000), rng.random(3000) < 0.5
    want = binance_grid(pl.DataFrame(dict(price=price, qty=qty, t=t, buyer_is_maker=bim)), "2026-12-01")
    feed, k, got = BtcFeed(), 0, []
    for step in range(1, 600):
        g = day0 + step * STEP_US
        while k < 3000 and t[k] <= g:  # a trade reaches us no later than it is allowed to be used
            feed.on_trade(int(t[k]), float(price[k]), float(qty[k]), bool(bim[k]), int(t[k]))
            k += 1
        got.append(feed.step(g)[:3])
    assert np.allclose(np.array(got)[20:], want[21:600], atol=1e-3)


def test_tuning_runs():
    from dataclasses import replace
    from pmlob import tune
    from pmlob.config import history
    raw = fake()
    full = Samples(raw, CFG).index()
    for trial in tune.BASE[:1] + tune.CHANGES:
        cfg = trial.config(replace(CFG, train_days=history().train_days))
        assert len(cfg.train_days) == trial.days and cfg.train_days[-1] == history().train_days[-1]
        s = Samples(raw, cfg)
        assert np.array_equal(s.index(), full)  # the same samples whatever the history length
        seen = []
        out, _ = tune.run(trial, s, s, cfg, lambda e, **k: seen.append((e, k["step"])), steps=8, log_every=4)
        assert np.isfinite(out["val"]).all() and [x for x in seen if x[0] == "val"] == [("val", k) for k in (2, 4, 6, 8)]
    assert len({t.key for t in tune.BASE + tune.CHANGES}) == 11


def test_new_inputs_run_mirror_and_use_only_the_past():
    from dataclasses import replace
    from pmlob import tune
    from pmlob.data import fair_value, futures_inputs
    raw = fake()
    raw["fut"] = np.random.default_rng(1).normal(size=raw["flow"].shape[:2] + (3,)).astype(np.float32)
    p = fair_value(raw["spot"], raw["strike"][:, None])
    assert ((p >= 0) & (p <= 1)).all() and ((p[:, -1] > 0.5) == (raw["spot"][:, -1] > raw["strike"])).all()
    later = {k: v.copy() for k, v in raw.items()}
    for k in ("spot", "fut", "flow"):
        later[k][:, 1500:] += 1  # changing what comes later must leave earlier inputs alone
    assert np.array_equal(fair_value(later["spot"], later["strike"][:, None])[:, :1500], p[:, :1500])
    assert np.array_equal(futures_inputs(later["fut"], later["flow"])[:, :1500], futures_inputs(raw["fut"], raw["flow"])[:, :1500])
    for trial in (tune.INPUTS[0], tune.INPUTS[3]):
        cfg = trial.config(replace(CFG, train_days=("d",)))
        s = Samples(raw, cfg)
        idx = torch.as_tensor(s.index()[:50])
        on = torch.ones(50, dtype=torch.bool)
        x, c, y = s.batch(idx)
        assert x.shape[-1] == 45 + 4 * cfg.futures and c.shape[-1] == 7 + 2 * cfg.fair
        s2 = Samples({**raw, "flow": raw["flow"][..., [0, 1, 2, 4, 3]] * np.array([-1, -1, 1, 1, 1], np.float32), "fut": raw["fut"] * np.array([-1, -1, 1], np.float32)}, cfg) if cfg.futures else None
        mx, mc, my = s.batch(idx, on)
        if s2 is not None:  # mirrored futures inputs equal the inputs of a market whose Bitcoin moves are reversed
            assert torch.allclose(mx[..., 45:], s2.batch(idx)[0][..., 45:], atol=2e-3)
        assert torch.allclose(mc[:, 7:], -c[:, 7:])
        out, _ = tune.run(trial, s, s, cfg, steps=4, log_every=2)
        assert np.isfinite(out["val"]).all()


def test_exit_rules_match_the_fixed_hold_and_stop_earlier():
    from dataclasses import replace
    from pmlob import exits
    cfg = replace(CFG, fee_rate=0.05)
    raw = fake(n=8)
    s = Samples(raw, cfg)
    idx = s.index()
    rng = np.random.default_rng(3)
    score = np.clip(rng.normal(0, 0.35, len(idx)), -1, 1)
    signal = np.full((8, 600), np.nan)
    signal[idx[:, 0], idx[:, 1] // 5] = score
    won = raw["won"].astype(float)
    p = exits.paths(raw["book"], won, signal, cfg)
    r = exits.run_rules(p, cfg, [exits.BASE, (0.5, 30, 2.0, None, None), (0.5, None, None, None, None), (0.5, 30, None, None, 0.2)])
    k = ev.pick_trades(idx, score, 0.5, cfg)
    want = ev.side_profit(s, idx[k, 0], idx[k, 1], np.sign(score[k]), cfg).sum() / 100
    assert r[0, 1] == len(k) and abs(r[0, 0] - want) < 1e-6  # the base rule is the simulation used everywhere else
    assert r[0, 3] == 30 * len(k) and r[1, 3] < r[0, 3] and r[2, 3] > r[0, 3] and r[3, 3] < r[0, 3]
    later = raw["book"].copy()
    later[:, 2000:] = later[:, 1999:2000]
    q = exits.paths(later, won, signal, cfg)
    early = p["t"] < 1000  # a position's first 90 seconds do not depend on the book after step 2000
    assert np.array_equal(p["value"][early][:, :180], q["value"][early][:, :180]) and np.array_equal(p["mark"][early][:, :180], q["mark"][early][:, :180])


def test_lean_model_starts_at_the_market_price_and_trains():
    from dataclasses import replace
    from pmlob import lean
    cfg = replace(CFG, tf_layers=1, tf_dim=32, tf_heads=2, tf_ff=64, batch=64, tf_max_epochs=1, log_every=2)
    s = Samples(fake(), cfg)
    torch.manual_seed(0)
    model = lean.Lean(cfg)
    idx = s.index()[:200]
    p = lean.chance_up(model, s, idx)
    assert np.allclose(p[:, 0], p[:, 1], atol=1e-5) and np.allclose(p[:, 1], np.clip(s.mid[idx[:, 0], idx[:, 1]] / 100, 0.02, 0.98), atol=2e-3)
    seen = []
    model, checks = lean.fit(0, s, s, cfg, log=lambda *_: None, report=lambda e, **k: seen.append(e), max_steps=6)
    assert checks and np.isfinite(checks[-1]["model"]) and abs(checks[-1]["market"] - lean.losses(p[:, 1:], s.won.numpy()[idx[:, 0]])[0]) < 0.5 and "val" in seen and "done" in seen
    c = lean.config()
    assert c.train_days[-1] == "2026-12-18" and c.val_days == tuple(f"2026-12-{d}" for d in range(19, 24)) and not set(c.train_days) & set(c.val_days + c.test_days)


def test_resting_orders_fill_only_when_the_price_comes_to_them():
    from dataclasses import replace
    from pmlob import resting
    cfg = replace(CFG, fee_rate=0.05)
    T = 3000
    book = np.zeros((2, T, 40), np.float32)
    book[..., 0::2] = -1
    book[..., 1::2] = 100
    book[:, :, 0], book[:, :, 2] = 510, 500        # Up: bid 50c, ask 51c
    book[0, 1100:, 0], book[0, 1100:, 2] = 500, 490  # market 0: 10 s later the ask comes down to our bid
    won, chance = np.array([1.0, 1.0]), np.full((2, 600), np.nan)
    chance[:, 200] = 0.60  # at step 1000 the model says Up is worth 60c
    for rule in resting.RULES:
        r = resting.simulate(book, won, chance, cfg, 0.05, rule)
        assert r["filled"].tolist() == [1, 0] and r["side"].tolist() == [1, 1] and r["price"].tolist() == [50, 50]
        assert abs(r["up"][0] - 80 * 0.5) < 1e-9 and r["up"][1] == 0  # $40 buys 80 shares at 50c; they pay $1 each
    assert len(resting.simulate(book, won, chance, cfg, 0.15, "harsh")["side"]) == 0  # 10c of edge is under a 15c margin
    late = book.copy()
    late[0, 1100:1300] = late[0, 1099]
    late[0, 1300:, 0], late[0, 1300:, 2] = 500, 490   # the price only comes down after the order was cancelled
    assert resting.simulate(late, won, chance, cfg, 0.05, "harsh")["filled"].tolist() == [0, 0]
    t = resting.taker(book, won, chance, cfg, 0.05)
    assert len(t["pnl"]) == 2 and abs(t["pnl"][0] - (4000 / 51) * (100 - 51 - 0.05 * 51 * 0.49) / 100) < 1e-6
    s = resting.summarise([resting.simulate(book, won, chance, cfg, 0.05, "harsh")], 1, draws=200)
    assert s["fills"] == 1 and s["orders"] == 2 and s["net_per_day"] == 40.0


def test_resting_orders_on_signals_against_the_market():
    from dataclasses import replace
    from pmlob import resting
    cfg = replace(CFG, fee_rate=0.05)
    book = np.zeros((2, 3000, 40), np.float32)
    book[..., 0::2] = -1
    book[:, :, 0], book[:, :, 2] = 410, 400         # Up: bid 40c, ask 41c, so Up is the side priced under 50c
    book[0, 1100:, 0], book[0, 1100:, 2] = 400, 390
    signal = np.full((2, 600), np.nan)
    signal[0, 200], signal[1, 200] = 0.6, -0.6      # market 0 says Up (against the market), market 1 says Down (with it)
    w = resting.against(book, signal, 0.5)
    assert w[0, 200] == 1 and np.abs(w).sum() == 1
    assert resting.against(book, signal, 0.5, with_market=True)[1, 200] == -1
    r = resting.place(book, np.array([1.0, 0.0]), w, cfg, "harsh")
    assert r["filled"].tolist() == [1] and r["price"].tolist() == [40] and abs(r["up"][0] - 100 * 0.6) < 1e-9
    assert len(resting.take(book, np.array([1.0, 0.0]), w, cfg)["pnl"]) == 1
