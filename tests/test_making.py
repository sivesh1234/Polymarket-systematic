"""The market maker's queue, risk limit and settlement, on books small enough to check by hand."""
import numpy as np

from pmlob import making as mk


def maker(**kw):
    m = mk.Maker(mk.params(delay=0.0, **kw))
    m.on_book(0, [(0.51, 200)], [(0.49, 200)])
    m.step(100, 0.0, 0.0)
    m.step(200, 0.0, 0.0)
    return m


def test_joins_the_back_of_the_queue():
    m = maker()
    assert m.summary()["bid"] == 49 and m.summary()["ask"] == 51
    m.on_trade(300, 0.49, 200, False)  # uses up everyone ahead of us, not us
    assert m.summary()["fills"] == 0
    m.on_trade(310, 0.49, 30, False)
    assert m.summary()["held_up"] == 30


def test_cancellations_ahead_do_not_help_until_the_queue_is_shorter_than_our_place():
    m = maker()
    m.on_change(300, 0.49, 500, False)  # others joined behind us
    m.on_change(310, 0.49, 250, False)  # and some left: we still count 200 ahead
    m.on_trade(320, 0.49, 199, False)
    assert m.summary()["fills"] == 0
    m.on_trade(330, 0.49, 11, False)
    assert m.summary()["held_up"] == 10


def test_a_pair_is_worth_a_dollar():
    m = maker()
    m.on_trade(300, 0.48, 1000, False)
    m.on_trade(310, 0.52, 1000, True)
    s = m.summary()
    assert s["held_up"] == s["held_down"] == 0
    assert abs(s["cash"] - 2.0) < 1e-9  # 100 shares bought at 49c for each side: $98 for $100
    assert m.value(1) == m.value(0)


def test_no_signal_no_quotes():
    m = maker()
    m.step(300, float("nan"), float("nan"))
    m.step(400, float("nan"), float("nan"))
    assert m.summary()["bid"] is None and m.summary()["ask"] is None


def test_money_in_a_market_never_passes_the_limit():
    rng = np.random.default_rng(0)
    for capital in (100.0, 500.0):
        m = mk.Maker(mk.params(delay=300.0, capital=capital, inventory=0.1))
        mid = 50
        for t in range(100, 270_000, 100):
            if rng.random() < 0.2:
                mid = int(np.clip(mid + rng.integers(-2, 3), 10, 90))
                m.on_book(t, [(mid / 100 + 0.01 * k, 50) for k in range(1, 6)], [(mid / 100 - 0.01 * k, 50) for k in range(1, 6)])
            up = rng.random() < 0.5
            m.on_trade(t, mid / 100 + (0.02 if up else -0.02), 200, up)
            m.step(t, 0.0, 0.0)
            assert -m.summary()["cash"] <= capital + 0.01
        assert m.summary()["fills"] > 100
