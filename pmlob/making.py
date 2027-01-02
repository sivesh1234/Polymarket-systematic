"""Market making on the Up/Down book with the LOBformer signal: quote both sides, lean or pull the quotes on the signal.

The same compiled functions run the backtest (``run_market``) and the live paper trader, one book event at a time.

Our orders are a bid for Up, and an offer of Up placed as a bid for Down (nothing is ever sold short). An Up share and a
Down share together always pay $1, so pairs are cashed in at once and only the difference is held to settlement.

Fills are pessimistic about the queue: an order joins behind everything shown at its price, only trades and a shrinking
queue move it forward, and every cancellation is assumed to come from behind us. Fills need a reported trade at or through our price; with
``crossed`` they also happen when the book moves through us with no trade, which is harsher than it is likely to be, since
whoever posted that order would have had to pay the taker fee to hit ours. Orders and cancellations reach the
exchange ``delay`` ms after the decision; until then the old quote can still be hit. Makers pay no fee and get 20% of the
taker's fee back as a rebate, which is reported separately.
"""
from __future__ import annotations

import numpy as np
from numba import njit

CHANGE, TRADE, CLEAR = 0, 1, 2
GRID = 1001  # prices in tenths of a cent
CASH, UP, DOWN, BID, ASK, REBATE, FILLS, VOLUME = range(8)       # state; cash in cents
PX, AHEAD, LEFT, DUE, NEXT_PX, NEXT_SIZE = range(6)              # one row per side of our quotes; DUE -1: nothing on its way
LEAN, INVENTORY, EDGE, PULL, INSIDE, SIZE, CAPITAL, DELAY, LAST, SKIP, CROSSED, HOLD, BALANCE, LEVELS = range(14)
NAMES = ["lean", "inventory", "edge", "pull", "inside", "size", "capital", "delay", "last", "skip", "crossed", "hold", "balance", "levels"]
DEFAULTS = dict(
    lean=0.0,         # cents the fair price moves for a signal of 1
    inventory=1.0,    # cents the fair price moves against us per 100 shares held
    edge=0.5,         # cents each quote must be away from the fair price
    pull=9.0,         # no quotes while the chance of a 10c move (either way) is above this
    inside=0.0,       # 1: may quote better than the best price; 0: joins the best price at most
    size=100.0,       # shares per quote
    capital=500.0,    # dollars per market in positions and resting orders together
    delay=300.0,      # ms from decision to exchange
    last=270_000.0,   # ms after the open when quoting stops
    skip=9.0,         # no quote on the side the signal is against, once it is stronger than this
    crossed=0.0,      # 1: also filled when somebody posts an offer at or below our bid without a trade being reported
    hold=0.0,         # cents an order may lag behind the price wanted before it is moved (moving loses its place in the queue)
    balance=0.0,      # a side is quoted only while it holds at least this share of the size at the best three cents of both sides
    levels=1.0,       # 1: both sides; 0: only the side the signal favours, and the side that shrinks the position
)
TICK, DEEPEST, WIDEST, REBATE_RATE = 10, 50, 60, 0.2 * 0.05
ROWS = 4000  # most fills kept per market


def params(**kw) -> np.ndarray:
    assert not set(kw) - set(DEFAULTS), kw
    return np.array([float({**DEFAULTS, **kw}[k]) for k in NAMES])


def fresh():
    """(state, quotes, asks, bids, fills) for a market about to open."""
    state, quotes = np.zeros(8), np.zeros((2, 6))
    state[BID], state[ASK] = -1, GRID
    quotes[:, PX] = quotes[:, DUE] = -1
    return state, quotes, np.zeros(GRID), np.zeros(GRID), np.zeros((ROWS, 6))


@njit(cache=True)
def _fill(state, quotes, fills, side, shares, t):
    q = quotes[side]
    shares = min(shares, q[LEFT])
    if shares <= 0:
        return
    p = q[PX] / 10
    if side == 0:
        state[UP] += shares
        state[CASH] -= shares * p
    else:
        state[DOWN] += shares
        state[CASH] -= shares * (100 - p)
    pairs = min(state[UP], state[DOWN])
    state[UP] -= pairs
    state[DOWN] -= pairs
    state[CASH] += 100 * pairs
    state[REBATE] += REBATE_RATE * shares * p * (100 - p) / 100
    n = int(state[FILLS])
    if n < len(fills):
        r = fills[n]
        r[0], r[1], r[2], r[3], r[4], r[5] = t, side, q[PX], shares, (state[BID] + state[ASK]) / 20, state[UP] - state[DOWN]
    state[FILLS] += 1
    state[VOLUME] += shares
    q[LEFT] -= shares
    if q[LEFT] <= 0.01:
        q[PX] = -1


@njit(cache=True)
def _arrive(state, quotes, asks, bids, t):
    """Orders and cancellations that have reached the exchange by ``t``."""
    for side in range(2):
        q = quotes[side]
        if 0 <= q[DUE] <= t:
            q[DUE], q[PX] = -1, -1
            p = int(q[NEXT_PX])
            crosses = p >= state[ASK] if side == 0 else p <= state[BID]
            if p >= 0 and not crosses:  # post-only: an order that would trade at once is rejected
                q[PX], q[LEFT], q[AHEAD] = p, q[NEXT_SIZE], (bids if side == 0 else asks)[p]


@njit(cache=True)
def _unwatch(watch, quotes, by):
    """Count our live quotes in or out of the table of watched prices."""
    for side in range(2):
        if quotes[side, PX] >= 0:
            watch[side, int(quotes[side, PX])] += by


@njit(cache=True)
def _hit(state, quotes, fills, t, kind, px, sz, is_ask, crossed):
    """What one book event does to our live quotes."""
    side = 1 if is_ask else 0
    q = quotes[side]
    if kind == TRADE:  # is_ask: the trade took an offer of Up
        if q[PX] >= 0:
            if px == q[PX]:
                through = max(sz - q[AHEAD], 0.0)
                q[AHEAD] = max(q[AHEAD] - sz, 0.0)
                _fill(state, quotes, fills, side, through, t)
            elif (px > q[PX]) if is_ask else (px < q[PX]):
                _fill(state, quotes, fills, side, sz, t)
    elif kind == CHANGE:
        if px == q[PX]:
            q[AHEAD] = min(q[AHEAD], sz)
        o = quotes[1 - side]
        if crossed and sz > 0 and o[PX] >= 0 and ((px <= o[PX]) if is_ask else (px >= o[PX])):
            _fill(state, quotes, fills, 1 - side, sz, t)  # somebody offers at or below our bid, or bids at or above our offer


@njit(cache=True)
def on_event(state, quotes, asks, bids, fills, t, kind, px, sz, is_ask, crossed):
    _arrive(state, quotes, asks, bids, t)
    if kind == CLEAR:
        asks[:] = 0
        bids[:] = 0
        state[BID], state[ASK] = -1, GRID
    elif kind == CHANGE and is_ask:
        asks[px] = sz
        if sz > 0:
            state[ASK] = min(state[ASK], px)
        elif px == state[ASK]:
            p = px
            while p < GRID and asks[p] <= 0:
                p += 1
            state[ASK] = p
    elif kind == CHANGE:
        bids[px] = sz
        if sz > 0:
            state[BID] = max(state[BID], px)
        elif px == state[BID]:
            p = px
            while p >= 0 and bids[p] <= 0:
                p -= 1
            state[BID] = p
    _hit(state, quotes, fills, t, kind, px, sz, is_ask, crossed)


@njit(cache=True)
def _tied(state, q, side, px, size):
    """Most cents one side can need: its live order, one on its way and a new one (``px``, ``size``) all filling.

    Shares that only close what we hold need no money: an offer of Up is then a sale of our Up shares.
    """
    cost = lambda p: p / 10 if side == 0 else 100 - p / 10
    shares, dearest = size if px >= 0 else 0.0, cost(px) if px >= 0 else 0.0
    if q[PX] >= 0:
        shares, dearest = shares + q[LEFT], max(dearest, cost(q[PX]))
    if q[DUE] >= 0 and q[NEXT_PX] >= 0:
        shares, dearest = shares + q[NEXT_SIZE], max(dearest, cost(q[NEXT_PX]))
    return max(shares - (state[DOWN] if side == 0 else state[UP]), 0.0) * dearest


@njit(cache=True)
def decide(state, quotes, asks, bids, t, signal, move, P):
    """Set the quotes wanted at ``t``. ``signal``: chance of a rise minus chance of a fall; ``move``: their sum; NaN: no signal."""
    bid, ask = state[BID], state[ASK]
    want_bid, want_ask = -1, -1
    if signal == signal and 0 < bid < ask < GRID - 1 and ask - bid <= WIDEST and t <= P[LAST] and move <= P[PULL]:
        fair = (bid + ask) / 2 + 10 * (P[LEAN] * signal - P[INVENTORY] * (state[UP] - state[DOWN]) / 100)
        want_bid = int(np.floor((fair - 10 * P[EDGE]) / TICK + 1e-9)) * TICK
        want_ask = int(np.ceil((fair + 10 * P[EDGE]) / TICK - 1e-9)) * TICK
        want_bid = min(want_bid, int(np.floor((ask - 1) / TICK)) * TICK if P[INSIDE] else int(np.floor(bid / TICK)) * TICK)
        want_ask = max(want_ask, int(np.ceil((bid + 1) / TICK)) * TICK if P[INSIDE] else int(np.ceil(ask / TICK)) * TICK)
        if want_bid < bid - DEEPEST or want_bid <= 0 or signal < -P[SKIP]:
            want_bid = -1
        if want_ask > ask + DEEPEST or want_ask >= GRID - 1 or signal > P[SKIP]:
            want_ask = -1
        if P[BALANCE] > 0:
            b, a = int(bid), int(ask)
            below, above = bids[max(b - 20, 0):b + 1].sum(), asks[a:a + 21].sum()
            if below < P[BALANCE] * (below + above):
                want_bid = -1
            if above < P[BALANCE] * (below + above):
                want_ask = -1
        if not P[LEVELS]:
            held = state[UP] - state[DOWN]
            if signal <= 0 and held >= 0:
                want_bid = -1
            if signal >= 0 and held <= 0:
                want_ask = -1
    first = 1 if state[UP] > state[DOWN] else 0  # the side that shrinks the position gets the money first
    for side in (first, 1 - first):
        q = quotes[side]
        want = want_bid if side == 0 else want_ask
        lag = want - q[PX] if side == 0 else q[PX] - want
        if want >= 0 and q[PX] >= 0 and 0 <= lag <= 10 * P[HOLD]:
            continue
        if q[DUE] < 0 and want != q[PX]:
            if want >= 0 and _tied(state, q, side, want, P[SIZE]) + _tied(state, quotes[1 - side], 1 - side, -1.0, 0.0) > 100 * P[CAPITAL] + state[CASH]:
                want = -1
            if want != q[PX]:
                q[DUE], q[NEXT_PX], q[NEXT_SIZE] = t + P[DELAY], want, P[SIZE]


@njit(cache=True, nogil=True)
def run_market(T, K, X, Z, A, signal, move, won, P, fills, mids):
    """One market. ``signal``, ``move``: one value per 0.5 s (index i is known at 0.5 i + 0.1 s). Returns (state, worst cash)."""
    state, quotes = np.zeros(8), np.zeros((2, 6))
    state[BID], state[ASK] = -1, GRID
    quotes[:, PX] = -1
    quotes[:, DUE] = -1
    asks, bids, i, low = np.zeros(GRID), np.zeros(GRID), 0, 0.0
    for step in range(3000):
        t = (step + 1) * 100
        while i < len(T) and T[i] <= t:
            on_event(state, quotes, asks, bids, fills, T[i], K[i], X[i], Z[i], A[i], P[CROSSED])
            i += 1
        _arrive(state, quotes, asks, bids, t)
        low = min(low, state[CASH])
        mids[step] = (state[BID] + state[ASK]) / 20 if state[BID] >= 0 and state[ASK] < GRID else np.nan
        k = step // 5
        decide(state, quotes, asks, bids, float(t), signal[k], move[k], P)
    return state, low, state[CASH] + 100 * (state[UP] if won else state[DOWN])


@njit(cache=True, nogil=True)
def thin(T, K, X, Z, A, near=80):
    """Keep the events near the best prices: a far level is written once, when the price first comes close to it.

    Gives the same simulation while our quotes stay within ``DEEPEST`` of the best price, on far fewer events.
    """
    n = len(T)
    asks, bids = np.zeros(GRID, np.float32), np.zeros(GRID, np.float32)
    stale_a, stale_b = np.zeros(GRID, np.bool_), np.zeros(GRID, np.bool_)
    cap = n + 1000
    ot, ok, ox, oz, oa = np.zeros(cap, np.int32), np.zeros(cap, np.int8), np.zeros(cap, np.int16), np.zeros(cap, np.float32), np.zeros(cap, np.bool_)
    m, bb, ba = 0, -1, GRID
    lo_a, hi_b = GRID, -1  # the window last written
    for i in range(n):
        if m + 2 * near + 5 >= cap:
            break
        k, p = K[i], X[i]
        if k == TRADE:
            ot[m], ok[m], ox[m], oz[m], oa[m] = T[i], k, p, Z[i], A[i]
            m += 1
            continue
        if k == CLEAR:
            asks[:] = 0
            bids[:] = 0
            stale_a[:] = False
            stale_b[:] = False
            bb, ba, lo_a, hi_b = -1, GRID, GRID, -1
            ot[m], ok[m], ox[m], oz[m], oa[m] = T[i], k, p, Z[i], A[i]
            m += 1
            continue
        if A[i]:
            asks[p] = Z[i]
            if Z[i] > 0 and p < ba:
                ba = p
            elif Z[i] <= 0 and p == ba:
                while ba < GRID and asks[ba] <= 0:
                    ba += 1
            if p <= ba + near:
                ot[m], ok[m], ox[m], oz[m], oa[m] = T[i], CHANGE, p, Z[i], True
                m += 1
                stale_a[p] = False
            else:
                stale_a[p] = True
            for q in range(max(ba, 0), min(ba + near + 1, GRID)):
                if stale_a[q]:
                    ot[m], ok[m], ox[m], oz[m], oa[m] = T[i], CHANGE, q, asks[q], True
                    m += 1
                    stale_a[q] = False
        else:
            bids[p] = Z[i]
            if Z[i] > 0 and p > bb:
                bb = p
            elif Z[i] <= 0 and p == bb:
                while bb >= 0 and bids[bb] <= 0:
                    bb -= 1
            if p >= bb - near:
                ot[m], ok[m], ox[m], oz[m], oa[m] = T[i], CHANGE, p, Z[i], False
                m += 1
                stale_b[p] = False
            else:
                stale_b[p] = True
            for q in range(max(bb - near, 0), bb + 1):
                if stale_b[q]:
                    ot[m], ok[m], ox[m], oz[m], oa[m] = T[i], CHANGE, q, bids[q], False
                    m += 1
                    stale_b[q] = False
    return ot[:m], ok[:m], ox[:m], oz[:m], oa[:m]


@njit(cache=True, nogil=True)
def run_many(T, K, X, Z, A, signals, moves, won, Ps):
    """``run_market`` for many settings or signals in one pass over the book. Rows: profit in cents, rebate, fills, shares, worst cash."""
    n, book = len(Ps), np.zeros(8)
    book[BID], book[ASK] = -1, GRID
    states, quotes, none = np.zeros((n, 8)), np.zeros((n, 2, 6)), np.zeros((0, 6))
    no_quotes = np.zeros((2, 6))
    no_quotes[:, PX] = no_quotes[:, DUE] = -1
    quotes[:, :, PX] = -1
    quotes[:, :, DUE] = -1
    asks, bids, watch = np.zeros(GRID), np.zeros(GRID), np.zeros((2, GRID), np.int32)
    low = np.zeros(n)
    harsh = Ps[:, CROSSED].max() > 0
    i, due = 0, np.inf
    for step in range(3000):
        t = float((step + 1) * 100)
        while True:
            more = i < len(T) and T[i] <= t
            now = float(T[i]) if more else t
            if due <= now:
                due = np.inf
                for c in range(n):
                    q = quotes[c]
                    if 0 <= q[0, DUE] <= now or 0 <= q[1, DUE] <= now:
                        states[c, BID], states[c, ASK] = book[BID], book[ASK]
                        _unwatch(watch, q, -1)
                        _arrive(states[c], q, asks, bids, now)
                        _unwatch(watch, q, 1)
                    for s in range(2):
                        if q[s, DUE] >= 0:
                            due = min(due, q[s, DUE])
            if not more:
                break
            k, p, z, a = K[i], X[i], Z[i], A[i]
            on_event(book, no_quotes, asks, bids, none, now, k, p, z, a, 0.0)
            if k != CLEAR and (k == TRADE or harsh or watch[1 if a else 0, p] > 0):
                for c in range(n):
                    q = quotes[c]
                    if q[0, PX] < 0 and q[1, PX] < 0:
                        continue
                    states[c, BID], states[c, ASK] = book[BID], book[ASK]
                    was0, was1 = q[0, PX], q[1, PX]
                    _hit(states[c], q, none, now, k, p, z, a, Ps[c, CROSSED])
                    if q[0, PX] != was0:
                        watch[0, int(was0)] -= 1
                    if q[1, PX] != was1:
                        watch[1, int(was1)] -= 1
            i += 1
        h = step // 5
        for c in range(n):
            low[c] = min(low[c], states[c, CASH])
            states[c, BID], states[c, ASK] = book[BID], book[ASK]
            decide(states[c], quotes[c], asks, bids, t, signals[c, h], moves[c, h], Ps[c])
            for s in range(2):
                if quotes[c, s, DUE] >= 0:
                    due = min(due, quotes[c, s, DUE])
    out = np.zeros((n, 5))
    for c in range(n):
        s = states[c]
        out[c, 0] = s[CASH] + 100 * (s[UP] if won else s[DOWN])
        out[c, 1], out[c, 2], out[c, 3], out[c, 4] = s[REBATE], s[FILLS], s[VOLUME], low[c]
    return out


class Maker:
    """The market maker on one live market, fed event by event. Times are ms after the open; prices in dollars."""

    def __init__(self, P: np.ndarray):
        self.P, (self.state, self.quotes, self.asks, self.bids, self.fills) = P, fresh()

    def _event(self, t, kind, price=0.0, size=0.0, is_ask=False):
        on_event(self.state, self.quotes, self.asks, self.bids, self.fills, float(t), kind, int(round(float(price) * 1000)), float(size), bool(is_ask), self.P[CROSSED])

    def on_book(self, t, asks, bids):
        self._event(t, CLEAR)
        for levels, is_ask in ((asks, True), (bids, False)):
            for p, s in levels:
                self._event(t, CHANGE, p, s, is_ask)

    def on_change(self, t, price, size, is_ask):
        self._event(t, CHANGE, price, size, is_ask)

    def on_trade(self, t, up_price, size, took_offer):
        self._event(t, TRADE, up_price, size, took_offer)

    def step(self, t, signal, move):
        _arrive(self.state, self.quotes, self.asks, self.bids, float(t))
        decide(self.state, self.quotes, self.asks, self.bids, float(t), float(signal), float(move), self.P)

    def value(self, up_price):
        """Dollars this market is worth to us with Up at ``up_price`` (0 to 1): 1 or 0 once it has settled."""
        s = self.state
        return float(s[CASH] / 100 + s[UP] * up_price + s[DOWN] * (1 - up_price))

    def summary(self) -> dict:
        s, f = self.state, self.fills[:min(int(self.state[FILLS]), ROWS)]
        up, down = f[f[:, 1] == 0], f[f[:, 1] == 1]
        mean = lambda x, price: float((price * x[:, 3]).sum() / x[:, 3].sum()) if len(x) else None
        live = [None if q[PX] < 0 else float(q[PX]) / 10 for q in self.quotes]
        return dict(fills=int(s[FILLS]), up_shares=float(up[:, 3].sum()), up_price=mean(up, up[:, 2] / 10), down_shares=float(down[:, 3].sum()),
                    down_price=mean(down, 100 - down[:, 2] / 10), held_up=float(s[UP]), held_down=float(s[DOWN]), cash=float(s[CASH]) / 100,
                    rebate=float(s[REBATE]) / 100, bid=live[0], ask=live[1])
