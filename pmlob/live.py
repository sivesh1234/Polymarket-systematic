"""Live version of the data preparation: the same arrays as ``prep`` and ``flow`` build from files, built event by event.

Nothing here talks to the network. The caller feeds in events as they arrive and calls ``step`` once per 100 ms grid
time; a market's row r is what was known at ``start + (r + 1) * 100 ms``, exactly as in ``prep.assemble``.

The Chainlink price Polymarket settles on is not public any more (it needs trading credentials), so the live
context inputs use a stand-in: the last Binance trade price at each whole second, treated as arriving
``lag_us`` later, like the Chainlink reports did in the training data. The strike and the 60-second average come
from the same stand-in, so a constant gap between Binance and Chainlink cancels out.
"""
from __future__ import annotations

import heapq
import math
from collections import deque

import numpy as np
import torch

from .config import Config
from .data import Samples, mids
from .evaluate import fills
from .flow import BINANCE_DELAY_US, FLOW
from .prep import STEP_US, STEPS

SECOND = 1_000_000


class BtcFeed:
    def __init__(self, delay_us: int = BINANCE_DELAY_US, lag_us: int = 900_000):
        self.delay, self.lag = delay_us, lag_us
        self.pending, self.n = [], 0          # trades not yet "known": (known at, order, price, signed size, size)
        self.last = math.nan                  # last price among known trades
        self.by_time = deque()                # (exchange time, price), for the second-by-second series
        self.seconds = deque(maxlen=60)       # the last 60 one-second prices
        self.next_second = None
        self.spot = self.twap = math.nan      # latest "received" one-second price and 60-second average
        self.twap_at = {}                     # 60-second average by the second it describes

    def on_trade(self, time_us: int, price: float, size: float, buyer_is_maker: bool, received_us: int):
        self.n += 1
        heapq.heappush(self.pending, (max(time_us + self.delay, received_us), self.n, price, -size if buyer_is_maker else size, size))
        self.by_time.append((time_us, price))
        if self.next_second is None:
            self.next_second = (time_us // SECOND + 1) * SECOND

    def step(self, grid_us: int):
        """Advance to one grid time. Returns (move in basis points, net taker buying, volume, spot, 60 s average)."""
        before, net, volume = self.last, 0.0, 0.0
        while self.pending and self.pending[0][0] <= grid_us:
            _, _, self.last, signed, size = heapq.heappop(self.pending)
            net, volume = net + signed, volume + size
        move = 1e4 * math.log(self.last / before) if before == before and self.last == self.last else 0.0
        while self.next_second is not None and self.next_second + self.lag <= grid_us:
            s = self.next_second
            while len(self.by_time) > 1 and self.by_time[1][0] <= s:
                self.by_time.popleft()
            if self.by_time[0][0] <= s:
                self.seconds.append(self.by_time[0][1])
                self.spot = self.by_time[0][1]
                self.twap = sum(self.seconds) / 60 if len(self.seconds) == 60 else math.nan
                self.twap_at[s] = self.twap
                self.twap_at.pop(s - 900 * SECOND, None)
            self.next_second += SECOND
        return move, net, volume, self.spot, self.twap


class Market:
    """One five-minute market: the Up token's book and the trades in it, sampled into the arrays the model reads."""

    def __init__(self, start_us: int):
        self.start = start_us
        self.book = np.zeros((STEPS, 40), np.float32)
        self.book[:, 0::2] = -1
        self.spot, self.twap = np.full((2, STEPS), np.nan)
        self.flow = np.zeros((STEPS, len(FLOW)), np.float32)
        self.strike = math.nan
        self.ask, self.bid = {}, {}  # price in tenths of a cent -> shares
        self.up_buying = self.down_buying = 0.0
        self.rows = 0  # rows written so far

    def on_book(self, asks, bids):
        """A full snapshot: lists of (price in dollars, shares)."""
        self.ask = {round(float(p) * 1000): float(s) for p, s in asks if float(s) > 0}
        self.bid = {round(float(p) * 1000): float(s) for p, s in bids if float(s) > 0}

    def on_change(self, price, size, is_ask: bool):
        side, tick, size = (self.ask if is_ask else self.bid), round(float(price) * 1000), float(size)
        if size > 0:
            side[tick] = size
        else:
            side.pop(tick, None)

    def on_trade(self, toward_up: bool, size: float):
        if toward_up:
            self.up_buying += float(size)
        else:
            self.down_buying += float(size)

    def row_at(self, grid_us: int) -> int:
        return (grid_us - self.start) // STEP_US - 1

    def step(self, grid_us: int, btc) -> int | None:
        """Record the state at one grid time (``btc`` is ``BtcFeed.step``'s result). Returns the row written, if any."""
        r = self.row_at(grid_us)
        up, down, self.up_buying, self.down_buying = self.up_buying, self.down_buying, 0.0, 0.0
        if not 0 <= r < STEPS:
            return None  # before the open the book is still followed, but nothing is recorded
        move, net, volume, spot, twap = btc
        row = self.book[r]
        row[0::2], row[1::2] = -1, 0
        for k, p in enumerate(sorted(self.ask)[:10]):
            row[4 * k], row[4 * k + 1] = p, self.ask[p]
        for k, p in enumerate(sorted(self.bid, reverse=True)[:10]):
            row[4 * k + 2], row[4 * k + 3] = p, self.bid[p]
        self.flow[r] = move, net, volume, up, down
        self.spot[r], self.twap[r] = spot, twap
        self.rows = r + 1
        return r

    def raw(self) -> dict:
        return dict(book=self.book[None], spot=self.spot[None], twap=self.twap[None], strike=np.array([self.strike]), flow=self.flow[None])

    def inputs(self, r: int, cfg: Config, size_stats):
        """Model inputs for a decision at row r, built by the same code as in training, or None if r is not tradable."""
        mid = mids(self.book[r])
        if not (cfg.first_step <= r <= cfg.last_step and np.isfinite(mid) and cfg.min_mid <= mid <= cfg.max_mid
                and math.isfinite(self.strike) and np.isfinite(self.spot[:r + 1]).all() and np.isfinite(self.twap[r])):
            return None
        data = Samples(self.raw(), cfg, "cpu", size_stats, keep_raw=False)
        x, c, _ = data.batch(torch.tensor([[0, r]]))
        return (x, c) if bool(torch.isfinite(x).all() and torch.isfinite(c).all()) else None


@torch.no_grad()
def score(models, x, c) -> np.ndarray:
    """Class probabilities (horizons, 3: down / flat / up), averaged over the trained runs."""
    return np.mean([m(x, c).float().softmax(-1)[0].numpy() for m in models], 0)


def describe_fill(market: Market, entry_row: int, exit_row: int, up: bool, cfg: Config) -> dict:
    """The simulated order: buy at the entry row's book, sell at the exit row's book, with fees. Money in dollars."""
    paid, got, back, sold = (float(v[0]) for v in fills(market.book[entry_row], market.book[exit_row], np.array([up]), cfg))
    e, x = market.book[entry_row].reshape(10, 4), market.book[exit_row].reshape(10, 4)
    no_fee = Config(**{**cfg.dict(), "fee_rate": 0.0})
    paid0, _, back0, _ = (float(v[0]) for v in fills(market.book[entry_row], market.book[exit_row], np.array([up]), no_fee))
    return dict(shares=got, sold=sold, cost=paid0 / 100, buy_fee=(paid - paid0) / 100, proceeds=back0 / 100, sell_fee=(back0 - back) / 100,
                buy_price=paid0 / got if got else None, sell_price=back0 / sold if sold else None,
                up_mid_in=None if not np.isfinite(mids(e.reshape(-1))) else float(mids(e.reshape(-1))),
                up_mid_out=None if not np.isfinite(mids(x.reshape(-1))) else float(mids(x.reshape(-1))),
                left=got - sold, cash=(back - paid) / 100)
