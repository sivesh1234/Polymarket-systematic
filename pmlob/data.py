"""Samples, labels and inputs, all held on one device so batches are cut out without copying."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .config import Config

CONTEXT = ["mid", "time_left", "spot_vs_strike", "avg_vs_strike", "spot_move_10s", "spot_move_60s", "spot_vol_60s"]
IGNORE = -100
CONTEXT_SIGN = [-1, 1, -1, -1, -1, -1, 1]  # how each one changes when Up and Down are swapped


def load_days(folder, days, flow: bool = False) -> dict[str, np.ndarray]:
    """Prepared arrays for some days; ``flow`` adds the Binance and trade inputs from ``flow-<day>.npy``."""
    parts = [dict(np.load(Path(folder) / f"{d}.npz")) for d in days]
    if flow:
        for p, d in zip(parts, days):
            p["flow"] = np.load(Path(folder) / f"flow-{d}.npy")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "checks"}


def mids(book: np.ndarray) -> np.ndarray:
    """Mid price in cents; NaN when a side is empty or the book is crossed."""
    ask, bid = book[..., 0], book[..., 2]
    return np.where((ask > 0) & (bid > 0) & (ask > bid), (ask + bid) / 20, np.nan)


def edge_mids(book: np.ndarray) -> np.ndarray:
    """Mid price in cents where an empty side counts as 0 or 100, since moves often end there. NaN if both are empty."""
    ask, bid = book[..., 0], book[..., 2]
    mid = (np.where(ask >= 0, ask, 1000) + np.where(bid >= 0, bid, 0)) / 20
    return np.where((ask >= 0) | (bid >= 0), mid, np.nan)


def future_change(mid: np.ndarray, future: np.ndarray, k: int, smooth: int) -> np.ndarray:
    """Mean ``future`` mid over steps k-smooth+1..k ahead, minus the mid now. NaN where the horizon passes the close."""
    n, T = mid.shape
    total = np.cumsum(np.pad(np.nan_to_num(future), ((0, 0), (1, 0))), 1)
    count = np.cumsum(np.pad(np.isfinite(future), ((0, 0), (1, 0))), 1)
    out, now = np.full((n, T), np.nan), np.arange(T - k)
    c = count[:, now + k + 1] - count[:, now + k + 1 - smooth]
    with np.errstate(all="ignore"):
        out[:, :T - k] = np.where(c > 0, (total[:, now + k + 1] - total[:, now + k + 1 - smooth]) / c, np.nan) - mid[:, :T - k]
    return out


def context(raw: dict, mid: np.ndarray, fair: bool = False) -> np.ndarray:
    bps = lambda x, y: 1e4 * (x / y - 1)
    spot, strike = raw["spot"], raw["strike"][:, None]
    T = spot.shape[1]
    back = lambda k: spot[:, np.maximum(np.arange(T) - k, 0)]
    step = np.diff(spot, axis=1, prepend=spot[:, :1]) / spot * 1e4
    total = np.cumsum(step**2, 1)
    vol = np.sqrt(np.maximum(total - total[:, np.maximum(np.arange(T) - 600, 0)], 0))
    left = np.broadcast_to(1 - np.arange(1, T + 1) / T, spot.shape)
    c = [mid / 50 - 1, left, bps(spot, strike) / 10, bps(raw["twap"], strike) / 10,
         bps(spot, back(100)) / 5, bps(spot, back(600)) / 10, vol / 10]
    if fair:
        p = fair_value(spot, strike)
        c += [2 * p - 1, np.clip((100 * p - mid) / 10, -5, 5)]
    return np.nan_to_num(np.stack(c, -1)).astype(np.float32)


PRIOR_VAR, PRIOR_STEPS = 0.08, 600  # squared basis points per 100 ms step (about 50% a year), weighted as one minute of data


def fair_value(spot: np.ndarray, strike: np.ndarray) -> np.ndarray:
    """Chance that Bitcoin ends above the price to beat if it moves at random from here with its recent volatility.

    Volatility is the realised one since the market opened, pulled towards a fixed typical level while there is
    little of it. It ignores that settlement uses a 60-second average.
    """
    T = spot.shape[1]
    step = np.diff(np.log(spot), axis=1, prepend=np.log(spot[:, :1])) * 1e4
    n = np.arange(1, T + 1)
    var = (np.cumsum(step**2, 1) + PRIOR_VAR * PRIOR_STEPS) / (n + PRIOR_STEPS)
    left = np.maximum(T - n, 1)
    return torch.special.ndtr(torch.as_tensor(1e4 * np.log(spot / strike) / np.sqrt(var * left))).numpy()


def futures_inputs(fut: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Scaled futures inputs: move, net buying, volume, and the futures price against spot relative to its last 30 seconds."""
    squash = lambda x, k: np.sign(x) * np.log1p(k * np.abs(x))
    gap = np.cumsum(fut[..., 0].astype(np.float64) - flow[..., 0], 1)
    total = np.cumsum(np.pad(gap, ((0, 0), (1, 0))), 1)
    i = np.arange(gap.shape[1])
    lo = np.maximum(i - 299, 0)
    gap = gap - (total[:, i + 1] - total[:, lo]) / (i + 1 - lo)
    return np.stack([np.clip(5 * fut[..., 0], -10, 10), squash(fut[..., 1], 2), squash(fut[..., 2], 2), np.clip(gap, -10, 10)], -1)


class Samples:
    """Inputs and labels for some markets, stored compactly (prices as whole ticks, the rest in half precision)."""

    RAW_KEPT = ("book", "won", "final", "strike")  # what the trading simulation needs

    def __init__(self, raw: dict, cfg: Config, device="cpu", size_stats=None, keep_raw=True, _finish=True):
        self.cfg = cfg
        book = raw["book"]
        self.mid = mids(book).astype(np.float32)
        self.change = np.stack([future_change(self.mid.astype(np.float64), edge_mids(book), k, cfg.smooth)
                                for k in cfg.horizons], -1).astype(np.float32)
        ok = np.isfinite(self.mid) & (self.mid >= cfg.min_mid) & (self.mid <= cfg.max_mid) & np.isfinite(self.change[..., cfg.primary])
        steps = np.arange(book.shape[1])
        self.ok = ok & (steps >= cfg.first_step) & (steps <= cfg.last_step)

        a = np.array(cfg.alphas, np.float32)
        label = np.where(self.change > a, 2, np.where(self.change < -a, 0, 1))
        label = np.where(np.isfinite(self.change), label, IGNORE)  # the longest horizon can pass the close
        price = book[..., 0::2].copy()  # ticks of 0.1c: ask1, bid1, ask2, bid2, ...
        price[..., 0::2][price[..., 0::2] < 0] = 1000  # missing levels sit at the edge of the price range, with size 0
        price[..., 1::2][price[..., 1::2] < 0] = 0
        size = np.log1p(book[..., 1::2])
        picked = size[self.ok].astype(np.float64)
        self._moments = np.array([picked.size, picked.sum(), (picked**2).sum()])
        self.price = torch.as_tensor(price, dtype=torch.int16)
        self.size = torch.as_tensor(size, dtype=torch.float16)
        self.ctx = torch.as_tensor(context(raw, self.mid.astype(np.float64), cfg.fair), dtype=torch.float16)
        self.label = torch.as_tensor(label, dtype=torch.int8)
        self.mid_t = torch.as_tensor(np.nan_to_num(self.mid), dtype=torch.float32)
        won = raw["won"].astype(np.float32) if "won" in raw else np.zeros(len(book), np.float32)
        if "final" in raw:  # markets with no recorded result are settled from the prices
            won = np.where(won >= 0, won, raw["final"] >= raw["strike"]).astype(np.float32)
        self.won = torch.as_tensor(won)
        self.flow = None
        if "flow" in raw:  # btc move, btc net buying, btc volume, up buying, down buying
            f = raw["flow"]
            squash = lambda x, k: np.sign(x) * np.log1p(k * np.abs(x))
            scaled = [np.clip(5 * f[..., 0], -10, 10), squash(f[..., 1], 10), squash(f[..., 2], 10),
                      squash(f[..., 3], 1) / 3, squash(f[..., 4], 1) / 3]
            self.flow = torch.as_tensor(np.stack(scaled, -1), dtype=torch.float16)
        if cfg.futures:
            self.flow = torch.cat([self.flow, torch.as_tensor(futures_inputs(raw["fut"], raw["flow"]), dtype=torch.float16)], -1)
        self.raw = {k: raw[k] for k in self.RAW_KEPT if k in raw} if keep_raw else {}
        if _finish:
            self._finish(device, size_stats)

    def _finish(self, device, size_stats):
        if size_stats is None:
            n, total, squares = self._moments
            mean = total / n
            size_stats = (float(mean), float(np.sqrt(squares / n - mean**2)))
        self.size_stats, self.device = size_stats, device
        for k in ("price", "size", "ctx", "label", "mid_t", "flow", "won"):
            if getattr(self, k) is not None:
                setattr(self, k, getattr(self, k).to(device))
        self.size.sub_(size_stats[0]).div_(size_stats[1])
        self.sign = torch.tensor(CONTEXT_SIGN + [-1, -1] * self.cfg.fair, dtype=torch.float32, device=device)
        self.back = torch.arange(-self.cfg.window + 1, 1, device=device)

    @classmethod
    def from_days(cls, folder, days, cfg: Config, device="cpu", size_stats=None, flow=False, keep_raw=False, log=print):
        """Build day by day, so that many days fit in memory. Days with no file are skipped."""
        parts, used = [], []
        for d in days:
            path = Path(folder) / f"{d}.npz"
            if not path.exists():
                log(f"no data for {d}")
                continue
            raw = dict(np.load(path))
            if not flow:
                raw.pop("flow", None)
            if cfg.futures:
                raw["fut"] = np.load(Path(folder) / f"fut-{d}.npy")
            parts.append(cls(raw, cfg, keep_raw=keep_raw, _finish=False))
            used.append(d)
        self, counts = parts[0], [len(p.mid) for p in parts]
        for k in ("price", "size", "ctx", "label", "mid_t", "flow", "won"):
            if getattr(self, k) is not None:
                setattr(self, k, torch.cat([getattr(p, k) for p in parts]))
        for k in ("mid", "change", "ok"):
            setattr(self, k, np.concatenate([getattr(p, k) for p in parts]))
        self.raw = {k: np.concatenate([p.raw[k] for p in parts]) for k in self.raw}
        self._moments = sum(p._moments for p in parts)
        self.days, self.day_of_market = used, np.repeat(np.arange(len(parts)), counts)
        del parts
        self._finish(device, size_stats)
        return self

    def index(self, offset: int = 0, stride: int | None = None) -> np.ndarray:
        """(market, step) pairs, one every ``stride`` steps."""
        keep = np.zeros(self.ok.shape[1], bool)
        keep[self.cfg.first_step + offset::stride or self.cfg.stride] = True
        return np.argwhere(self.ok & keep)

    def batch(self, idx: torch.Tensor, mirror: torch.Tensor | None = None):
        """Inputs (N, window, 40 or 45), context (N, 7), labels (N, horizons)."""
        m, t = idx[:, 0], idx[:, 1]
        rows = t[:, None] + self.back
        p = (self.price[m[:, None], rows].float() / 10 - self.mid_t[m, t][:, None, None]) / self.cfg.price_scale
        s = self.size[m[:, None], rows].float()
        c, y = self.ctx[m, t].float(), self.label[m, t].long()
        if mirror is not None:  # the same market seen from the Down token: asks become bids
            swap = lambda x: x.unflatten(-1, (10, 2)).flip(-1).flatten(-2)
            w = mirror[:, None, None]
            p, s = torch.where(w, -swap(p), p), torch.where(w, swap(s), s)
            c = torch.where(mirror[:, None], c * self.sign, c)
            y = torch.where(mirror[:, None] & (y != IGNORE), 2 - y, y)
        x = torch.stack([p, s], -1).flatten(-2)
        if self.flow is not None:
            f = self.flow[m[:, None], rows].float()
            if mirror is not None:  # Bitcoin moves and net buying change sign; Up and Down buying swap
                g = torch.stack([-f[..., 0], -f[..., 1], f[..., 2], f[..., 4], f[..., 3]] + ([-f[..., 5], -f[..., 6], f[..., 7], -f[..., 8]] if f.shape[-1] > 5 else []), -1)
                f = torch.where(mirror[:, None, None], g, f)
            x = torch.cat([x, f], -1)
        return x, c, y
