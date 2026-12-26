"""Every choice the pilot makes, in one place. Fixed before training; nothing here is tuned on the test days."""
from dataclasses import asdict, dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Config:
    # Split (UTC days, by market start)
    train_days: tuple = tuple(f"2026-08-{d:02d}" for d in range(8, 17))
    val_days: tuple = ("2026-08-17", "2026-08-18")
    test_days: tuple = ("2026-08-19", "2026-08-20", "2026-08-21")
    # Samples (one step = 100 ms)
    window: int = 100
    stride: int = 5
    train_stride: int = 5  # spacing of training samples; the starting offset changes every pass
    first_step: int = 100
    last_step: int = 2690  # the main horizon still has to fit before the market closes
    min_mid: float = 5.0  # cents
    max_mid: float = 95.0
    # Labels: average mid over the last second of the horizon minus the mid now, in cents. A move counts only beyond
    # alpha, set well above the ~3.9c round-trip cost.
    horizons: tuple = (100, 300, 600)
    alphas: tuple = (5.0, 10.0, 15.0)
    smooth: int = 10
    primary: int = 1
    # Inputs
    price_scale: float = 5.0  # cents
    fair: bool = False     # add a textbook probability that Up wins, and its gap to the market price, to the context
    futures: bool = False  # add Binance futures trades (move, net buying, volume, gap to spot) to every step
    mirror_prob: float = 0.5
    # Model
    conv_filters: int = 16
    inception_filters: int = 32
    lstm_units: int = 64
    head_units: int = 64
    leaky_slope: float = 0.01
    dropout: float = 0.2
    # Training
    lr: float = 1e-3
    adam_eps: float = 1e-8
    weight_decay: float = 1e-4
    batch: int = 1024
    max_epochs: int = 30
    patience: int = 5
    grad_clip: float = 1.0
    log_every: int = 100  # training steps between points on the live dashboard
    seeds: tuple = (0, 1, 2)
    # Transformer (second model, trained after the DeepLOB runs failed their tests)
    tf_dim: int = 128
    tf_layers: int = 6
    tf_heads: int = 8
    tf_ff: int = 512
    tf_dropout: float = 0.1
    tf_lr: float = 3e-4
    tf_weight_decay: float = 0.01
    tf_warmup_steps: int = 1000
    tf_max_epochs: int = 20
    tf_patience: int = 4
    # Trading simulation
    delay: int = 3
    hold: int = 300
    shares: float = 100.0
    fee_rate: float = 0.07
    thresholds: tuple = tuple(round(0.05 * i, 2) for i in range(1, 19))
    min_val_trades: int = 100
    # Null tests
    draws: int = 10_000
    level: float = 0.01

    def dict(self):
        return asdict(self)


def history() -> Config:
    """Second study: PMData's archive from the day the 60-second settlement rule began. Fixed before any training.

    The last 21 days are the new test days, the 14 before them pick the stopping point and the trade threshold.
    """
    days = tuple(str(d) for d in np.arange("2026-08-14", "2026-12-24", dtype="datetime64[D]"))
    return replace(Config(), train_days=days[:-35], val_days=days[-35:-21], test_days=days[-21:], train_stride=10,
                   max_epochs=10, patience=2, tf_max_epochs=8, tf_patience=2)
