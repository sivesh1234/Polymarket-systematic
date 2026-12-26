"""Short, fixed-length training runs that change one setting at a time, compared on validation loss.

Every run takes the same number of training steps with a learning rate schedule shrunk to fit, and is scored on the
same validation samples (every ``VAL_EVERY``-th one: neighbours are half a second apart and nearly identical).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from .config import Config
from .data import IGNORE, Samples
from .model import build
from .train import _amp, log_loss, predict

STEPS, WARMUP, SCORES, VAL_EVERY = 5000, 250, 4, 4


@dataclass(frozen=True)
class Trial:
    key: str
    setting: str = "baseline"
    level: str = "today's settings"
    seed: int = 0
    lr: float = 3e-4
    window: int = 100
    days: int = 97          # the latest this many training days
    weights: tuple = (1.0, 1.0, 1.0)  # of the 10 s, 30 s and 60 s labels in the training loss
    fair: bool = False      # fair price input
    futures: bool = False   # Binance futures inputs

    def config(self, cfg: Config) -> Config:
        return replace(cfg, tf_lr=self.lr, window=self.window, train_days=cfg.train_days[-self.days:], fair=self.fair, futures=self.futures)


BASE = [Trial(f"base/{s}", seed=s) for s in (0, 1, 2)]
CHANGES = [
    Trial("lr_low/0", "Learning rate", "0.0001", lr=1e-4), Trial("lr_high/0", "Learning rate", "0.001", lr=1e-3),
    Trial("win_25/0", "History the model sees", "2.5 seconds", window=25), Trial("win_50/0", "History the model sees", "5 seconds", window=50),
    Trial("days_30/0", "Training days", "latest 30", days=30), Trial("days_60/0", "Training days", "latest 60", days=60),
    Trial("w_double/0", "Weight on the 30s label", "double", weights=(1.0, 2.0, 1.0)), Trial("w_only/0", "Weight on the 30s label", "30s only", weights=(0.0, 1.0, 0.0)),
]


INPUTS = [Trial(f"fair/{s}", "New input", "fair price", seed=s, fair=True) for s in (0, 1, 2)] + \
         [Trial(f"fut/{s}", "New input", "Binance futures trades", seed=s, futures=True) for s in (0, 1, 2)]


def repeats(t: Trial) -> list[Trial]:
    return [replace(t, key=f"{t.key.split('/')[0]}/{s}", seed=s) for s in (1, 2)]


def run(trial: Trial, train: Samples, val: Samples, cfg: Config, report=lambda *a, **k: None, steps: int = STEPS, log_every: int = 100):
    """Train the transformer for exactly ``steps`` steps. Returns the final validation loss per horizon and per day (30 s label)."""
    torch.manual_seed(trial.seed)
    rng = np.random.default_rng(trial.seed)
    model = build("flow", cfg).to(train.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.tf_lr, eps=cfg.adam_eps, weight_decay=cfg.tf_weight_decay)
    warm = max(1, WARMUP * steps // STEPS)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s / steps, 1.0))))
    amp = _amp(model, train)
    scaler = torch.amp.GradScaler(enabled=amp)
    weight = torch.tensor(trial.weights, device=train.device)
    vi = val.index()[::VAL_EVERY]
    vy = val.label.cpu().numpy()[vi[:, 0], vi[:, 1]].astype(np.int64)
    h, done, recent, p, t0 = cfg.primary, 0, 0.0, None, time.time()
    score_at = {round(steps * k / SCORES) for k in range(1, SCORES + 1)}
    while done < steps:  # a run on fewer days goes over them more than once, on shifted samples each time
        idx = torch.as_tensor(rng.permutation(train.index(int(rng.integers(cfg.train_stride)), cfg.train_stride)), device=train.device)
        for b in idx.split(cfg.batch):
            if len(b) < cfg.batch or done >= steps:
                break
            model.train()
            x, c, y = train.batch(b, torch.rand(len(b), device=train.device) < cfg.mirror_prob)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(x, c)
            each = cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="none", ignore_index=IGNORE).view_as(y)
            ok = (y != IGNORE).float()
            loss = (each * ok * weight).sum() / (ok * weight).sum()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            done, recent = done + 1, recent + (each[:, h] * ok[:, h]).detach().sum() / ok[:, h].sum()
            if done % log_every == 0:
                report("train", step=done, loss=float(recent) / log_every)
                recent = 0.0
            if done in score_at:
                p = predict(model, val, vi)
                report("val", step=done, val=log_loss(p, vy).tolist())
    day = val.day_of_market[vi[:, 0]] if hasattr(val, "day_of_market") else np.zeros(len(vi), int)
    return dict(val=log_loss(p, vy).tolist(), by_day=[float(log_loss(p[day == d], vy[day == d])[h]) for d in np.unique(day)],
                samples=len(vi), seconds=time.time() - t0), model
