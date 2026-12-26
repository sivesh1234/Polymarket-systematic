"""A model of where the market price is wrong: the chance that Up wins at settlement, learnt as a correction to the price.

The network starts out agreeing with the market (its correction is zero) and is scored against simply trusting the
price, on the same samples. The move labels of the earlier model are kept as a second task, because a market gives
only one outcome and the network would otherwise memorise markets quickly.
"""
from __future__ import annotations

import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce, cross_entropy

from .config import Config, history
from .data import IGNORE, Samples
from .model import Transformer
from .train import _amp

RECENT_FROM, RECENT_WEIGHT, AUX_WEIGHT, EVALS_PER_PASS, PATIENCE = "2026-12-14", 3.0, 0.5, 2, 3


def config() -> Config:
    """Third study (2026-12-26): train to 18 Dec, pick the stopping point and margin on 19-23 Dec, test on later days."""
    days = tuple(str(d) for d in np.arange("2026-08-14", "2026-12-26", dtype="datetime64[D]"))
    cut = lambda a, b: tuple(d for d in days if a <= d <= b)
    return replace(history(), train_days=cut("2026-08-14", "2026-12-18"), val_days=cut("2026-12-19", "2026-12-23"), test_days=cut("2026-12-24", "2026-12-25"),
                   tf_lr=1e-3, fee_rate=0.05)


def base_logit(ctx: torch.Tensor) -> torch.Tensor:
    """The market's own view: the mid price of Up as log odds (the first context value is mid / 50 - 1)."""
    return torch.logit(((ctx[:, 0].float() + 1) / 2).clamp(0.02, 0.98))


class Lean(Transformer):
    def __init__(self, cfg: Config):
        super().__init__(cfg, True)
        self.lean = nn.Linear(cfg.tf_dim, 1)
        nn.init.zeros_(self.lean.weight)
        nn.init.zeros_(self.lean.bias)

    def forward(self, x, ctx):
        z = torch.cat([self.embed(x), self.ctx_embed(ctx)[:, None]], 1) + self.pos
        h = self.norm(self.encoder(z)[:, -1])
        return self.lean(h)[:, 0].float() + base_logit(ctx), self.out(h).unflatten(-1, (-1, 3))


@torch.no_grad()
@torch.no_grad()
def chance_up(model, data: Samples, idx: np.ndarray, batch: int = 8192) -> np.ndarray:
    """(N, 2): the model's and the market's chance that Up wins."""
    model.eval()
    out = []
    with torch.autocast("cuda", dtype=torch.float16, enabled=_amp(model, data)):
        for b in torch.as_tensor(idx, device=data.device).split(batch):
            x, c, _ = data.batch(b)
            out.append(torch.stack([model(x, c)[0].float().sigmoid(), base_logit(c).sigmoid()], 1))
    return torch.cat(out).cpu().numpy()


def losses(p: np.ndarray, won: np.ndarray) -> np.ndarray:
    """Log loss of each column of ``p`` against the outcome."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(won[:, None] * np.log(p) + (1 - won[:, None]) * np.log(1 - p)).mean(0)


def fit(seed: int, train: Samples, val: Samples, cfg: Config, log=print, report=None, checkpoint=None, saved=None, max_steps: int | None = None):
    """Train; keep the check with the lowest validation loss. Returns the model and the list of checks."""
    report = report or (lambda *a, **k: None)
    torch.manual_seed(seed)
    model = Lean(cfg).to(train.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.tf_lr, eps=cfg.adam_eps, weight_decay=cfg.tf_weight_decay)
    # every pass starts at a different offset and offsets differ a little in size: a pass is the smallest, so each pass can be completed
    per_pass = max(min(len(train.index(o, cfg.train_stride)) for o in range(cfg.train_stride)) // cfg.batch, 1)
    total = cfg.tf_max_epochs * per_pass
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg.tf_warmup_steps) * 0.5 * (1 + math.cos(math.pi * min(s / total, 1.0))))
    amp = _amp(model, train)
    scaler = torch.amp.GradScaler(enabled=amp)
    days = np.array(getattr(train, "days", ["0"]))[getattr(train, "day_of_market", np.zeros(len(train.mid), int))]
    weight = torch.as_tensor(np.where(np.char.find(days, "/") >= 0, 1.0, np.where(days >= RECENT_FROM, RECENT_WEIGHT, 1.0)), dtype=torch.float32, device=train.device)
    vi = val.index()
    vwon = val.won.cpu().numpy()[vi[:, 0]]
    every = max(per_pass // EVALS_PER_PASS, 1)
    best, best_state, checks, done, bad, stop = np.inf, None, [], 0, 0, False
    if checkpoint is not None and Path(checkpoint).exists():
        ck = torch.load(checkpoint, weights_only=False, map_location=train.device)
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), scaler.load_state_dict(ck["scaler"]), sched.load_state_dict(ck["sched"])
        best, best_state, checks, done, bad, stop = ck["best"], ck["best_state"], ck["checks"], ck["done"], ck["bad"], ck["stop"]
        log(f"lean/{seed} resumed at step {done}")
    recent, t0 = 0.0, time.time()
    while not stop and done < total:
        epoch = done // per_pass
        rng = np.random.default_rng(seed * 1000 + epoch)  # so that a resumed run goes over the same samples
        idx = torch.as_tensor(rng.permutation(train.index(int(rng.integers(cfg.train_stride)), cfg.train_stride)), device=train.device)
        gen = torch.Generator(device=train.device).manual_seed(seed * 1000 + epoch)
        for b in idx.split(cfg.batch)[done % per_pass:per_pass]:
            model.train()
            mirror = torch.rand(len(b), device=train.device, generator=gen) < cfg.mirror_prob
            x, c, y = train.batch(b, mirror)
            won = train.won[b[:, 0]]
            won = torch.where(mirror, 1 - won, won)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logit, moves = model(x, c)
            w = weight[b[:, 0]]
            main = (bce(logit.float(), won, reduction="none") * w).sum() / w.sum()
            loss = main + AUX_WEIGHT * cross_entropy(moves.float().flatten(0, 1), y.flatten(), ignore_index=IGNORE)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            done, recent = done + 1, recent + main.detach()
            if done % cfg.log_every == 0:
                report("train", step=done, passes=done / per_pass, loss=float(recent) / cfg.log_every, lr=opt.param_groups[0]["lr"])
                recent = 0.0
            if done % every == 0 or (max_steps and done >= max_steps):
                log(f"lean/{seed} check at step {done}")
                model_loss, market_loss = losses(chance_up(model, val, vi), vwon)
                checks.append(dict(passes=done / per_pass, model=float(model_loss), market=float(market_loss), seconds=time.time() - t0))
                log(f"lean/{seed} {checks[-1]}")
                report("val", step=done, passes=done / per_pass, val=[float(market_loss), float(model_loss), float(model_loss - market_loss)])
                if model_loss < best:
                    best, bad = float(model_loss), 0
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    bad += 1
                    stop = bad >= PATIENCE
                if checkpoint is not None:
                    tmp = Path(str(checkpoint) + ".tmp")
                    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), sched=sched.state_dict(), best=best, best_state=best_state,
                                    checks=checks, done=done, bad=bad, stop=stop), tmp)
                    tmp.replace(checkpoint)
                    log(f"lean/{seed} checkpoint written")
                    if saved:
                        saved()
                        log(f"lean/{seed} checkpoint committed")
                if stop or (max_steps and done >= max_steps):
                    stop = True
                    break
    model.load_state_dict(best_state)
    report("done", best_pass=min(checks, key=lambda c: c["model"])["passes"])
    return model, checks
