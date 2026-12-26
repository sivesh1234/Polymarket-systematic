from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from .config import Config
from .data import IGNORE, Samples
from .model import build


def _amp(model, data) -> bool:
    return getattr(model, "amp", False) and str(data.device).startswith("cuda")


@torch.no_grad()
def predict(model, data: Samples, idx: np.ndarray, batch: int = 8192) -> np.ndarray:
    """Class probabilities (N, horizons, 3)."""
    model.eval()
    i = torch.as_tensor(idx, device=data.device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=_amp(model, data)):
        return torch.cat([model(*data.batch(b)[:2]).float().softmax(-1) for b in i.split(batch)]).cpu().numpy()


def log_loss(prob: np.ndarray, label: np.ndarray) -> np.ndarray:
    """Mean negative log likelihood per horizon, over samples that have a label for it."""
    p = np.take_along_axis(prob, np.maximum(label, 0)[..., None], -1)[..., 0]
    return np.nanmean(np.where(label != IGNORE, -np.log(np.clip(p, 1e-9, 1)), np.nan), 0)


def fit(name: str, seed: int, train: Samples, val: Samples, cfg: Config, log=print, max_steps: int | None = None, report=None,
        checkpoint=None, saved=None):
    """Train one model; keep the epoch with the lowest validation loss at the main horizon.

    ``report(event, **numbers)`` is called with "train" every ``cfg.log_every`` steps, "val" after each pass and "done".
    With ``checkpoint`` (a file path) the whole training state is saved after every pass and picked up again from
    that file if it exists, so a machine that is taken away costs at most one pass; ``saved()`` is called after each save.
    """
    report = report or (lambda *a, **k: None)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(name, cfg).to(train.device)
    tf = name in ("transformer", "flow")
    lr, decay, epochs, patience = ((cfg.tf_lr, cfg.tf_weight_decay, cfg.tf_max_epochs, cfg.tf_patience) if tf else
                                   (cfg.lr, cfg.weight_decay, cfg.max_epochs, cfg.patience))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, eps=cfg.adam_eps, weight_decay=decay)
    total_steps = epochs * (len(train.index(0, cfg.train_stride)) // cfg.batch)
    # Transformer only: linear warm-up, then a cosine fall to zero over the longest possible run.
    shape = lambda s: min(1.0, (s + 1) / cfg.tf_warmup_steps) * 0.5 * (1 + math.cos(math.pi * min(s / max(total_steps, 1), 1.0)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, shape) if tf else None
    amp = _amp(model, train)
    scaler = torch.amp.GradScaler(enabled=amp)
    vi = val.index()
    vy = val.label.cpu().numpy()[vi[:, 0], vi[:, 1]].astype(np.int64)
    best, best_state, best_epoch, history = np.inf, None, -1, []
    per_pass, done, recent = max(len(train.index(0, cfg.train_stride)) // cfg.batch, 1), 0, 0.0
    first, stop = 0, False
    if checkpoint is not None and Path(checkpoint).exists():
        ck = torch.load(checkpoint, weights_only=False, map_location=train.device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        if sched:
            sched.load_state_dict(ck["sched"])
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"].cpu())  # the file is loaded onto the GPU; this state has to stay on the CPU
        if ck["cuda_rng"]:
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        best, best_state, best_epoch, history, done, stop = ck["best"], ck["best_state"], ck["best_epoch"], ck["history"], ck["done"], ck["stop"]
        first = len(history)
        log(f"{name}/{seed} resumed after pass {first}")
    for epoch in range(first, epochs):
        if stop:
            break
        t0, total, steps = time.time(), 0.0, 0
        idx = torch.as_tensor(rng.permutation(train.index(int(rng.integers(cfg.train_stride)), cfg.train_stride)), device=train.device)
        model.train()
        for b in idx.split(cfg.batch):
            if len(b) < cfg.batch:
                break
            x, c, y = train.batch(b, torch.rand(len(b), device=train.device) < cfg.mirror_prob)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(x, c)
            loss = cross_entropy(logits.float().flatten(0, 1), y.flatten())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            if sched:
                sched.step()
            total, steps, done, recent = total + loss.detach(), steps + 1, done + 1, recent + loss.detach()
            if done % cfg.log_every == 0:
                report("train", step=done, passes=epoch + steps / per_pass, loss=float(recent) / cfg.log_every, lr=opt.param_groups[0]["lr"])
                recent = 0.0
            if max_steps and steps >= max_steps:
                break
        vl = log_loss(predict(model, val, vi), vy)
        history.append(dict(epoch=epoch, train=float(total) / max(steps, 1), val=vl.tolist(), seconds=time.time() - t0))
        log(f"{name}/{seed} {history[-1]}")
        report("val", step=done, passes=epoch + 1, val=vl.tolist())
        if vl[cfg.primary] < best:
            best, best_epoch = vl[cfg.primary], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            stop = True
        if checkpoint is not None:
            tmp = Path(str(checkpoint) + ".tmp")
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), sched=sched.state_dict() if sched else None,
                            rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                            best=best, best_state=best_state, best_epoch=best_epoch, history=history, done=done, stop=stop), tmp)
            tmp.replace(checkpoint)
            if saved:
                saved()
        if stop:
            break
    model.load_state_dict(best_state)
    report("done", best_pass=best_epoch + 1)
    return model, history
