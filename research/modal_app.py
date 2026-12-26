"""Run the pilot on Modal.

    modal run modal_app.py::prep.prepare       # download from Hugging Face, rebuild books (CPU)
    modal run --detach modal_app.py::app.train # 6 network runs + 3 baseline runs (GPU), then the one-off test evaluation
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the shared pmlob package sits one folder up

import modal

REPO = "mileswangs/polymarket-btc-updown-5m-orderbook-tick-data"
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.16.0", "numpy==2.5.3", "polars==2.2.0", "numba==0.68.1", "huggingface_hub", "requests")
         .add_local_python_source("pmlob"))
prep = modal.App("polymarket-lob-prep", image=image)  # CPU only, so it runs without a payment method
app = modal.App("polymarket-lob", image=image)
vol = modal.Volume.from_name("polymarket-lob", create_if_missing=True)
board = modal.Dict.from_name("pmlob-metrics", create_if_missing=True)  # read by the live dashboard (modal_dash.py)
V = Path("/data")
GPU = ["L4", "T4", "A10"]  # whichever is free; all need a payment method on the Modal account


@prep.function(cpu=2, memory=12_288, timeout=1800, volumes={V: vol}, max_containers=7)
def prepare_one(day: str):
    import tempfile

    import numpy as np
    from huggingface_hub import snapshot_download

    from pmlob.prep import prepare_day
    d = np.datetime64(day)
    want = ["markets.parquet", f"l2/date={day}/*"] + [f"chainlink_streams*/date={d + k}/*" for k in (-1, 0, 1)]
    with tempfile.TemporaryDirectory() as tmp:
        snapshot_download(REPO, repo_type="dataset", local_dir=tmp, allow_patterns=want)
        r = prepare_day(tmp, day)
    (V / "prepared").mkdir(exist_ok=True)
    np.savez(V / "prepared" / f"{day}.npz", **r)
    vol.commit()
    return day, r["checks"].tolist()


@prep.function(cpu=2, memory=8_192, timeout=1800, volumes={V: vol}, max_containers=7)
def flow_one(day: str):
    import tempfile

    import numpy as np
    from huggingface_hub import snapshot_download

    from pmlob.flow import prepare_flow
    with tempfile.TemporaryDirectory() as tmp:
        snapshot_download(REPO, repo_type="dataset", local_dir=tmp, allow_patterns=["markets.parquet", f"trades/date={day}/*"])
        f = prepare_flow(tmp, day)
    np.save(V / "prepared" / f"flow-{day}.npy", f)
    vol.commit()
    return day, f.shape


@prep.local_entrypoint()
def flow():
    from pmlob.config import Config
    c = Config()
    for r in flow_one.map(c.train_days + c.val_days + c.test_days):
        print(r)


@app.function(gpu=GPU, cpu=4, memory=32_768, timeout=3 * 3600, volumes={V: vol}, max_containers=3)
def train_one(name: str, seed: int):
    import torch

    from pmlob.config import Config
    from pmlob.data import Samples, load_days
    from pmlob.train import fit
    cfg = Config()
    vol.reload()
    flow = name == "flow"
    train = Samples(load_days(V / "prepared", cfg.train_days, flow), cfg, "cuda")
    val = Samples(load_days(V / "prepared", cfg.val_days, flow), cfg, "cuda", train.size_stats)
    model, history = fit(name, seed, train, val, cfg)
    (V / "runs").mkdir(exist_ok=True)
    torch.save(dict(state=model.state_dict(), history=history, size_stats=train.size_stats, config=cfg.dict()),
               V / "runs" / f"{name}-{seed}.pt")
    vol.commit()
    return name, seed, history


@app.function(gpu=GPU, cpu=4, memory=32_768, timeout=3600, volumes={V: vol})
def evaluate(names=("context", "book", "linear"), out_name="results.json"):
    """The only place the test days are opened."""
    import numpy as np
    import torch

    from pmlob import evaluate as ev
    from pmlob.config import Config
    from pmlob.data import Samples, load_days
    from pmlob.model import build
    from pmlob.train import log_loss, predict
    cfg, out = Config(), {}
    vol.reload()
    for name in names:
        runs = [torch.load(V / "runs" / f"{name}-{s}.pt", weights_only=False) for s in cfg.seeds]
        prob = {}
        for part, days in (("val", cfg.val_days), ("test", cfg.test_days)):
            data = Samples(load_days(V / "prepared", days, name == "flow"), cfg, "cuda", runs[0]["size_stats"])
            idx, ps = data.index(), []
            for r in runs:
                m = build(name, cfg).cuda()
                m.load_state_dict(r["state"])
                ps.append(predict(m, data, idx))
            prob[part] = (data, idx, np.mean(ps, 0))
        data, idx, p = prob["val"]
        h = cfg.primary
        threshold = ev.choose_threshold(data, idx, p[:, h, 2] - p[:, h, 0], cfg)
        data, idx, p = prob["test"]
        label = data.label.cpu().numpy()[idx[:, 0], idx[:, 1]].astype(np.int64)
        res = dict(threshold=threshold, log_loss=log_loss(p, label).tolist(),
                   accuracy=[float((p[:, j].argmax(-1) == label[:, j])[label[:, j] >= 0].mean()) for j in range(len(cfg.horizons))],
                   class_share=[(np.bincount(label[label[:, j] >= 0, j], minlength=3) / (label[:, j] >= 0).sum()).tolist() for j in range(len(cfg.horizons))],
                   horizons={})
        for j, k in enumerate(cfg.horizons):
            s, y = p[:, j, 2] - p[:, j, 0], data.change[idx[:, 0], idx[:, 1], j]
            w = np.isfinite(y)
            d = ev.direction_test(idx[w, 0], s[w], y[w], cfg)
            d.pop("draws")
            moved = w & (label[:, j] != 1)
            res["horizons"][k] = dict(direction=d, swap=ev.swap_test(idx[w], s[w], y[w], len(data.mid), cfg),
                                      right_direction_when_it_moves=float((np.sign(s) == np.sign(y))[moved].mean()))
        res["trading"] = ev.trading_test(data, idx, p[:, h, 2] - p[:, h, 0], threshold, cfg)
        np.savez_compressed(V / "runs" / f"{name}-test.npz", idx=idx, prob=p, label=label)
        out[name] = res
    (V / "runs" / out_name).write_text(json.dumps(out, indent=1))
    vol.commit()
    return out


@prep.local_entrypoint()
def prepare():
    from pmlob.config import Config
    c = Config()
    for r in prepare_one.map(c.train_days + c.val_days + c.test_days):
        print(r)


# ---------------------------------------------------------------- second study: PMData history, fresh test days

@app.function(cpu=2, memory=12_288, timeout=3600, volumes={V: vol}, max_containers=12, retries=1,
              secrets=[modal.Secret.from_name("pmdata")])
def ingest_one(day: str):
    import os
    import tempfile

    import numpy as np

    from pmlob.pmdata import fetch_day, prepare_bundle
    out = V / "hist" / f"{day}.npz"
    vol.reload()
    if not out.exists():
        with tempfile.TemporaryDirectory() as tmp:
            fetch_day(day, Path(tmp), os.environ["PMDATA_API_KEY"])
            r = prepare_bundle(Path(tmp), day)
        out.parent.mkdir(exist_ok=True)
        np.savez(out, **r)
        vol.commit()
    r = np.load(out)
    c, b = r["checks"], r["book"]
    info = dict(day=day, files=int(r["files"]), best_price_match=round(float((c[1] + c[2]) / max(2 * c[0], 1)), 4),
                two_sided=round(float(((b[..., 0] > 0) & (b[..., 2] > 0)).mean()), 3), resolved=int((r["won"] >= 0).sum()),
                outcome_match=round(float(((r["final"] >= r["strike"]) == r["won"])[r["won"] >= 0].mean()), 4))
    old = V / "prepared" / f"{day}.npz"
    if old.exists():  # the free sample covers some of the same days: the two routes should agree
        info["same_as_sample"] = round(float((np.load(old)["book"] == b).mean()), 5)
    return info


@app.function(gpu=["L4", "A10"], cpu=4, memory=49_152, timeout=8 * 3600, volumes={V: vol}, max_containers=6)
def train_hist(name: str, seed: int):
    import torch

    from pmlob.config import history
    from pmlob.data import Samples
    from pmlob.train import fit
    import time
    cfg = history()
    tf = name in ("transformer", "flow")
    state = dict(model=name, seed=seed, started=time.time(), status="loading data", gpu=torch.cuda.get_device_name(0),
                 max_passes=cfg.tf_max_epochs if tf else cfg.max_epochs, train=[], val=[])

    def report(event=None, **kw):
        if event == "train":
            state["train"].append([round(kw["passes"], 4), round(kw["loss"], 5)])
            state["lr"] = kw["lr"]
        elif event == "val":
            state["val"].append([kw["passes"]] + [round(v, 5) for v in kw["val"]])
        elif event == "done":
            state.update(status="finished", best_pass=kw["best_pass"])
        state["updated"] = time.time()
        try:  # the dashboard must never be able to stop a run
            board[f"{name}/{seed}"] = state
        except Exception as e:
            print("dashboard update failed:", repr(e)[:200])

    vol.reload()
    final, ck = V / "runs" / f"hist-{name}-{seed}.pt", V / "runs" / f"hist-{name}-{seed}.ckpt"
    if final.exists():  # the machine was taken away after the run had already finished
        return name, seed, torch.load(final, weights_only=False)["history"]
    if ck.exists():  # taken away mid-run: carry on from the last finished pass, and keep the dashboard's lines up to there
        try:
            old, n = board[f"{name}/{seed}"], len(torch.load(ck, weights_only=False, map_location="cpu")["history"])
            state.update(started=old["started"], train=[p for p in old["train"] if p[0] <= n], val=[p for p in old["val"] if p[0] <= n])
        except Exception as e:
            print("dashboard history not restored:", repr(e)[:200])
    report()
    flow = name == "flow"
    train = Samples.from_days(V / "hist", cfg.train_days, cfg, "cuda", flow=flow)
    val = Samples.from_days(V / "hist", cfg.val_days, cfg, "cuda", train.size_stats, flow=flow)
    print(name, seed, "train days", len(train.days), "samples", len(train.index(0, cfg.train_stride)), "val days", len(val.days))
    state.update(status="training", steps_per_pass=len(train.index(0, cfg.train_stride)) // cfg.batch)
    model, history_ = fit(name, seed, train, val, cfg, report=report, checkpoint=ck, saved=vol.commit)
    torch.save(dict(state=model.state_dict(), history=history_, size_stats=train.size_stats, config=cfg.dict()), final)
    ck.unlink()
    vol.commit()
    return name, seed, history_


@app.function(gpu=["L4", "A10"], cpu=4, memory=49_152, timeout=3600, volumes={V: vol})
def preview_hist(seeds: tuple, name: str = "flow"):
    """An early look at finished runs that does NOT open the test days: the trading rule's threshold is chosen on the
    first half of the validation days and traded on the second half. Each run alone, then all of them averaged."""
    import numpy as np
    import torch

    from pmlob import evaluate as ev
    from pmlob.config import history
    from pmlob.data import Samples
    from pmlob.model import build
    from pmlob.train import predict
    cfg, out = history(), {}
    vol.reload()
    runs = {s: torch.load(V / "runs" / f"hist-{name}-{s}.pt", weights_only=False) for s in seeds}
    data = Samples.from_days(V / "hist", cfg.val_days, cfg, "cuda", runs[seeds[0]]["size_stats"], flow=name == "flow", keep_raw=True)
    idx, h, half = data.index(), cfg.primary, len(data.days) // 2
    late = data.day_of_market[idx[:, 0]] >= half
    prob = {}
    for s, r in runs.items():
        m = build(name, cfg).cuda()
        m.load_state_dict(r["state"])
        prob[str(s)] = predict(m, data, idx)
    if len(seeds) > 1:
        prob["all"] = np.mean(list(prob.values()), 0)
    for key, p in prob.items():
        score = p[:, h, 2] - p[:, h, 0]
        threshold = ev.choose_threshold(data, idx[~late], score[~late], cfg)
        res = ev.trading_test(data, idx[late], score[late], threshold, cfg, keep_draws=True)
        y = data.change[idx[late, 0], idx[late, 1], h]
        w = np.isfinite(y)
        d = ev.direction_test(idx[late, 0][w], score[late][w], y[w], cfg)
        d.pop("draws")
        out[key] = dict(threshold=threshold, threshold_days=data.days[:half], traded_days=data.days[half:], trading=res, direction=d,
                        best_val_loss=None if key == "all" else min(e["val"][h] for e in runs[int(key)]["history"]),
                        passes=None if key == "all" else len(runs[int(key)]["history"]))
    return out


@app.function(gpu=["L4", "A10"], cpu=4, memory=49_152, timeout=3600, volumes={V: vol})
def early_test_hist(seed: int, name: str = "flow"):
    """Sivesh's early look (2026-12-25): ONE finished run on the fresh test days, before the three-run test.
    This opens the test days a first time, so this and the three-run test are each judged at 0.5%.
    Threshold from all validation days, exactly as in ``evaluate_hist``."""
    import numpy as np
    import torch

    from pmlob import evaluate as ev
    from pmlob.config import history
    from pmlob.data import Samples
    from pmlob.model import build
    from pmlob.train import predict
    cfg = history()
    vol.reload()
    run = torch.load(V / "runs" / f"hist-{name}-{seed}.pt", weights_only=False)
    model, h = build(name, cfg).cuda(), cfg.primary
    model.load_state_dict(run["state"])

    def scores(days):
        data = Samples.from_days(V / "hist", days, cfg, "cuda", run["size_stats"], flow=name == "flow", keep_raw=True)
        idx = data.index()
        p = predict(model, data, idx)
        for k in ("price", "size", "ctx", "flow"):
            setattr(data, k, None)
        torch.cuda.empty_cache()
        return data, idx, p[:, h, 2] - p[:, h, 0]

    threshold = ev.choose_threshold(*scores(cfg.val_days), cfg)
    data, idx, s = scores(cfg.test_days)
    y = data.change[idx[:, 0], idx[:, 1], h]
    w = np.isfinite(y)
    direction = ev.direction_test(idx[w, 0], s[w], y[w], cfg)
    direction.pop("draws")
    out = dict(seed=seed, passes=len(run["history"]), best_val_loss=min(e["val"][h] for e in run["history"]), threshold=threshold,
               traded_days=data.days, markets=len(data.mid), direction=direction,
               swap=ev.swap_test(idx, s, np.nan_to_num(y), len(data.mid), cfg),
               trading=ev.trading_test(data, idx, s, threshold, cfg, keep_draws=True))
    k = ev.pick_trades(idx, s, threshold, cfg)
    if len(k):
        pnl = ev.side_profit(data, idx[k, 0], idx[k, 1], np.sign(s[k]), cfg) / 100
        day = data.day_of_market[idx[k, 0]]
        out["by_day"] = [[d, int((day == i).sum()), round(float(pnl[day == i].sum()), 2)] for i, d in enumerate(data.days)]
    (V / "runs" / f"early-test-{name}-{seed}.json").write_text(json.dumps(out))
    vol.commit()
    return out


@app.function(gpu=["L4", "A10"], cpu=4, memory=49_152, timeout=3 * 3600, volumes={V: vol})
def evaluate_hist(names=("flow", "context")):
    """The only place the new test days are opened. The transformer with all inputs ("flow") is the model being
    judged; the first network ("context") is reported beside it for comparison only."""
    import numpy as np
    import torch

    from pmlob import evaluate as ev
    from pmlob.config import history
    from pmlob.data import Samples
    from pmlob.model import build
    from pmlob.train import log_loss, predict
    cfg, out = history(), {}
    vol.reload()
    for name in names:
        runs = [torch.load(V / "runs" / f"hist-{name}-{s}.pt", weights_only=False) for s in cfg.seeds]
        prob = {}
        for part, days in (("val", cfg.val_days), ("test", cfg.test_days)):
            data = Samples.from_days(V / "hist", days, cfg, "cuda", runs[0]["size_stats"], flow=name == "flow", keep_raw=True)
            idx, ps = data.index(), []
            for r in runs:
                m = build(name, cfg).cuda()
                m.load_state_dict(r["state"])
                ps.append(predict(m, data, idx))
            prob[part] = (data, idx, np.mean(ps, 0))
            for k in ("price", "size", "ctx", "flow"):  # free the GPU for the next part
                setattr(data, k, None)
            torch.cuda.empty_cache()
        h = cfg.primary
        data, idx, p = prob["val"]
        threshold = ev.choose_threshold(data, idx, p[:, h, 2] - p[:, h, 0], cfg)
        data, idx, p = prob["test"]
        label = data.label.cpu().numpy()[idx[:, 0], idx[:, 1]].astype(np.int64)
        res = dict(threshold=threshold, test_days=data.days, log_loss=log_loss(p, label).tolist(), horizons={})
        for j, k in enumerate(cfg.horizons):
            s, y = p[:, j, 2] - p[:, j, 0], data.change[idx[:, 0], idx[:, 1], j]
            w = np.isfinite(y)
            d = ev.direction_test(idx[w, 0], s[w], y[w], cfg)
            d.pop("draws")
            moved = w & (label[:, j] != 1)
            edge, strength = (np.sign(s) * y)[w], np.abs(s)[w]
            res["horizons"][k] = dict(direction=d, right_direction_when_it_moves=float((np.sign(s) == np.sign(y))[moved].mean()),
                                      cents_gained_by_signal_strength={f"top {100 - c}%": round(float(edge[strength >= np.quantile(strength, c / 100)].mean()), 3)
                                                                       for c in (0, 50, 90, 99)})
        s = p[:, h, 2] - p[:, h, 0]
        res["swap"] = ev.swap_test(idx, s, np.nan_to_num(data.change[idx[:, 0], idx[:, 1], h]), len(data.mid), cfg)
        res["trading"] = ev.trading_test(data, idx, s, threshold, cfg)
        k = ev.pick_trades(idx, s, threshold, cfg)
        if len(k):
            pnl = ev.side_profit(data, idx[k, 0], idx[k, 1], np.sign(s[k]), cfg) / 100
            day = data.day_of_market[idx[k, 0]]
            res["by_day"] = [[d, int((day == i).sum()), round(float(pnl[day == i].sum()), 2)] for i, d in enumerate(data.days)]
        np.savez_compressed(V / "runs" / f"hist-{name}-test.npz", idx=idx, prob=p.astype(np.float16), label=label)
        out[name] = res
        del prob
    (V / "runs" / "results-hist.json").write_text(json.dumps(out, indent=1))
    vol.commit()
    return out


@app.function(timeout=20 * 3600, volumes={V: vol})
def run_hist(names: tuple = ("flow",)):
    """``names``: the networks to train and test. Sivesh dropped the comparison network ("context") on 2026-12-25."""
    from pmlob.config import history
    cfg = history()
    vol.reload()
    for f in (V / "runs").glob("hist-*"):  # a fresh study: nothing is carried over from stopped runs
        f.unlink()
    vol.commit()
    board.clear()
    board["_run"] = dict(stage="Checking the downloaded data")
    for r in ingest_one.map(cfg.train_days + cfg.val_days + cfg.test_days, return_exceptions=True):
        print("ingest", r if isinstance(r, dict) else f"FAILED {r!r}"[:300])
    board["_run"] = dict(stage="Training")
    jobs = [(n, s) for n in names for s in cfg.seeds]
    for name, seed, h in train_hist.starmap(jobs):
        print(name, seed, "epochs", len(h), "best val at main horizon", min(e["val"][cfg.primary] for e in h))
    board["_run"] = dict(stage="Training finished. Running the test days")
    result = evaluate_hist.remote(names)
    board["_run"] = dict(stage="Finished")
    print(json.dumps(result, indent=1))


@app.local_entrypoint()
def train_history():
    print("started", run_hist.spawn().object_id)


@app.function(timeout=8 * 3600, volumes={V: vol})
def run_all():
    """Drives everything from Modal, so the run does not depend on the computer that started it."""
    from pmlob.config import Config
    jobs = [(n, s) for n in ("linear", "context", "book") for s in Config().seeds]
    for name, seed, h in train_one.starmap(jobs):
        print(name, seed, "epochs", len(h), "best val at main horizon", min(e["val"][Config().primary] for e in h))
    print(json.dumps(evaluate.remote(), indent=1))


@app.function(timeout=10 * 3600, volumes={V: vol})
def run_transformer():
    """Second attempt on the same test days: judge its p-values against 0.5%, not 1%."""
    from pmlob.config import Config
    for name, seed, h in train_one.starmap([("transformer", s) for s in Config().seeds]):
        print(name, seed, "epochs", len(h), "best val at main horizon", min(e["val"][Config().primary] for e in h))
    print(json.dumps(evaluate.remote(("transformer",), "results-transformer.json"), indent=1))


@app.function(timeout=10 * 3600, volumes={V: vol})
def run_flow():
    """Transformer with the Binance and trade inputs. Validation days only: the test days stay closed."""
    from pmlob.config import Config
    for name, seed, h in train_one.starmap([("flow", s) for s in Config().seeds]):
        print(name, seed, "epochs", len(h), "best val at main horizon", min(e["val"][Config().primary] for e in h))


@app.local_entrypoint()
def train_flow():
    print("started", run_flow.spawn().object_id)


@app.local_entrypoint()
def train_transformer():
    print("started", run_transformer.spawn().object_id)


@app.local_entrypoint()
def train():
    print("started", run_all.spawn().object_id)


@app.local_entrypoint()
def preview(seeds: str = "1,2", out: str = "results/preview-validation.json"):
    import json
    res = preview_hist.remote(tuple(int(s) for s in seeds.split(",")))
    Path(out).write_text(json.dumps(res))
    print({k: {a: b for a, b in v["trading"].items() if "draws" not in a} | dict(threshold=v["threshold"], best_val_loss=v["best_val_loss"]) for k, v in res.items()})


@app.local_entrypoint()
def early_test(seed: int = 2, out: str = "results/early-test.json"):
    res = early_test_hist.remote(seed)
    Path(out).write_text(json.dumps({str(seed): res}))
    print({k: ({a: b for a, b in v.items() if "draws" not in a} if isinstance(v, dict) else v) for k, v in res.items()})


# ---- Diagnostics asked for on 2026-12-25: why the early test made money on 3-13 Dec and lost on 14-23 Dec ----

@app.function(gpu=["L4", "A10"], cpu=4, memory=49_152, timeout=3600, volumes={V: vol})
def diagnose_hist(seed: int, name: str = "flow"):
    """Day-by-day picture of one finished run on the validation and test days (the test days were already opened)."""
    import numpy as np
    import torch

    from pmlob import evaluate as ev
    from pmlob.config import Config, history
    from pmlob.data import Samples, mids
    from pmlob.model import build
    from pmlob.train import predict
    cfg = history()
    free = Config(**{**cfg.dict(), "fee_rate": 0.0})
    vol.reload()
    run = torch.load(V / "runs" / f"hist-{name}-{seed}.pt", weights_only=False)
    model, h, rows, threshold = build(name, cfg).cuda(), cfg.primary, [], None
    model.load_state_dict(run["state"])
    for part, days in (("val", cfg.val_days), ("test", cfg.test_days)):
        data = Samples.from_days(V / "hist", days, cfg, "cuda", run["size_stats"], flow=name == "flow", keep_raw=True)
        idx = data.index()
        p = predict(model, data, idx)
        ctx = data.ctx.float().cpu().numpy()
        for k in ("price", "size", "ctx", "flow"):
            setattr(data, k, None)
        torch.cuda.empty_cache()
        s = p[:, h, 2] - p[:, h, 0]
        if part == "val":
            threshold = ev.choose_threshold(data, idx, s, cfg)
        m, t = idx[:, 0], idx[:, 1]
        y = data.change[m, t, h]
        book = data.raw["book"]
        k = ev.pick_trades(idx, s, threshold, cfg)
        side = np.sign(s[k])
        mine, other = ev.side_profit(data, m[k], t[k], side, cfg), ev.side_profit(data, m[k], t[k], -side, cfg)
        gross = ev.side_profit(data, m[k], t[k], side, free)
        day_s, day_k = data.day_of_market[m], data.day_of_market[m[k]]
        label = data.label.cpu().numpy()[m, t, h]
        for i, d in enumerate(data.days):
            a, b = day_s == i, day_k == i
            w = a & np.isfinite(y)
            strong = w & (np.abs(s) > threshold)
            bk = book[m[a], t[a]].reshape(-1, 10, 4).astype(float)
            two = (bk[:, 0, 0] > 0) & (bk[:, 0, 2] > 0)
            rows.append(dict(
                day=d, part=part, markets=int((data.day_of_market == i).sum()), samples=int(a.sum()),
                trades=int(b.sum()), net=round(float(mine[b].sum() / 100), 2), gross=round(float(gross[b].sum() / 100), 2),
                net_c=round(float(mine[b].mean() / cfg.shares), 3) if b.any() else None,
                gross_c=round(float(gross[b].mean() / cfg.shares), 3) if b.any() else None,
                coin_flip_c=round(float(((mine + other) / 2)[b].mean() / cfg.shares), 3) if b.any() else None,
                skill_c=round(float(((mine - other) / 2)[b].mean() / cfg.shares), 3) if b.any() else None,
                win=round(float((mine[b] > 0).mean()), 3) if b.any() else None,
                entry_mid=round(float(np.nanmean(data.mid[m[k][b], t[k][b]])), 1) if b.any() else None,
                extreme_entry=round(float((np.abs(data.mid[m[k][b], t[k][b]] - 50) > 30).mean()), 3) if b.any() else None,
                time_left=round(float(1 - (t[k][b] / 3000).mean()), 3) if b.any() else None,
                strong_share=round(float(strong.sum() / max(w.sum(), 1)), 4),
                strong_edge_c=round(float((np.sign(s) * y)[strong].mean()), 3) if strong.any() else None,
                strong_right=round(float((np.sign(s) == np.sign(y))[strong].mean()), 3) if strong.any() else None,
                corr=round(float(np.corrcoef(s[w], y[w])[0, 1]), 4),
                log_loss=round(float(-np.log(np.clip(p[a, h][label[a] >= 0, label[a][label[a] >= 0]], 1e-9, 1)).mean()), 4),
                big_move_share=round(float((label[a][label[a] >= 0] != 1).mean()), 4),
                abs_move_c=round(float(np.abs(y[w]).mean()), 3),
                spread_c=round(float(((bk[:, 0, 0] - bk[:, 0, 2]) / 10)[two].mean()), 3), two_sided=round(float(two.mean()), 3),
                top_size=round(float(np.median((bk[:, 0, 1] + bk[:, 0, 3])[two] / 2)), 1),
                depth3=round(float(np.median(np.clip(bk[:, :3, 1], 0, None).sum(1)[two])), 1),
                btc_vol=round(float(ctx[m[a], t[a], 6].mean() * 10), 3), btc=round(float(np.median(data.raw["strike"][data.day_of_market == i])), 0),
                up_won=round(float(np.where(data.raw["won"] >= 0, data.raw["won"], data.raw["final"] >= data.raw["strike"])[data.day_of_market == i].mean()), 3),
                won_known=round(float((data.raw["won"][data.day_of_market == i] >= 0).mean()), 3)))
    return dict(threshold=threshold, rows=rows)


@app.function(cpu=2, memory=12_288, timeout=3600, max_containers=8, secrets=[modal.Secret.from_name("pmdata")])
def timing_one(day: str):
    """How late each feed reached the recorder on one day: a change here would mean the 'what was known when' clock moved."""
    import io
    import os
    import tempfile
    import zipfile

    import numpy as np
    import polars as pl

    from pmlob.pmdata import fetch_day
    q = lambda x: [round(float(v), 4) for v in np.quantile(x, [0.01, 0.25, 0.5, 0.75, 0.99])]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        fetch_day(day, tmp, os.environ["PMDATA_API_KEY"])
        out = dict(day=day)
        with zipfile.ZipFile(tmp / "l2.zip") as z:
            names = sorted(n for n in z.namelist() if n.endswith(".parquet"))
            d = pl.concat([pl.read_parquet(io.BytesIO(z.read(n))) for n in names[100:112]], how="diagonal_relaxed")
        out["l2_schema"] = {c: str(t) for c, t in d.schema.items()}
        out["l2_events"] = dict(d["event_type"].value_counts().iter_rows())
        local = d["local_timestamp"].to_physical().to_numpy().astype(np.float64)
        for c in ("timestamp", "exchange_timestamp", "server_timestamp"):
            if c in d.columns:
                out[f"l2_local_minus_{c}"] = q(local - d[c].to_physical().to_numpy().astype(np.float64))
        out["l2_gap_between_events_s"] = q(np.diff(np.sort(local)) / 1e6)
        c = pl.read_parquet(tmp / "chainlink_streams" / f"date={day}" / "BTCUSD.parquet")
        out["cl_schema"] = {k: str(t) for k, t in c.schema.items()}
        o, r = c["observationsTimestamp"].to_physical().to_numpy().astype(np.float64), c["receiveMicrosecondTimestamp"].to_physical().to_numpy().astype(np.float64)
        out["cl_obs_sample"], out["cl_recv_sample"] = float(o[0]), float(r[0])
        scale = 1e6 if o[0] < 1e11 else 1e3 if o[0] < 1e14 else 1.0
        out["cl_receive_minus_observed_s"] = q((r - o * scale) / 1e6)
        out["cl_rows"] = len(c)
    return out


@app.function(timeout=3600)
def diagnose_all(seed: int, days: list):
    job = diagnose_hist.spawn(seed)
    timing = [t if isinstance(t, dict) else dict(error=repr(t)[:300]) for t in timing_one.map(days, return_exceptions=True)]
    return dict(timing=timing, diagnose=job.get())


@app.local_entrypoint()
def diagnose(seed: int = 2, out: str = "results/diagnose-early-test.json"):
    days = ["2026-11-10", "2026-11-27", "2026-12-05", "2026-12-11", "2026-12-13", "2026-12-15", "2026-12-18", "2026-12-21"]
    Path(out).write_text(json.dumps(diagnose_all.remote(seed, days)))
    print("done")


@app.function(gpu=["L4", "A10"], cpu=4, memory=32_768, timeout=3600, volumes={V: vol})
def proxy_check(day: str, threshold: float, name: str = "flow"):
    """Live trading cannot get the Chainlink price, so it uses a Binance stand-in (pmlob.live.BtcFeed).
    On a recorded day: how different are the model's signals and simulated trades with the stand-in?"""
    import numpy as np
    import torch

    from pmlob import evaluate as ev
    from pmlob.config import history
    from pmlob.data import Samples
    from pmlob.flow import binance_day
    from pmlob.live import BtcFeed
    from pmlob.model import build
    from pmlob.prep import STEP_US, STEPS
    from pmlob.train import predict
    cfg, h = history(), history().primary
    vol.reload()
    runs = [torch.load(V / "runs" / f"hist-{name}-{s}.pt", weights_only=False) for s in cfg.seeds]
    raw = {a: b for a, b in np.load(V / "hist" / f"{day}.npz").items() if a not in ("checks", "files")}
    tr = binance_day(day)
    t, price, qty, bim = (tr[c].to_numpy() for c in ("t", "price", "qty", "buyer_is_maker"))
    feed, k, day0 = BtcFeed(), 0, int(np.datetime64(day, "us").astype(np.int64))
    n_steps = 86_400_000_000 // STEP_US
    spot, twap, sec = np.full(n_steps + 1, np.nan), np.full(n_steps + 1, np.nan), np.full(86_401, np.nan)
    for s in range(1, n_steps + 1):
        g = day0 + s * STEP_US
        while k < len(t) and t[k] <= g:
            feed.on_trade(int(t[k]), float(price[k]), float(qty[k]), bool(bim[k]), int(t[k]))
            k += 1
        _, _, _, spot[s], twap[s] = feed.step(g)
        if s % 10 == 0:  # the strike is the 60 s average describing the opening second
            for q, v in feed.twap_at.items():
                if 0 <= (q - day0) // 1_000_000 <= 86_400:
                    sec[(q - day0) // 1_000_000] = v
            feed.twap_at.clear()
    proxy = {a: b.copy() for a, b in raw.items()}
    for i, t0 in enumerate(raw["start"]):
        first = (int(t0) - day0) // STEP_US + 1
        proxy["spot"][i], proxy["twap"][i] = spot[first:first + STEPS], twap[first:first + STEPS]
    for i, t0 in enumerate(raw["start"]):
        proxy["strike"][i] = sec[(int(t0) - day0) // 1_000_000]
    keep = np.isfinite(proxy["strike"]) & np.isfinite(proxy["spot"]).all(1) & np.isfinite(raw["strike"])
    out = dict(day=day, markets=int(keep.sum()), threshold=threshold)
    bps = lambda a, b: 1e4 * (a / b - 1)
    gap = bps(proxy["spot"][keep], proxy["strike"][keep, None]) - bps(raw["spot"][keep], raw["strike"][keep, None])
    out["spot_vs_strike_error_bp"] = [round(float(v), 3) for v in np.nanquantile(gap, [0.05, 0.25, 0.5, 0.75, 0.95])]
    out["spot_vs_strike_true_bp"] = [round(float(v), 3) for v in np.nanquantile(bps(raw["spot"][keep], raw["strike"][keep, None]), [0.05, 0.25, 0.5, 0.75, 0.95])]
    res = {}
    for key, r in (("true", raw), ("proxy", proxy)):
        r = {a: b[keep] for a, b in r.items()}
        data = Samples(r, cfg, "cuda", runs[0]["size_stats"])
        idx, ps = data.index(), []
        for run in runs:
            m = build(name, cfg).cuda()
            m.load_state_dict(run["state"])
            ps.append(predict(m, data, idx))
        p = np.mean(ps, 0)
        s = p[:, h, 2] - p[:, h, 0]
        kk = ev.pick_trades(idx, s, threshold, cfg)
        pnl = ev.side_profit(data, idx[kk, 0], idx[kk, 1], np.sign(s[kk]), cfg) / 100
        res[key] = (idx, s, kk)
        out[key] = dict(trades=len(kk), net=round(float(pnl.sum()), 2), win=round(float((pnl > 0).mean()), 3) if len(kk) else None)
        del data
        torch.cuda.empty_cache()
    (ia, sa, ka), (ib, sb, kb) = res["true"], res["proxy"]
    assert np.array_equal(ia, ib)
    out["score_corr"] = round(float(np.corrcoef(sa, sb)[0, 1]), 4)
    out["score_abs_diff"] = [round(float(v), 4) for v in np.quantile(np.abs(sa - sb), [0.5, 0.9, 0.99])]
    strong = (np.abs(sa) > threshold) | (np.abs(sb) > threshold)
    out["strong_agree_side"] = round(float((np.sign(sa) == np.sign(sb))[strong].mean()), 4)
    out["strong_both"] = round(float(((np.abs(sa) > threshold) & (np.abs(sb) > threshold))[strong].mean()), 4)
    return out


@app.local_entrypoint()
def proxy(days: str = "2026-12-20,2026-12-10", threshold: float = 0.5):
    for r in proxy_check.starmap([(d, threshold) for d in days.split(",")]):
        print(json.dumps(r))


# ---- One-setting-at-a-time runs, judged on validation loss only (asked for on 2026-12-25) ----

tune_board = modal.Dict.from_name("pmlob-tune", create_if_missing=True)  # read by the dashboard


@app.function(gpu=["L4", "A10"], cpu=2, memory=32_768, timeout=3600, volumes={V: vol}, max_containers=9)
def tune_one(trial):
    import time

    import torch

    from pmlob import tune
    from pmlob.config import history
    from pmlob.data import Samples
    cfg = trial.config(history())
    state = dict(key=trial.key, setting=trial.setting, level=trial.level, seed=trial.seed, status="loading data", started=time.time(),
                 steps=tune.STEPS, train=[], val=[], gpu=torch.cuda.get_device_name(0))

    def report(event=None, **kw):
        if event == "train":
            state["train"].append([kw["step"], round(kw["loss"], 5)])
        elif event == "val":
            state["val"].append([kw["step"]] + [round(v, 5) for v in kw["val"]])
        state["updated"] = time.time()
        try:  # the dashboard must never be able to stop a run
            tune_board[trial.key] = state
        except Exception as e:
            print("dashboard update failed:", repr(e)[:200])

    report()
    vol.reload()
    train = Samples.from_days(V / "hist", cfg.train_days, cfg, "cuda", flow=True)
    val = Samples.from_days(V / "hist", cfg.val_days, cfg, "cuda", train.size_stats, flow=True)
    state.update(status="training", loaded=time.time(), days=len(train.days))
    out, model = tune.run(trial, train, val, cfg, report)
    torch.save(dict(state=model.state_dict(), size_stats=train.size_stats, trial=trial.__dict__, result=out), V / "runs" / f"tune-{trial.key.replace('/', '-')}.pt")
    vol.commit()
    state.update(status="finished", by_day=out["by_day"])
    report()
    print("tune", trial.key, json.dumps(out))
    return trial.key, out


@app.function(timeout=6 * 3600, volumes={V: vol})
def tune_all():
    from pmlob import tune
    tune_board.clear()
    tune_board["_run"] = dict(stage="Running today's settings 3 times and 8 single changes", total=13)
    trials, h = tune.BASE + tune.CHANGES, 1
    done = dict(tune_one.map(trials))
    best = min(tune.CHANGES, key=lambda t: done[t.key]["val"][h])
    tune_board["_run"] = dict(stage=f"Repeating the best change ({best.setting}: {best.level}) with 2 new random starts", total=13, best=best.key.split("/")[0])
    done.update(dict(tune_one.map(tune.repeats(best))))
    tune_board["_run"] = dict(stage="Finished", total=13, best=best.key.split("/")[0])
    (V / "runs" / "results-tune.json").write_text(json.dumps(done))
    vol.commit()
    print("TUNE RESULT", json.dumps(done))


@app.function(cpu=2, memory=8192, timeout=1800, volumes={V: vol}, max_containers=12, retries=1)
def fut_one(day: str):
    """Binance futures trades for one day, lined up with that day's markets (free download)."""
    import numpy as np

    from pmlob.flow import futures_arrays
    out = V / "hist" / f"fut-{day}.npy"
    vol.reload()
    if not out.exists():
        first = int(np.datetime64(day, "s").astype(np.int64))
        n = len(np.load(V / "hist" / f"{day}.npz")["strike"])
        assert n == 288, n
        np.save(out, futures_arrays(day, [(first + 300 * k) * 1_000_000 for k in range(n)]))
        vol.commit()
    f = np.load(out)
    return day, float(np.abs(f[..., 0]).mean()), float(f[..., 2].mean())


@app.function(timeout=6 * 3600, volumes={V: vol})
def tune_inputs():
    """New inputs, each with 3 random starts, added to the settings-test board next to the earlier runs."""
    from pmlob import tune
    from pmlob.config import history
    cfg, run = history(), dict(tune_board["_run"])
    tune_board["_run"] = {**run, "stage": "Testing new inputs: fair price (training) and Binance futures trades (downloading)", "total": 19}
    fair = [tune_one.spawn(t) for t in tune.INPUTS[:3]]
    info = list(fut_one.map(cfg.train_days + cfg.val_days))
    print("FUTURES", json.dumps(info[:3] + info[-3:]))
    tune_board["_run"] = {**run, "stage": "Testing new inputs: fair price and Binance futures trades", "total": 19}
    done = dict(tune_one.map(tune.INPUTS[3:]))
    done.update(dict(h.get() for h in fair))
    tune_board["_run"] = {**run, "stage": "Finished", "total": 19}
    (V / "runs" / "results-tune-inputs.json").write_text(json.dumps(done))
    vol.commit()
    print("TUNE INPUTS RESULT", json.dumps(done))


# ---- More markets: Ethereum 5-minute markets added to the training days (Sivesh's go-ahead 2026-12-25 22:40 UTC) ----

@app.function(cpu=2, memory=12_288, timeout=3600, volumes={V: vol}, max_containers=12, retries=1, secrets=[modal.Secret.from_name("pmdata")])
def ingest_coin(day: str, coin: str = "eth"):
    import os
    import tempfile

    import numpy as np

    from pmlob.pmdata import fetch_day, prepare_bundle
    out = V / f"hist-{coin}" / f"{day}.npz"
    vol.reload()
    if not out.exists():
        with tempfile.TemporaryDirectory() as tmp:
            fetch_day(day, Path(tmp), os.environ["PMDATA_API_KEY"], coin)
            r = prepare_bundle(Path(tmp), day, coin)
        btc = float(np.load(V / "hist" / f"{day}.npz")["strike"].mean())
        r["flow"][..., 1:3] *= float(np.nanmean(r["strike"])) / btc  # Binance volume in Bitcoin-sized units
        out.parent.mkdir(exist_ok=True)
        np.savez(out, **r)
        vol.commit()
    r = np.load(out)
    c, b = r["checks"], r["book"]
    return dict(day=day, files=int(r["files"]), best_price_match=round(float((c[1] + c[2]) / max(2 * c[0], 1)), 4), strike=round(float(np.nanmean(r["strike"])), 1),
                two_sided=round(float(((b[..., 0] > 0) & (b[..., 2] > 0)).mean()), 3), resolved=int((r["won"] >= 0).sum()),
                outcome_match=round(float(((r["final"] >= r["strike"]) == r["won"])[r["won"] >= 0].mean()), 4),
                flow_mean=[round(float(x), 4) for x in np.abs(r["flow"]).mean((0, 1))])


@app.function(gpu=["L40S", "A100-40GB"], cpu=4, memory=98_304, timeout=10 * 3600, volumes={V: vol})
def train_more(seed: int = 0, coin: str = "eth"):
    """The full-length transformer run again, with another coin's markets added to the training days.

    Stopping and scoring use the same Bitcoin validation days as the Bitcoin-only runs, so the two compare directly.
    """
    import time

    import torch

    from pmlob.config import history
    from pmlob.data import Samples
    from pmlob.train import fit
    cfg, name, key = history(), "flow", f"flow_{coin}/{seed}"
    state = dict(model=f"flow_{coin}", seed=seed, started=time.time(), status="loading data", gpu=torch.cuda.get_device_name(0), max_passes=cfg.tf_max_epochs, train=[], val=[])

    def report(event=None, **kw):
        if event == "train":
            state["train"].append([round(kw["passes"], 4), round(kw["loss"], 5)])
            state["lr"] = kw["lr"]
        elif event == "val":
            state["val"].append([kw["passes"]] + [round(v, 5) for v in kw["val"]])
        elif event == "done":
            state.update(status="finished", best_pass=kw["best_pass"])
        state["updated"] = time.time()
        try:
            board[key] = state
        except Exception as e:
            print("dashboard update failed:", repr(e)[:200])

    vol.reload()
    final, ck = V / "runs" / f"more-{coin}-{seed}.pt", V / "runs" / f"more-{coin}-{seed}.ckpt"
    if final.exists():
        return torch.load(final, weights_only=False)["history"]
    if ck.exists():
        try:
            old, n = board[key], len(torch.load(ck, weights_only=False, map_location="cpu")["history"])
            state.update(started=old["started"], train=[p for p in old["train"] if p[0] <= n], val=[p for p in old["val"] if p[0] <= n])
        except Exception as e:
            print("dashboard history not restored:", repr(e)[:200])
    report()
    days = list(cfg.train_days) + [f"../hist-{coin}/{d}" for d in cfg.train_days]
    train = Samples.from_days(V / "hist", days, cfg, "cuda", flow=True)
    val = Samples.from_days(V / "hist", cfg.val_days, cfg, "cuda", train.size_stats, flow=True)
    print("train days", len(train.days), "samples", len(train.index(0, cfg.train_stride)), "val days", len(val.days))
    state.update(status="training", steps_per_pass=len(train.index(0, cfg.train_stride)) // cfg.batch)
    model, history_ = fit(name, seed, train, val, cfg, report=report, checkpoint=ck, saved=vol.commit)
    torch.save(dict(state=model.state_dict(), history=history_, size_stats=train.size_stats, config=cfg.dict()), final)
    ck.unlink()
    vol.commit()
    return history_


@app.function(timeout=12 * 3600, volumes={V: vol})
def run_more(coin: str = "eth"):
    from pmlob.config import history
    cfg = history()
    bad = 0
    for r in ingest_coin.map(cfg.train_days, kwargs=dict(coin=coin), return_exceptions=True):
        bad += not isinstance(r, dict)
        print("ingest", json.dumps(r) if isinstance(r, dict) else f"FAILED {r!r}"[:300])
    assert bad <= 3, f"{bad} days failed"
    h = train_more.remote(0, coin)
    print("MORE RESULT", json.dumps([e["val"] for e in h]))


@app.local_entrypoint()
def coin_day(day: str, coin: str = "eth"):
    print("COIN", json.dumps(ingest_coin.remote(day, coin)))


@app.local_entrypoint()
def more(coin: str = "eth"):
    print("started", run_more.spawn(coin).object_id)


@app.local_entrypoint()
def inputs():
    print("started", tune_inputs.spawn().object_id)


@app.local_entrypoint()
def tune():
    print("started", tune_all.spawn().object_id)


# ---- Would a lower signal threshold earn more? (asked for on 2026-12-25; the live rule is not changed) ----

@app.function(gpu=["L4", "A10"], cpu=2, memory=32_768, timeout=3600, volumes={V: vol})
def threshold_study(fee_rate: float = 0.05, name: str = "flow"):
    """The three-run model on recorded days: what each threshold would have earned, before and after the market changed on
    14 Dec. Also puts the signals and prices of 14 to 23 Dec into the paper trading Dict, in the live log's format."""
    from dataclasses import replace

    import numpy as np
    import torch

    from pmlob import evaluate as ev
    from pmlob.config import history
    from pmlob.data import Samples
    from pmlob.model import build
    from pmlob.train import predict
    cfg = replace(history(), fee_rate=fee_rate)
    days, h = cfg.val_days + cfg.test_days, cfg.primary
    vol.reload()
    models, runs = [], [torch.load(V / "runs" / f"hist-{name}-{s}.pt", weights_only=False) for s in cfg.seeds]
    for r in runs:
        models.append(build(name, cfg).cuda())
        models[-1].load_state_dict(r["state"])
    paper = modal.Dict.from_name("pmlob-paper")
    out = dict(fee_rate=fee_rate, periods={})
    for label, part in (("19 Nov to 13 Dec", [d for d in days if d < "2026-12-14"]), ("14 to 23 Dec", [d for d in days if d >= "2026-12-14"])):
        data = Samples.from_days(V / "hist", part, cfg, "cuda", runs[0]["size_stats"], flow=True, keep_raw=True)
        idx = data.index()
        p = np.mean([predict(m, data, idx) for m in models], 0)
        s, rows = p[:, h, 2] - p[:, h, 0], []
        for th in np.round(np.arange(0.2, 0.91, 0.05), 2):
            t = ev.trading_test(data, idx, s, float(th), cfg)
            if t["trades"]:
                k = ev.pick_trades(idx, s, float(th), cfg)
                day = data.day_of_market[idx[k, 0]]
                pnl = ev.side_profit(data, idx[k, 0], idx[k, 1], np.sign(s[k]), cfg) / 100
                per_day = [float(pnl[day == i].sum()) for i in range(len(data.days))]
                rows.append(dict(threshold=float(th), trades=t["trades"], per_day=t["trades"] / len(data.days), net=t["net_dollars"], before_fees=t["before_fees_cents_per_share"] * t["trades"],
                                 low=t["net_dollars_95"][0], high=t["net_dollars_95"][1], win=t["win_rate"], up_days=sum(v > 0 for v in per_day), days=len(data.days)))
        out["periods"][label] = rows
        if label.startswith("14"):
            start = np.concatenate([np.load(V / "hist" / f"{d}.npz")["start"] for d in data.days])
            at = start[idx[:, 0]] / 1e6 + (idx[:, 1] + 1) / 10
            table = np.stack([np.round(at, 1), np.round(s, 4), np.round(p[:, h, 2], 4), np.round(p[:, h, 0], 4), np.round(data.mid[idx[:, 0], idx[:, 1]], 2)], 1).astype(float)
            hour = (at // 3600).astype(int)
            for q in np.unique(hour):
                paper[f"signals-{q}"] = table[hour == q].tolist()
            out["hours"] = len(np.unique(hour))
        del data
        torch.cuda.empty_cache()
    paper["thresholds"] = out
    return out


# ---- Better ways to trade the signal (asked for on 2026-12-25; findings only, the live rule is not changed) ----

@app.function(gpu=["L4", "A10"], cpu=2, memory=32_768, timeout=3600, volumes={V: vol})
def score_days(name: str = "flow"):
    """The three-run model's 30-second signal on every validation and test day, saved as signals/<day>.npy (markets, 600)."""
    import numpy as np
    import torch

    from pmlob.config import history
    from pmlob.data import Samples
    from pmlob.model import build
    from pmlob.train import predict
    cfg = history()
    vol.reload()
    models, runs = [], [torch.load(V / "runs" / f"hist-{name}-{s}.pt", weights_only=False) for s in cfg.seeds]
    for r in runs:
        models.append(build(name, cfg).cuda())
        models[-1].load_state_dict(r["state"])
    (V / "signals").mkdir(exist_ok=True)
    for d in cfg.val_days + cfg.test_days:
        if (V / "signals" / f"{d}.npy").exists():
            continue
        data = Samples.from_days(V / "hist", [d], cfg, "cuda", runs[0]["size_stats"], flow=True)
        idx = data.index()
        p = np.mean([predict(m, data, idx) for m in models], 0)[:, cfg.primary]
        s = np.full((len(data.mid), 600), np.nan, np.float32)
        s[idx[:, 0], idx[:, 1] // 5] = p[:, 2] - p[:, 0]
        np.save(V / "signals" / f"{d}.npy", s)
        del data
    vol.commit()


@app.function(cpu=2, memory=16_384, timeout=3600, volumes={V: vol}, max_containers=12)
def exits_day(day: str, fee_rate: float = 0.05):
    from dataclasses import replace

    import numpy as np

    from pmlob import exits
    from pmlob.config import history
    cfg = replace(history(), fee_rate=fee_rate)
    vol.reload()
    raw, signal = np.load(V / "hist" / f"{day}.npz"), np.load(V / "signals" / f"{day}.npy").astype(np.float64)
    book, won = raw["book"], raw["won"].astype(float)
    won = np.where(won >= 0, won, raw["final"] >= raw["strike"])
    return day, exits.run_rules(exits.paths(book, won, signal, cfg), cfg).tolist(), exits.profile(book, won, signal, cfg)


@app.function(timeout=2 * 3600, volumes={V: vol})
def exits_all():
    from pmlob.config import history
    cfg = history()
    score_days.remote()
    out = {d: dict(rules=r, profile=p) for d, r, p in exits_day.map(cfg.val_days + cfg.test_days)}
    (V / "runs" / "exit-study.json").write_text(json.dumps(out))
    vol.commit()
    return out


@app.function(cpu=2, memory=16_384, timeout=3600, volumes={V: vol}, max_containers=12)
def entries_day(day: str, fee_rate: float = 0.05):
    from dataclasses import replace

    import numpy as np

    from pmlob import exits
    from pmlob.config import history
    cfg = replace(history(), fee_rate=fee_rate)
    vol.reload()
    raw, signal = np.load(V / "hist" / f"{day}.npz"), np.load(V / "signals" / f"{day}.npy").astype(np.float64)
    won = raw["won"].astype(float)
    won = np.where(won >= 0, won, raw["final"] >= raw["strike"])
    return day, exits.run_entries(exits.paths(raw["book"], won, signal, cfg, floor=0.5), cfg).tolist()


@app.function(timeout=3600)
def entries_all():
    from pmlob import exits
    from pmlob.config import history
    cfg = history()
    return exits.summarise_entries(dict(entries_day.map(cfg.val_days + cfg.test_days)))


@app.local_entrypoint()
def entry_study(out: str = "results/entry-study.json"):
    Path(out).write_text(json.dumps(entries_all.remote()))
    print("saved", out)


@app.function(cpu=2, memory=16_384, timeout=3600, volumes={V: vol}, max_containers=12)
def banded_day(day: str, fee_rate: float = 0.05):
    from dataclasses import replace

    import numpy as np

    from pmlob import exits
    from pmlob.config import history
    cfg = replace(history(), fee_rate=fee_rate)
    vol.reload()
    raw, signal = np.load(V / "hist" / f"{day}.npz"), np.load(V / "signals" / f"{day}.npy").astype(np.float64)
    won = raw["won"].astype(float)
    won = np.where(won >= 0, won, raw["final"] >= raw["strike"])
    return day, exits.run_banded(exits.paths(raw["book"], won, signal, cfg, floor=0.2), cfg).tolist()


@app.function(timeout=3600)
def banded_all():
    from pmlob import exits
    from pmlob.config import history
    cfg = history()
    return exits.summarise_banded(dict(banded_day.map(cfg.val_days + cfg.test_days)))


@app.local_entrypoint()
def banded_study(out: str = "results/banded-study.json"):
    Path(out).write_text(json.dumps(banded_all.remote()))
    print("saved", out)


# ---- Is the edge speed? The test days and their null tests again, with the order arriving later (asked 2026-12-25) ----
DELAYS = (1, 3, 10, 20, 50)  # steps of 100 ms between the signal and the order reaching the book


@app.function(cpu=2, memory=16_384, timeout=3600, volumes={V: vol}, max_containers=12)
def delay_day(day: str, threshold: float = 0.5):
    from dataclasses import replace
    from types import SimpleNamespace

    import numpy as np

    from pmlob import evaluate as ev
    from pmlob.config import history
    from pmlob.data import edge_mids
    vol.reload()
    raw, signal = np.load(V / "hist" / f"{day}.npz"), np.load(V / "signals" / f"{day}.npy").astype(np.float64)
    data = SimpleNamespace(raw={k: raw[k] for k in ("book", "won", "final", "strike")})
    idx = np.argwhere(np.isfinite(signal))
    score, idx = signal[idx[:, 0], idx[:, 1]], idx * np.array([1, 5])
    mid, T, out = edge_mids(data.raw["book"]), data.raw["book"].shape[1], {}
    for d in DELAYS:
        cfg = replace(history(), delay=d)
        k = ev.pick_trades(idx, score, threshold, cfg)
        m, t, side = idx[k, 0], idx[k, 1], np.sign(score[k])
        change = mid[idx[:, 0], np.minimum(idx[:, 1] + d + cfg.hold, T - 1)] - mid[idx[:, 0], np.minimum(idx[:, 1] + d, T - 1)]
        out[d] = dict(market=m.tolist(), mine=ev.side_profit(data, m, t, side, cfg).tolist(), other=ev.side_profit(data, m, t, -side, cfg).tolist(),
                      gross=ev.side_profit(data, m, t, side, replace(cfg, fee_rate=0.0)).tolist(),
                      direction=np.bincount(idx[:, 0], np.nan_to_num(score * change), len(mid)).tolist())
    return day, out


@app.function(cpu=2, memory=8192, timeout=3600)
def delay_all():
    import numpy as np

    from pmlob import evaluate as ev
    from pmlob.config import history
    cfg = history()
    got = dict(delay_day.map(cfg.test_days))
    out = {}
    for name, days in (("3 to 23 Dec", cfg.test_days), ("3 to 13 Dec", [d for d in cfg.test_days if d < "2026-12-14"]), ("14 to 23 Dec", [d for d in cfg.test_days if d >= "2026-12-14"])):
        out[name] = {}
        for d in DELAYS:
            rng = np.random.default_rng(0)
            mine, other, gross = (np.concatenate([got[x][d][k] for x in days]) for k in ("mine", "other", "gross"))
            market = np.concatenate([np.array(got[x][d]["market"]) + 1000 * i for i, x in enumerate(days)])
            draws = ((mine + other) / 2).sum() + ev._signs(len(mine), cfg.draws, rng) @ ((mine - other) / 2)
            per = np.bincount(market, mine)[np.unique(market)]
            boot = np.array([per[rng.integers(0, len(per), len(per))].sum() for _ in range(cfg.draws)])
            direction = np.concatenate([got[x][d]["direction"] for x in days])
            flips = ev._signs(len(direction), cfg.draws, rng) @ direction
            out[name][d / 10] = dict(trades=len(mine), net_dollars=round(float(mine.sum() / 100), 2), per_day=round(float(mine.sum() / 100 / len(days)), 1), win_rate=round(float((mine > 0).mean()), 3),
                                     cents_per_share=round(float(mine.mean() / 100), 3), before_fees_cents_per_share=round(float(gross.mean() / 100), 3),
                                     random_trader_dollars=round(float(draws.mean() / 100), 2), p_vs_random_trader=ev._p(mine.sum(), draws),
                                     p_profit_above_zero=float((1 + (boot <= 0).sum()) / (1 + cfg.draws)), net_95=[round(float(v) / 100) for v in np.quantile(boot, [0.025, 0.975])],
                                     p_direction=ev._p(direction.sum(), flips))
    return out


@app.function(cpu=2, memory=16_384, timeout=3600, volumes={V: vol}, max_containers=12)
def favourite_day(day: str, threshold: float = 0.5):
    """At the moments the model trades: the model's side against simply buying whichever side the market favours."""
    from dataclasses import replace
    from types import SimpleNamespace

    import numpy as np

    from pmlob import evaluate as ev
    from pmlob.config import history
    from pmlob.data import mids
    vol.reload()
    raw, signal = np.load(V / "hist" / f"{day}.npz"), np.load(V / "signals" / f"{day}.npy").astype(np.float64)
    data = SimpleNamespace(raw={k: raw[k] for k in ("book", "won", "final", "strike")})
    idx = np.argwhere(np.isfinite(signal))
    score, idx = signal[idx[:, 0], idx[:, 1]], idx * np.array([1, 5])
    mid, out = mids(data.raw["book"]), {}
    for name, cfg in (("sell after 30 s", history()), ("hold to settle", replace(history(), hold=100_000, fee_rate=0.05))):
        k = ev.pick_trades(idx, score, threshold, cfg)
        m, t, side = idx[k, 0], idx[k, 1], np.sign(score[k])
        fav = np.where(mid[m, t] >= 50, 1.0, -1.0)
        up, down = ev.side_profit(data, m, t, np.ones(len(k)), cfg), ev.side_profit(data, m, t, -np.ones(len(k)), cfg)
        out[name] = dict(market=m.tolist(), side=side.tolist(), fav=fav.tolist(), up=up.tolist(), down=down.tolist())
    return day, out


@app.function(cpu=2, memory=8192, timeout=3600)
def favourite_all():
    import numpy as np

    from pmlob.config import history
    cfg = history()
    got = dict(favourite_day.map(cfg.test_days))
    out = {}
    for name, days in (("3 to 23 Dec", cfg.test_days), ("3 to 13 Dec", [d for d in cfg.test_days if d < "2026-12-14"]), ("14 to 23 Dec", [d for d in cfg.test_days if d >= "2026-12-14"])):
        out[name] = {}
        for rule in ("sell after 30 s", "hold to settle"):
            rng = np.random.default_rng(0)
            side, fav, up, down = (np.concatenate([got[x][rule][k] for x in days]) for k in ("side", "fav", "up", "down"))
            market = np.concatenate([np.array(got[x][rule]["market"]) + 1000 * i for i, x in enumerate(days)])
            pnl = lambda s: np.where(s > 0, up, down) / 100
            mine, other, coin = pnl(side), pnl(fav), (up + down) / 200
            same = side == fav
            diff = np.bincount(market, mine - other)[np.unique(market)]
            boot = np.array([diff[rng.integers(0, len(diff), len(diff))].sum() for _ in range(cfg.draws)])
            n = len(days)
            out[name][rule] = dict(trades=len(side), agree=round(float(same.mean()), 3), model_per_day=round(float(mine.sum() / n), 1), favourite_per_day=round(float(other.sum() / n), 1),
                                   coin_flip_per_day=round(float(coin.sum() / n), 1), underdog_per_day=round(float(pnl(-fav).sum() / n), 1),
                                   p_model_beats_favourite=float((1 + (boot <= 0).sum()) / (1 + cfg.draws)), diff_95_per_day=[round(float(v) / n, 1) for v in np.quantile(boot, [0.025, 0.975])],
                                   disagree_trades=int((~same).sum()), model_when_disagree=round(float(mine[~same].sum() / n), 1), favourite_when_disagree=round(float(other[~same].sum() / n), 1),
                                   model_win_when_disagree=round(float((mine[~same] > 0).mean()), 3) if (~same).any() else None)
    return out


@app.local_entrypoint()
def favourite(out: str = "results/favourite-benchmark.json"):
    Path(out).write_text(json.dumps(favourite_all.remote()))
    print("saved", out)


@app.function(cpu=2, memory=16_384, timeout=3600, volumes={V: vol}, max_containers=12)
def disagree_day(day: str, fee_rate: float = 0.05):
    """Trades split by whether the signal points at the side the market favours (price paid 50c or more) or against it."""
    from dataclasses import replace

    import numpy as np

    from pmlob import exits
    from pmlob.config import history
    cfg = replace(history(), fee_rate=fee_rate)
    vol.reload()
    raw, signal = np.load(V / "hist" / f"{day}.npz"), np.load(V / "signals" / f"{day}.npy").astype(np.float64)
    won = raw["won"].astype(float)
    won = np.where(won >= 0, won, raw["final"] >= raw["strike"])
    p = exits.paths(raw["book"], won, signal, cfg, floor=0.2)
    K, rows, out = p["value"].shape[1], np.arange(len(p["m"])), {}
    last, key = p["alive"].sum(1), p["m"] * 100_000 + p["t"]
    for hold in (30, None):
        k = np.full(len(rows), K if hold is None else hold * 10 // exits.CHECK - 1)
        settled = k >= last
        pnl = (np.where(settled, p["settle"], p["value"][rows, np.minimum(k, K - 1)]) - p["paid"]) / 100
        end = np.where(settled, p["steps"], p["t"] + exits.CHECK * (k + 1) + cfg.delay)
        for th in (0.2, 0.3, 0.4, 0.5, 0.6):
            for name, mask in (("against", p["price"] < 50), ("with", p["price"] >= 50)):
                sel = np.flatnonzero((np.abs(p["s"]) > th) & mask)
                keys, free, i, took = key[sel], p["m"][sel] * 100_000 + end[sel], 0, []
                while i < len(sel):
                    took.append(sel[i])
                    i = max(i + 1, int(np.searchsorted(keys, free[i], "left")))
                took = np.array(took, int)
                out[f"{name}|{th}|{hold}"] = dict(market=p["m"][took].tolist(), pnl=np.round(pnl[took], 3).tolist(), price=np.round(p["price"][took], 1).tolist(),
                                                 left=((p["steps"] - p["t"][took]) / 10).tolist(), signal=np.round(np.abs(p["s"][took]), 3).tolist())
    return day, out


@app.function(cpu=2, memory=8192, timeout=3600)
def disagree_all():
    import numpy as np

    from pmlob.config import history
    cfg = history()
    got = dict(disagree_day.map(cfg.val_days + cfg.test_days))
    days_all, out = sorted(got), {}
    for name, days in (("19 Nov to 13 Dec", [d for d in days_all if d < "2026-12-14"]), ("14 to 23 Dec", [d for d in days_all if d >= "2026-12-14"]), ("14 to 18 Dec", [d for d in days_all if "2026-12-14" <= d < "2026-12-19"]), ("19 to 23 Dec", [d for d in days_all if d >= "2026-12-19"])):
        out[name] = {}
        for rule in got[days_all[0]]:
            rng = np.random.default_rng(0)
            cat = lambda k: np.concatenate([np.array(got[x][rule][k], float) for x in days])
            pnl, price, left = cat("pnl"), cat("price"), cat("left")
            if not len(pnl):
                out[name][rule] = dict(trades=0)
                continue
            market = np.concatenate([np.array(got[x][rule]["market"], int) + 1000 * i for i, x in enumerate(days)])
            per = np.bincount(market, pnl)[np.unique(market)]
            boot = np.array([per[rng.integers(0, len(per), len(per))].sum() for _ in range(cfg.draws)])
            daily = np.array([np.sum(got[x][rule]["pnl"]) for x in days])
            w = pnl > 0
            out[name][rule] = dict(trades=len(pnl), per_day=round(len(pnl) / len(days), 1), net_per_day=round(float(pnl.sum() / len(days)), 1), per_trade=round(float(pnl.mean()), 2), win=round(float(w.mean()), 3),
                                   avg_win=round(float(pnl[w].mean()), 2) if w.any() else 0, avg_loss=round(float(pnl[~w].mean()), 2) if (~w).any() else 0, avg_price=round(float(price.mean()), 1),
                                   p_profit_above_zero=float((1 + (boot <= 0).sum()) / (1 + cfg.draws)), low_high_per_day=[round(float(v) / len(days), 1) for v in np.quantile(boot, [0.025, 0.975])],
                                   up_days=int((daily > 0).sum()), days=len(days), by_time_left=[[int(((left >= a) & (left < b)).sum()), round(float(pnl[(left >= a) & (left < b)].sum() / len(days)), 1)] for a, b in ((0, 60), (60, 120), (120, 180), (180, 301))],
                                   by_price=[[int(((price >= a) & (price < b)).sum()), round(float(pnl[(price >= a) & (price < b)].sum() / len(days)), 1)] for a, b in ((0, 20), (20, 35), (35, 50), (50, 70), (70, 85), (85, 101))])
    return out


@app.local_entrypoint()
def disagree(out: str = "results/disagree-study.json"):
    Path(out).write_text(json.dumps(disagree_all.remote()))
    print("saved", out)


@app.function(gpu=["L4", "A10"], cpu=2, memory=32_768, timeout=3600, volumes={V: vol})
def ablate(days: tuple, name: str = "flow"):
    """Which input drives the signals that go against the market? Each input is hidden in turn and the signal recomputed."""
    import numpy as np
    import torch

    from pmlob.config import history
    from pmlob.data import Samples
    from pmlob.model import build
    cfg = history()
    vol.reload()
    models, runs = [], [torch.load(V / "runs" / f"hist-{name}-{s}.pt", weights_only=False) for s in cfg.seeds]
    for r in runs:
        models.append(build(name, cfg).cuda().eval())
        models[-1].load_state_dict(r["state"])

    def hide(what, x, c):
        x, c = x.clone(), c.clone()
        if what == "resting order sizes":
            x[..., 1:40:2] = 0  # sizes are standardised, so zero is the average size at every level
        elif what == "book beyond the best prices":
            x[..., 4:40] = x[..., 4:40].mean((0, 1), keepdim=True)
        elif what == "history of the book":
            x[..., :40] = x[:, -1:, :40]  # the latest snapshot repeated: no sight of orders arriving or leaving
        elif what == "Polymarket trades":
            x[..., 43:45] = 0
        elif what == "Binance trades":
            x[..., 40:43] = 0
        elif what == "Bitcoin against the price to beat":
            c[:, 2:] = 0
        return x, c

    kinds = ["nothing", "resting order sizes", "book beyond the best prices", "history of the book", "Polymarket trades", "Binance trades", "Bitcoin against the price to beat"]
    out = {}
    for d in days:
        data = Samples.from_days(V / "hist", [d], cfg, "cuda", runs[0]["size_stats"], flow=True)
        idx = torch.as_tensor(data.index(), device="cuda")
        sig = {k: [] for k in kinds}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for b in idx.split(8192):
                x, c, _ = data.batch(b)
                for k in kinds:
                    xx, cc = hide(k, x, c)
                    p = torch.stack([m(xx, cc).float().softmax(-1) for m in models]).mean(0)[:, cfg.primary]
                    sig[k].append((p[:, 2] - p[:, 0]).cpu().numpy())
        sig = {k: np.concatenate(v) for k, v in sig.items()}
        i = idx.cpu().numpy()
        mid = data.mid[i[:, 0], i[:, 1]]
        s0 = sig["nothing"]
        own = np.where(s0 > 0, mid, 100 - mid)
        res = {}
        for group, mask in (("against", (np.abs(s0) > 0.3) & (own < 50)), ("with", (np.abs(s0) > 0.5) & (own >= 50))):
            res[group] = dict(n=int(mask.sum()), **{k: [float((np.sign(s0[mask]) * sig[k][mask]).sum()), int((np.sign(s0[mask]) * sig[k][mask] > (0.3 if group == "against" else 0.5)).sum())] for k in kinds})
        out[d] = res
        del data
        torch.cuda.empty_cache()
    return out


@app.local_entrypoint()
def ablation(out: str = "results/ablation.json"):
    days = ("2026-11-24", "2026-12-05", "2026-12-11", "2026-12-15", "2026-12-18", "2026-12-21")
    Path(out).write_text(json.dumps(ablate.remote(days)))
    print("saved", out)


# ---- Third study: where is the market price wrong? (Sivesh, 2026-12-26: one run first) ----

@app.function(gpu=["L40S", "A100-40GB"], cpu=4, memory=98_304, timeout=10 * 3600, volumes={V: vol})
def train_lean(seed: int = 0):
    import time

    import torch

    from pmlob import lean
    from pmlob.data import Samples
    cfg, key = lean.config(), f"lean/{seed}"
    import faulthandler
    import sys
    faulthandler.dump_traceback_later(150, repeat=True, file=sys.stderr)  # shows where a stalled run is stuck
    state = dict(model="lean", seed=seed, started=time.time(), status="loading data", gpu=torch.cuda.get_device_name(0), max_passes=cfg.tf_max_epochs, train=[], val=[])

    def report(event=None, **kw):
        if event == "train":
            state["train"].append([round(kw["passes"], 4), round(kw["loss"], 5)])
        elif event == "val":
            state["val"].append([round(kw["passes"], 3)] + [round(v, 5) for v in kw["val"]])
        elif event == "done":
            state.update(status="finished", best_pass=kw["best_pass"])
        state["updated"] = time.time()
        try:
            board[key] = state
        except Exception as e:
            print("dashboard update failed:", repr(e)[:200])

    vol.reload()
    final, ck = V / "runs" / f"lean-{seed}.pt", V / "runs" / f"lean-{seed}.ckpt"
    if final.exists():
        return torch.load(final, weights_only=False)["checks"]
    if ck.exists():
        try:
            old, n = board[key], torch.load(ck, weights_only=False, map_location="cpu")["checks"][-1]["passes"] + 0.005
            state.update(started=old["started"], train=[p for p in old["train"] if p[0] <= n], val=[p for p in old["val"] if p[0] <= n])
        except Exception as e:
            print("dashboard history not restored:", repr(e)[:200])
    report()
    train = Samples.from_days(V / "hist", cfg.train_days, cfg, "cuda", flow=True)
    val = Samples.from_days(V / "hist", cfg.val_days, cfg, "cuda", train.size_stats, flow=True)
    print("train days", len(train.days), "samples", len(train.index(0, cfg.train_stride)), "val days", len(val.days))
    state.update(status="training", steps_per_pass=len(train.index(0, cfg.train_stride)) // cfg.batch)
    model, checks = lean.fit(seed, train, val, cfg, report=report, checkpoint=ck, saved=vol.commit)
    torch.save(dict(state=model.state_dict(), checks=checks, size_stats=train.size_stats, config=cfg.dict()), final)
    ck.unlink()
    vol.commit()
    return checks


@app.function(timeout=12 * 3600, volumes={V: vol})
def run_lean(seeds: tuple = (0,)):
    from pmlob import lean
    for r in ingest_one.map(lean.config().test_days, return_exceptions=True):  # fresh days, for the test only
        print("ingest", r if isinstance(r, dict) else f"FAILED {r!r}"[:300])
    for checks in train_lean.map(seeds):
        print("LEAN RESULT", json.dumps(checks))


@app.local_entrypoint()
def lean_run():
    print("started", run_lean.spawn().object_id)


@app.local_entrypoint()
def delays(out: str = "results/delay-test.json"):
    Path(out).write_text(json.dumps(delay_all.remote()))
    print("saved", out)


@app.function(cpu=2, memory=8192, timeout=1800, volumes={V: vol})
def exits_report():
    from pmlob import exits
    vol.reload()
    return exits.summarise(json.loads((V / "runs" / "exit-study.json").read_text()))


@app.local_entrypoint()
def exit_report(out: str = "results/exit-study.json"):
    Path(out).write_text(json.dumps(exits_report.remote()))
    print("saved", out)


@app.local_entrypoint()
def exit_study(out: str = "results/exit-study-raw.json"):
    Path(out).write_text(json.dumps(exits_all.remote()))
    print("saved", out)


@app.local_entrypoint()
def thresholds(out: str = "results/threshold-study.json"):
    r = threshold_study.remote()
    Path(out).write_text(json.dumps(r))
    for label, rows in r["periods"].items():
        print("T", label)
        for x in rows:
            print("T", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in x.items()})


# ---- Lean model traded with resting orders (asked for on 2026-12-26) ----

@app.function(gpu=["L4", "A10"], cpu=2, memory=32_768, timeout=3600, volumes={V: vol})
def lean_trade(days: list, margins: list, seed: int = 0):
    """The lean model's chance on each day, traded with resting orders at each margin and fill rule."""
    import numpy as np
    import torch

    from pmlob import lean, resting
    from pmlob.data import Samples
    cfg = lean.config()
    vol.reload()
    final, ck = V / "runs" / f"lean-{seed}.pt", V / "runs" / f"lean-{seed}.ckpt"
    if final.exists():
        run = torch.load(final, weights_only=False)
        state, stats, checks = run["state"], run["size_stats"], run["checks"]
    else:  # still training: the best check so far
        c = torch.load(ck, weights_only=False, map_location="cpu")
        state, checks = c["best_state"], c["checks"]
        stats = torch.load(V / "runs" / "hist-flow-0.pt", weights_only=False)["size_stats"]
    model = lean.Lean(cfg).cuda()
    model.load_state_dict(state)
    sims, takers, loss = {}, {}, {}
    for d in days:
        data = Samples.from_days(V / "hist", [d], cfg, "cuda", stats, flow=True)
        idx = data.index()
        p = lean.chance_up(model, data, idx)
        raw = np.load(V / "hist" / f"{d}.npz")
        book, won = raw["book"], data.won.cpu().numpy().astype(float)
        loss[d] = [float(v) for v in lean.losses(p, won[idx[:, 0]])] + [float(np.abs(p[:, 0] - p[:, 1]).mean()), float((np.abs(p[:, 0] - p[:, 1]) > 0.05).mean())]
        chance = np.full((len(book), book.shape[1] // resting.CHECK), np.nan)
        chance[idx[:, 0], idx[:, 1] // resting.CHECK] = p[:, 0]
        for m in margins:
            for rule in resting.RULES:
                sims.setdefault((m, rule), []).append(resting.simulate(book, won, chance, cfg, m, rule))
            takers.setdefault(m, []).append(resting.taker(book, won, chance, cfg, m))
        del data
    out = dict(days=days, checks=checks, loss=loss, finished=final.exists(), rules={}, taker={})
    for (m, rule), parts in sims.items():
        s = resting.summarise(parts, len(days))
        s["by_day"] = [round(float(np.where(p["side"] > 0, p["up"], p["down"]).sum()), 1) for p in parts]
        out["rules"][f"{m}/{rule}"] = s
    for m, parts in takers.items():
        pnl = np.concatenate([p["pnl"] for p in parts])
        out["taker"][str(m)] = dict(trades_per_day=round(len(pnl) / len(days), 1), net_per_day=round(float(pnl.sum()) / len(days), 1), win=round(float((pnl > 0).mean()), 3) if len(pnl) else 0.0)
    return out


@app.local_entrypoint()
def lean_test(days: str, margins: str, out: str):
    r = lean_trade.remote(days.split(","), [float(m) for m in margins.split(",")])
    Path(out).write_text(json.dumps(r, indent=1))
    print("saved", out)


@app.function(cpu=2, memory=16_384, timeout=3600, volumes={V: vol}, max_containers=12)
def rest_day(day: str):
    """Resting orders on the old 30-second model's signals, against and with the market, one recorded day."""
    import numpy as np

    from pmlob import lean, resting
    cfg = lean.config()
    vol.reload()
    raw, signal = np.load(V / "hist" / f"{day}.npz"), np.load(V / "signals" / f"{day}.npy").astype(np.float64)
    book, won, out = raw["book"], raw["won"].astype(float), {}
    for bar in (0.3, 0.4, 0.5):
        for name, wm in (("against", False), ("with", True)):
            want = resting.against(book, signal, bar, wm)
            out[f"{name}/{bar}"] = dict(rest=resting.place(book, won, want, cfg, "harsh"), take=resting.take(book, won, want, cfg))
    return day, out


@app.function(cpu=2, memory=8192, timeout=3600)
def rest_all():
    import numpy as np

    from pmlob import resting
    from pmlob.config import history
    cfg = history()
    days = cfg.val_days + cfg.test_days
    got = dict(rest_day.map(days))
    blocks, out = {"19 Nov-13 Dec": [d for d in days if d < "2026-12-14"], "14-23 Dec": [d for d in days if d >= "2026-12-14"]}, {}
    for block, ds in blocks.items():
        for key in got[ds[0]]:
            parts = [got[d][key]["rest"] for d in ds]
            s = resting.summarise(parts, len(ds))
            by = [float(np.where(p["side"] > 0, p["up"], p["down"]).sum()) for p in parts]
            s.update(days_up=int(sum(v > 0 for v in by)), days=len(ds), worst_day=round(min(by), 1))
            pnl = np.concatenate([got[d][key]["take"]["pnl"] for d in ds])
            s["taker"] = dict(trades_per_day=round(len(pnl) / len(ds), 1), net_per_day=round(float(pnl.sum()) / len(ds), 1), per_trade=round(float(pnl.mean()), 2) if len(pnl) else 0.0,
                              win=round(float((pnl > 0).mean()), 3) if len(pnl) else 0.0)
            out[f"{block}|{key}"] = s
    return out


@app.local_entrypoint()
def rest_study(out: str = "/tmp/work/rest-study.json"):
    Path(out).write_text(json.dumps(rest_all.remote(), indent=1))
    print("saved", out)
