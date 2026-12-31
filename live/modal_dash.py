"""Live training dashboard: a small web page on Modal that charts what the training runs report.

Training runs (modal_app.py::train_hist) write their numbers to the Modal Dict "pmlob-metrics";
this app only reads it.  Deploy with:  modal deploy modal_dash.py
"""
from pathlib import Path

import modal

app = modal.App("polymarket-lob-dashboard")
image = (modal.Image.debian_slim().pip_install("fastapi[standard]")
         .add_local_file(Path(__file__).parent / "dashboard.html", "/root/dashboard.html")
         .add_local_file(Path(__file__).parent / "paper.html", "/root/paper.html")
         .add_local_file(Path(__file__).parent / "making.html", "/root/making.html")
         .add_local_file(Path(__file__).parent / "tuning.html", "/root/tuning.html"))
tuning = modal.Dict.from_name("pmlob-tune", create_if_missing=True)  # written by modal_app.py::tune_one
paper = modal.Dict.from_name("pmlob-paper", create_if_missing=True)  # written by the paper trader (modal_paper.py)
making = modal.Dict.from_name("pmlob-making", create_if_missing=True)  # written by the paper market maker (modal_making.py)
board = modal.Dict.from_name("pmlob-metrics", create_if_missing=True)


@app.function(image=image, scaledown_window=300, max_containers=1)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def web():
    import time

    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, JSONResponse

    api, cache = FastAPI(), {"at": 0.0, "body": None}

    @api.get("/")
    def tuning_page():
        return HTMLResponse(Path("/root/tuning.html").read_text(), headers={"Cache-Control": "no-store"})

    tuned = {"at": 0.0, "body": None}

    @api.get("/tune-data")
    def tune_data():
        if time.time() - tuned["at"] > 5:
            items = dict(tuning.items())
            curves = items.pop("_curves", {})  # some finished runs keep only their final loss, so their curve is stored apart
            for k, v in items.items():
                if v.get("val") and not isinstance(v["val"][0], list):
                    v["val"] = curves.get(k) or [[v["steps"]] + v["val"]]
            full = dict(btc=[board.get(f"flow/{s}", {}).get("val", []) for s in (0, 1, 2)], eth=board.get("flow_eth/0"))
            tuned.update(at=time.time(), body={"stage": "", **items.pop("_run", {}), "runs": items, "full": full, "lean": board.get("lean/0")})
        return JSONResponse(tuned["body"], headers={"Cache-Control": "no-store"})

    @api.get("/history")
    def page():
        return HTMLResponse(Path("/root/dashboard.html").read_text(), headers={"Cache-Control": "no-store"})

    @api.get("/data")
    def data():
        if time.time() - cache["at"] > 5:  # at most one read of the Dict every 5 seconds, however many viewers
            items = dict(board.items())
            run = items.pop("_run", {})
            cache.update(at=time.time(), body=dict(runs=items, stage=run.get("stage", ""), now=time.time()))
        return JSONResponse(cache["body"], headers={"Cache-Control": "no-store"})

    live = {"at": 0.0, "body": None}

    @api.get("/paper")
    def paper_page():
        return HTMLResponse(Path("/root/paper.html").read_text(), headers={"Cache-Control": "no-store"})

    @api.get("/paper-data")
    def paper_data():
        if time.time() - live["at"] > 2:
            live.update(at=time.time(), body={**paper.get("state", {}), "signals_from": paper.get("signals_from")})
        return JSONResponse({**(live["body"] or {}), "now": time.time()}, headers={"Cache-Control": "no-store"})

    made = {"at": 0.0, "body": None}

    @api.get("/making")
    def making_page():
        return HTMLResponse(Path("/root/making.html").read_text(), headers={"Cache-Control": "no-store"})

    @api.get("/making-data")
    def making_data():
        if time.time() - made["at"] > 2:
            made.update(at=time.time(), body={**making.get("state", {}), "pre_nex": making.get("pre_nex")})
        return JSONResponse({**made["body"], "now": time.time()}, headers={"Cache-Control": "no-store"})

    hours = {}  # hour -> (read at, rows)

    @api.get("/signals")
    def signals(minutes: float = 60, bar: float = 0.5, end: float = 0):
        """The signal over the last ``minutes``, squeezed into at most 400 slices: [time, lowest, highest, last Up price]."""
        clock = time.time()
        now = min(end, clock) if end else clock
        first = now - 60 * min(max(minutes, 1), 2880)
        rows = []
        for h in range(int(first // 3600), int(now // 3600) + 1):
            at, kept = hours.get(h, (0, None))
            if kept is None or (clock - at > 8 and h >= int(at // 3600)):  # an hour is final once read after it ended
                kept = paper.get(f"signals-{h}", [])
                hours[h] = (clock, kept)
            rows += [r for r in kept if r[0] >= first]
        width, bins = max((now - first) / 400, 0.5), {}
        for r in rows:
            b = bins.setdefault(int((r[0] - first) / width), [r[0], r[1], r[1], r[4]])
            b[1], b[2], b[3] = min(b[1], r[1]), max(b[2], r[1]), r[4]
        s = [r[1] for r in rows]
        return JSONResponse(dict(first=first, now=now, width=width, bins=[bins[k] for k in sorted(bins)], count=len(s),
                                 over=sum(abs(v) > bar for v in s)), headers={"Cache-Control": "no-store"})

    @api.get("/thresholds")
    def thresholds():
        return JSONResponse(paper.get("thresholds", {}), headers={"Cache-Control": "no-store"})

    return api


@app.function(image=image)
def check(url: str):
    """Fetch the deployed page from inside Modal (the dashboard host is not reachable from every network)."""
    import json
    import urllib.request

    page = urllib.request.urlopen(url, timeout=60).read().decode()
    tune = json.loads(urllib.request.urlopen(url.rstrip("/") + "/tune-data", timeout=60).read())
    sig = json.loads(urllib.request.urlopen(url.rstrip("/") + "/signals?minutes=30", timeout=60).read())
    old = urllib.request.urlopen(url.rstrip("/") + "/history", timeout=60).read().decode()
    data = json.loads(urllib.request.urlopen(url.rstrip("/") + "/data", timeout=60).read())
    paper_page = urllib.request.urlopen(url.rstrip("/") + "/paper", timeout=60).read().decode()
    live = json.loads(urllib.request.urlopen(url.rstrip("/") + "/paper-data", timeout=60).read())
    return dict(paper_bytes=len(paper_page), paper_has_log="Trade log" in paper_page, paper_keys=sorted(live), paper_age=round(live["now"] - live.get("heartbeat", 0), 1),
                signals=dict(count=sig["count"], bins=len(sig["bins"]), last=sig["bins"][-1:]), tuning_page="Which settings" in page, tune_stage=tune["stage"], tune={k: (v["status"], len(v["train"]), v["val"][-1:]) for k, v in tune["runs"].items()},
                history_page="val30" in old, stage=data["stage"],
                runs={k: dict(status=v["status"], train_points=len(v["train"]), val_points=len(v["val"])) for k, v in data["runs"].items()})


@app.local_entrypoint()
def main(url: str):
    print(check.remote(url))
