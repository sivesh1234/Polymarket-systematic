"""Paper market making: quote both sides of Polymarket's live Bitcoin 5-minute markets with the LOBformer signal.

No orders are ever sent. The quoting and the pretend fills are ``pmlob.making``, the same compiled code as the backtest.
A twin with the same settings but no signal runs on the same live prices, so the signal's effect can be read off directly.

    modal deploy modal_making.py

The watchdog starts one 24-hour run the first time Modal lets it run, and restarts the trader if it dies. It never starts
a second run by itself: delete "control" from the Modal Dict "pmlob-making" for another. State for the web page
(/making on the dashboard) is in the same Dict.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "research")]

import modal

image = (modal.Image.debian_slim(python_version="3.12")  # the same packages as modal_paper.py, so nothing new has to be built
         .pip_install("torch==2.16.0", "numpy==2.5.3", "polars==2.2.0", "numba==0.68.1", "requests", "websockets", "orjson")
         .add_local_python_source("pmlob", "mm_data", "making"))
app = modal.App("polymarket-lob-making", image=image)
vol = modal.Volume.from_name("polymarket-lob", create_if_missing=True)
store = modal.Dict.from_name("pmlob-making", create_if_missing=True)
V = Path("/data")
CLOB_WS = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
BINANCE_WS = "wss://data-stream.binance.vision/ws/btcusdt@aggTrade"
GAMMA = "https://gamma-api.polymarket.com/markets"
NAME, HOURS, MONEY = "flow", 24, 1000.0
SETTINGS = dict(pull=0.5, balance=0.8, last=270_000.0, lean=10.0, edge=1.5)  # best of 336 with the signal on 14-18 Dec; lost money on 19-23 Dec
PLAIN = {**SETTINGS, "pull": 9.0, "lean": 0.0}                                # the twin: never pulls or leans on the signal
PRE_NEX = ("2026-12-10", "2026-12-11", "2026-12-12", "2026-12-13")


@app.function(cpu=4, memory=4096, timeout=24 * 3600, volumes={V: vol}, max_containers=1)
def trader():
    import asyncio
    import datetime as dt
    import math
    import time
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import orjson
    import requests
    import torch
    import websockets

    from pmlob import making as mk
    from pmlob.config import history
    from pmlob.data import mids
    from pmlob.live import BtcFeed, Market, score
    from pmlob.model import build
    from pmlob.prep import STEP_US, STEPS

    torch.set_num_threads(2)
    cfg, h = history(), history().primary
    vol.reload()
    runs = [torch.load(V / "runs" / f"hist-{NAME}-{s}.pt", weights_only=False, map_location="cpu") for s in cfg.seeds]
    models = []
    for r in runs:
        m = build(NAME, cfg)
        m.load_state_dict(r["state"])
        models.append(m.eval())
    size_stats = runs[0]["size_stats"]
    warm_up = mk.Maker(mk.params())  # compile before the first market
    warm_up.on_book(0, [("0.51", "10")], [("0.49", "10")])
    warm_up.step(100, 0.0, 0.0)

    now_us = lambda: time.time_ns() // 1000
    clock = lambda us: dt.datetime.fromtimestamp(us / 1e6, dt.timezone.utc).strftime("%H:%M")
    btc, markets, pool = BtcFeed(), {}, ThreadPoolExecutor(1)
    log = list(store.get("log", []))
    stats = dict(started=time.time(), signals=0, skipped=0, reconnects=0, infer_ms=0.0, clob_lag_ms=None, note="Warming up: collecting 60 seconds of Bitcoin prices")
    made = lambda key: sum(m[key] for m in log)

    def params(settings, key):
        """At most half the money goes into one market, because the one before it may still be settling."""
        return mk.params(**{**settings, "capital": max(0.0, min(MONEY, MONEY + made(key))) / 2})

    def sentence(s, won, profit):
        if not s["fills"]:
            return "None of its quotes were hit, so nothing was won or lost."
        text = []
        if s["up_shares"]:
            text.append(f"{s['up_shares']:.0f} Up at {s['up_price']:.1f}c")
        if s["down_shares"]:
            text.append(f"{s['down_shares']:.0f} Down at {s['down_price']:.1f}c")
        out = f"Its quotes bought {' and '.join(text)} on average, in {s['fills']} fills. "
        pairs, left = min(s["up_shares"], s["down_shares"]), max(s["held_up"], s["held_down"])
        if pairs >= 1:
            out += f"{pairs:.0f} Up and Down pairs were cashed in at $1 each. "
        if left >= 1:
            side = "Up" if s["held_up"] > s["held_down"] else "Down"
            out += f"The {left:.0f} {side} left over were held to the end and {'paid $1 each' if (side == 'Up') == won else 'paid nothing'}. "
        return out + f"{'Up' if won else 'Down'} won. Result: {'+' if profit >= 0 else '-'}${abs(profit):.2f}."

    def think(m, r):
        inp = m.inputs(r, cfg, size_stats)
        return None if inp is None else score(models, *inp)

    async def decide(ctx, r):
        t0 = time.perf_counter()
        try:
            p = await asyncio.get_running_loop().run_in_executor(pool, think, ctx["market"], r)
        finally:
            ctx["busy"] = False
        if p is None:
            return
        stats["infer_ms"] = 0.9 * stats["infer_ms"] + 0.1 * 1000 * (time.perf_counter() - t0)
        stats["signals"] += 1
        ctx["signal"] = (r, float(p[h, 2] - p[h, 0]), float(p[h, 2] + p[h, 0]))

    async def ticker():
        g = (now_us() // STEP_US + 1) * STEP_US
        while True:
            wait = (g - now_us()) / 1e6
            await asyncio.sleep(max(wait, 0))
            values = btc.step(g)
            for ctx in list(markets.values()):
                m = ctx["market"]
                r = m.step(g, values)
                if r is None:
                    continue
                if not math.isfinite(m.strike) and r >= 9:
                    m.strike = btc.twap_at.get(m.start, math.nan)
                at, signal, move = ctx["signal"]
                if r - at > 10 or ctx["gap"] or not ctx["tradable"]:  # no fresh signal for a second: no quotes
                    signal = move = math.nan
                for maker in ctx["makers"]:
                    maker.step((r + 1) * 100, signal, move)
                if ctx["tradable"] and not ctx["gap"] and cfg.first_step <= r <= cfg.last_step and (r - cfg.first_step) % cfg.stride == 0:
                    if ctx["busy"]:
                        stats["skipped"] += 1
                    else:
                        ctx["busy"] = True
                        asyncio.create_task(decide(ctx, r))
            g += STEP_US

    async def binance():
        while True:
            try:
                async with websockets.connect(BINANCE_WS, max_size=None, open_timeout=15) as ws:
                    async for msg in ws:
                        e = orjson.loads(msg)
                        btc.on_trade(int(e["T"]) * 1000, float(e["p"]), float(e["q"]), bool(e["m"]), now_us())
            except Exception as e:
                print("binance feed:", repr(e)[:200])
                stats["reconnects"] += 1
                await asyncio.sleep(1)

    def lookup(slug):
        for attempt in range(6):
            try:
                r = requests.get(f"{GAMMA}/slug/{slug}", timeout=10)
                if r.status_code == 200:
                    return r.json()
            except Exception as e:
                print("market lookup:", repr(e)[:200])
            time.sleep(2)
        return None

    async def follow(ctx):
        loop, m, makers = asyncio.get_running_loop(), ctx["market"], ctx["makers"]
        info = await loop.run_in_executor(None, lookup, ctx["slug"])
        if not info:
            markets.pop(m.start, None)
            return
        tokens, names = json.loads(info["clobTokenIds"]), json.loads(info["outcomes"])
        up, end = tokens[names.index("Up")], m.start + STEPS * STEP_US
        ms = lambda: (now_us() - m.start) / 1000
        while now_us() < end:
            try:
                async with websockets.connect(CLOB_WS, max_size=None, open_timeout=10) as ws:
                    await ws.send(json.dumps(dict(assets_ids=tokens, type="market", custom_feature_enabled=True)))
                    ping = time.time()
                    while now_us() < end:
                        if time.time() - ping > 8:
                            await ws.send("PING")
                            ping = time.time()
                        try:
                            msg = await asyncio.wait_for(ws.recv(), 2)
                        except asyncio.TimeoutError:
                            continue
                        if not msg or msg[0] not in "[{":
                            continue
                        got = orjson.loads(msg)
                        for e in got if isinstance(got, list) else [got]:
                            kind = e.get("event_type")
                            if kind == "price_change":
                                for pc in e["price_changes"]:
                                    if pc["asset_id"] == up:
                                        m.on_change(pc["price"], pc["size"], pc["side"] == "SELL")
                                        for maker in makers:
                                            maker.on_change(ms(), pc["price"], pc["size"], pc["side"] == "SELL")
                                lag = now_us() / 1000 - float(e["timestamp"])
                                stats["clob_lag_ms"] = lag if stats["clob_lag_ms"] is None else 0.999 * stats["clob_lag_ms"] + 0.001 * lag
                            elif kind == "book" and e["asset_id"] == up:
                                asks, bids = [(a["price"], a["size"]) for a in e["asks"]], [(b["price"], b["size"]) for b in e["bids"]]
                                m.on_book(asks, bids)
                                for maker in makers:
                                    maker.on_book(ms(), asks, bids)
                                ctx["gap"] = False
                                if not ctx["seen"]:
                                    ctx["seen"], ctx["tradable"] = True, now_us() <= m.start and ctx["warm"]
                            elif kind == "last_trade_price":
                                is_up = e["asset_id"] == up
                                took_offer, price = is_up == (e["side"] == "BUY"), float(e["price"])
                                m.on_trade(took_offer, float(e["size"]))
                                for maker in makers:
                                    maker.on_trade(ms(), price if is_up else 1 - price, e["size"], took_offer)
            except Exception as e:
                print("book feed:", ctx["slug"], repr(e)[:200])
            if now_us() < end:
                ctx["gap"] = True
                stats["reconnects"] += 1
                await asyncio.sleep(0.5)
        won = None
        for attempt in range(40):
            info = await loop.run_in_executor(None, lookup, ctx["slug"])
            try:
                prices = [float(p) for p in json.loads(info["outcomePrices"])]
                if info.get("closed") and max(prices) > 0.99:
                    won = prices[names.index("Up")] > 0.5
                    break
            except Exception:
                pass
            await asyncio.sleep(10)
        estimated = won is None
        if estimated:
            won = bool(btc.twap_at.get(end, math.nan) >= m.strike)
        if ctx["tradable"]:
            mine, twin = (maker.summary() for maker in makers)
            profit, twin_profit = (maker.value(float(won)) for maker in makers)
            log.append(dict(id=len(log) + 1, at=time.time(), market=ctx["label"], slug=ctx["slug"], won="Up" if won else "Down", estimated=estimated,
                            profit=profit, rebate=mine["rebate"], fills=mine["fills"], shares=mine["up_shares"] + mine["down_shares"], text=sentence(mine, won, profit),
                            twin_profit=twin_profit, twin_rebate=twin["rebate"], twin_fills=twin["fills"], detail=mine))
            stats["unsaved"] = True
        markets.pop(m.start, None)

    async def schedule():
        while True:
            now, warm = now_us(), len(btc.seconds) == 60
            if warm:
                stats["note"] = "Running"
            nxt = (now // (STEPS * STEP_US) + 1) * STEPS * STEP_US
            if nxt not in markets and now >= nxt - 50_000_000:
                markets[nxt] = dict(market=Market(nxt), makers=[mk.Maker(params(SETTINGS, "profit")), mk.Maker(params(PLAIN, "twin_profit"))], signal=(-99, math.nan, math.nan),
                                    slug=f"btc-updown-5m-{nxt // 1_000_000}", label=f"{clock(nxt)} to {clock(nxt + STEPS * STEP_US)} UTC", busy=False, tradable=False,
                                    warm=warm, gap=False, seen=False)
                asyncio.create_task(follow(markets[nxt]))
            await asyncio.sleep(0.5)

    async def publish():
        while True:
            now = now_us()
            ctx, view = next((c for c in markets.values() if 0 <= c["market"].row_at(now) < STEPS), None), None
            if ctx and ctx["market"].rows:
                m = ctx["market"]
                mid = float(mids(m.book[m.rows - 1]))
                view = dict(label=ctx["label"], seconds_left=round((STEPS - m.rows) / 10), quoting=ctx["tradable"] and not ctx["gap"], mid=mid if math.isfinite(mid) else None,
                            signal=ctx["signal"][1] if m.rows - ctx["signal"][0] <= 12 else None, value=ctx["makers"][0].value(mid / 100) if math.isfinite(mid) else None, **ctx["makers"][0].summary())
            try:
                control = await store.get.aio("control", {})
                if stats.pop("unsaved", False):
                    await store.put.aio("log", log)
                total, twin, curve = 0.0, 0.0, []
                for e in log:
                    total, twin = total + e["profit"], twin + e["twin_profit"]
                    curve.append([e["at"], round(total, 2), round(twin, 2)])
                await store.put.aio("state", dict(heartbeat=time.time(), stats=stats, market=view, curve=curve, log=[{k: v for k, v in e.items() if k != "detail"} for e in log[-100:][::-1]],
                                                  totals=dict(markets=len(log), profit=total, rebate=made("rebate"), fills=made("fills"), shares=made("shares"), twin_profit=twin, twin_rebate=made("twin_rebate"),
                                                              twin_fills=made("twin_fills"), up=sum(e["profit"] > 0 for e in log), down=sum(e["profit"] < 0 for e in log)),
                                                  settings=SETTINGS, plain=PLAIN, money=MONEY, run_until=control.get("run_until", 0)))
                if control.get("run_until", 0) < time.time():
                    return
            except Exception as e:
                print("publish:", repr(e)[:200])
            await asyncio.sleep(2)

    async def main():
        tasks = [asyncio.create_task(f()) for f in (binance, ticker, schedule)]
        await publish()
        for t in tasks:
            t.cancel()

    asyncio.run(main())


@app.function(gpu=["L4", "A10"], cpu=4, memory=16_384, timeout=3600, volumes={V: vol}, max_containers=1)
def pre_nex():
    """The backtest on the recorded days before 14 December, whose signals can only be computed next to the trained model."""
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyarrow==27.0.0"], check=True)

    import numpy as np
    import torch

    import making
    import mm_data
    from pmlob import making as mk
    from pmlob.config import history
    from pmlob.data import Samples
    from pmlob.model import build
    from pmlob.train import predict

    cfg, work = history(), Path("/tmp/work")
    (work / "sig").mkdir(parents=True, exist_ok=True)
    runs = [torch.load(V / "runs" / f"hist-{NAME}-{s}.pt", weights_only=False) for s in cfg.seeds]
    models = []
    for r in runs:
        models.append(build(NAME, cfg).cuda())
        models[-1].load_state_dict(r["state"])
    P = np.array([mk.params(**{**s, "delay": d}) for d in (300.0, 50.0) for s in (SETTINGS, PLAIN)])
    out = dict(store.get("pre_nex", {}))
    for day in PRE_NEX:
        if day in out:
            continue
        data = Samples.from_days(V / "hist", [day], cfg, "cuda", runs[0]["size_stats"], flow=True)
        idx, slot = data.index(), np.load(V / "hist" / f"{day}.npz")["start"] // 300_000_000 % 288  # 5-minute slot of the day
        p = np.mean([predict(m, data, idx) for m in models], 0)[:, cfg.primary]
        sig = np.full((3, 288, 600), np.nan, np.float32)
        sig[:, slot[idx[:, 0]], idx[:, 1] // 5] = p[:, 2] - p[:, 0], p[:, 2] + p[:, 0], data.mid[idx[:, 0], idx[:, 1]]
        np.save(work / "sig" / f"{day}.npy", sig)
        del data
        torch.cuda.empty_cache()
        mm_data.day(day, str(work))
        making.thin_day(str(work), day)
        r = making.run_many([making.Day(work, day)], P)
        out[day] = {name: dict(profit=float(x[:, 2].sum()), rebate=float(x[:, 3].sum()), fills=float(x[:, 4].sum()), shares=float(x[:, 5].sum()), by_market=x[:, 2].round(2).tolist())
                    for name, x in zip(("signal, 0.3 s", "no signal, 0.3 s", "signal, 0.05 s", "no signal, 0.05 s"), r)}
        store["pre_nex"] = out
        print(day, {k: v["profit"] for k, v in out[day].items()}, flush=True)


@app.function(schedule=modal.Period(minutes=5), timeout=120)
def watchdog():
    """Start the one 24-hour run, and restart the trader if it goes quiet (a crash, or Modal's 24-hour limit)."""
    import time
    control = store.get("control")
    if control is None:
        control = dict(run_until=time.time() + 3600 * HOURS)
        store["control"] = control
        pre_nex.spawn()
    if control["run_until"] > time.time() and time.time() - store.get("state", {}).get("heartbeat", 0) > 90:
        print("starting trader")
        trader.spawn()
