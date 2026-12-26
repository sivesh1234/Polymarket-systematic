"""Paper trading: run the trained transformer on Polymarket's live Bitcoin 5-minute markets. No orders are ever sent.

Run from this folder:

    modal deploy modal_paper.py                # the trader, plus a watchdog that restarts it if it dies
    python paper_ctl.py start 24               # run for 24 hours      (python paper_ctl.py stop  to end early)

Every 100 ms it rebuilds the book exactly as the backtest did from files (see pmlob/live.py); every 0.5 s it asks the
three trained runs for a signal. The rule (README.md in this folder has it in full): the signal must clear a bar that
depends on the price of the side to buy (BANDS, BARS), at most one position per market, at most MAX_COST dollars each,
bought 0.3 s after the decision at the live asking prices and held until the market settles, fees included.
State for the web page goes to the Modal Dict "pmlob-paper"; every signal is kept there too, one entry per hour
("signals-<hour>": rows of time, signal, chance of a rise, chance of a fall, Up price).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the shared pmlob package sits one folder up

import modal

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.16.0", "numpy==2.5.3", "polars==2.2.0", "numba==0.68.1", "requests", "websockets", "orjson")
         .add_local_python_source("pmlob"))
app = modal.App("polymarket-lob-paper", image=image)
vol = modal.Volume.from_name("polymarket-lob", create_if_missing=True)
paper = modal.Dict.from_name("pmlob-paper", create_if_missing=True)
V = Path("/data")
CLOB_WS = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
BINANCE_WS = "wss://data-stream.binance.vision/ws/btcusdt@aggTrade"
GAMMA = "https://gamma-api.polymarket.com/markets"
NAME = "flow"
BANDS, BARS, MAX_COST = (50.0, 70.0, 85.0), (0.3, 0.3, 0.5, 0.7), 40.0  # bar by the price of the side bought; dollars at most per position


@app.function(cpu=4, memory=4096, timeout=24 * 3600, volumes={V: vol}, max_containers=1)
def trader():
    import asyncio
    import datetime as dt
    from concurrent.futures import ThreadPoolExecutor
    import math
    import time
    from dataclasses import replace

    import numpy as np
    import orjson
    import requests
    import torch
    import websockets

    from pmlob.config import history
    from pmlob.data import mids
    from pmlob.live import BtcFeed, Market, describe_fill, score
    from pmlob.model import build
    from pmlob.prep import STEP_US, STEPS

    torch.set_num_threads(2)
    cfg = history()
    vol.reload()
    runs = [torch.load(V / "runs" / f"hist-{NAME}-{s}.pt", weights_only=False, map_location="cpu") for s in cfg.seeds]
    models = []
    for r in runs:
        m = build(NAME, cfg)
        m.load_state_dict(r["state"])
        models.append(m.eval())
    size_stats = runs[0]["size_stats"]
    threshold = json.loads((V / "runs" / "results-hist.json").read_text())[NAME]["threshold"]
    h = cfg.primary

    now_us = lambda: time.time_ns() // 1000
    clock = lambda us: dt.datetime.fromtimestamp(us / 1e6, dt.timezone.utc).strftime("%H:%M:%S")
    btc, markets = BtcFeed(), {}
    trades = list(paper.get("trades", []))
    pool = ThreadPoolExecutor(1)  # one signal at a time, off the thread that keeps the clock
    stats = dict(started=time.time(), decisions=0, late=0, skipped=0, reconnects=0, infer_ms=0.0, clob_lag_ms=None, binance_lag_ms=None,
                 behind_ms=0.0, last_signal=None, note="Warming up: collecting 60 seconds of Bitcoin prices")
    hour_key = lambda: f"signals-{int(time.time() // 3600)}"
    signals = {hour_key(): list(paper.get(hour_key(), []))}  # carry on the hour in progress after a restart
    money = lambda v: f"{'+' if v >= 0 else '-'}${abs(v):,.2f}"

    def sentence(t):
        f, side = t["fill"], t["side"]
        own = lambda up_mid: up_mid if side == "Up" else 100 - up_mid
        left = f"{int(t['seconds_left'] // 60)}m {int(t['seconds_left'] % 60)}s"
        s = (f"The model put {t['p_up']:.0%} on Up rising 10c or more in the next 30 seconds and {t['p_down']:.0%} on it falling that much "
             f"(signal {t['score']:+.2f}, bar {t.get('bar', threshold):.2f}), with Up at {t['up_mid']:.1f}c and {left} left in the market. ")
        if not f["shares"]:
            return s + f"It tried to buy {side} 0.3 seconds later but nothing was on offer, so no trade happened."
        s += (f"Bought {f['shares']:.0f} {side} shares at {f['buy_price']:.1f}c each: ${f['cost']:.2f} plus ${f['buy_fee']:.2f} in fees. ")
        if t.get("rule") == "settle":
            if t["status"] == "waiting for the result":
                return s + "They are held until the market settles: each share pays $1 if " + side + " wins and nothing if it loses."
            return s + (f"Held until the market settled: {side} {'won, so each share paid $1' if t['won'] else 'lost, so the shares paid nothing'}"
                        f"{' (result estimated from the Binance price)' if t.get('estimated') else ''}. Result: {money(t['pnl'])}.")
        if f["sold"]:
            s += f"Sold {f['sold']:.0f} of them 30 seconds later at {f['sell_price']:.1f}c each: ${f['proceeds']:.2f} less ${f['sell_fee']:.2f} in fees. "
        if f["up_mid_in"] is not None and f["up_mid_out"] is not None:
            s += f"{side} moved from {own(f['up_mid_in']):.1f}c to {own(f['up_mid_out']):.1f}c while it was held. "
        if f["left"] > 0.005:
            if t["status"] == "waiting for the result":
                return s + f"{f['left']:.0f} shares could not be sold and are held until the market settles."
            s += (f"{f['left']:.0f} shares could not be sold and were held to the end: {side} {'won, so they paid $1 each' if t['won'] else 'lost, so they paid nothing'}"
                  f"{' (result estimated from the Binance price)' if t.get('estimated') else ''}. ")
        return s + f"Result: {money(t['pnl'])}."

    def finish(t, won=None, estimated=False):
        f = t["fill"]
        if f["left"] > 0.005:
            t.update(won=bool(won), estimated=estimated, pnl=f["cash"] + (f["left"] if won else 0.0))
        else:
            t["pnl"] = f["cash"] if f["shares"] else 0.0
        t["status"] = "closed" if f["shares"] else "not filled"
        t["text"] = sentence(t)
        stats["unsaved"] = True

    def on_row(ctx, r):
        m = ctx["market"]
        for t in ctx["trades"]:
            if t["status"] == "open" and t.get("rule") == "settle":
                if r == t["entry_row"]:  # bought, and kept until the market settles (Sivesh's choice, 2026-12-25 23:00 UTC)
                    f = describe_fill(m, r, r, t["side"] == "Up", replace(ctx["cfg"], shares=float(t.get("want", ctx["cfg"].shares))))
                    f.update(sold=0.0, proceeds=0.0, sell_fee=0.0, sell_price=None, up_mid_out=None, left=f["shares"], cash=-(f["cost"] + f["buy_fee"]))
                    t["fill"] = f
                    if f["shares"]:
                        t["status"] = "waiting for the result"
                        t["text"] = sentence(t)
                    else:
                        finish(t)
            elif t["status"] == "open" and r == t["exit_row"]:
                t["fill"] = describe_fill(m, t["entry_row"], t["exit_row"], t["side"] == "Up", ctx["cfg"])
                if t["fill"]["left"] > 0.005:
                    t["status"] = "waiting for the result"
                    t["text"] = sentence(t)
                else:
                    finish(t)

    def think(m, r, c):
        inp = m.inputs(r, c, size_stats)
        return None if inp is None else score(models, *inp)

    async def decide(ctx, r):
        t0, m = time.perf_counter(), ctx["market"]
        try:
            p = await asyncio.get_running_loop().run_in_executor(pool, think, m, r, ctx["cfg"])
        finally:
            ctx["busy"] = False
        if p is None:
            return
        stats["infer_ms"] = 0.9 * stats["infer_ms"] + 0.1 * 1000 * (time.perf_counter() - t0)
        stats["decisions"] += 1
        s = float(p[h, 2] - p[h, 0])
        mid = float(mids(m.book[r]))
        stats["last_signal"] = dict(at=time.time(), p_up=float(p[h, 2]), p_down=float(p[h, 0]), score=s, up_mid=mid, market=ctx["label"])
        signals.setdefault(hour_key(), []).append([round((m.start + (r + 1) * STEP_US) / 1e6, 1), round(s, 4), round(float(p[h, 2]), 4), round(float(p[h, 0]), 4), round(mid, 2)])
        # Sivesh, 2026-12-25 23:14 UTC: keep the number of trades but balance wins and losses. The bar is lower where the
        # side is near even money and higher where it is dear, and no position costs more than MAX_COST dollars.
        b = m.book[r]
        ask = float(b[0]) / 10 if s > 0 else (100 - float(b[2]) / 10 if b[2] >= 0 else -1.0)
        if not 0 < ask < 100:
            return
        bar = BARS[int(np.digitize(ask, BANDS))]
        if abs(s) <= bar or r < ctx["free"]:
            return
        if m.rows > r + cfg.delay:  # the answer came too late to trade 0.3 s after the decision
            stats["late"] += 1
            return
        ctx["free"] = STEPS  # one position per market, kept to the end
        t = dict(id=len(trades) + 1, market=ctx["label"], slug=ctx["slug"], at=time.time(), time=clock(m.start + (r + 1) * STEP_US),
                 side="Up" if s > 0 else "Down", p_up=float(p[h, 2]), p_down=float(p[h, 0]), score=s, up_mid=mid,
                 seconds_left=(STEPS - r - 1) / 10, entry_row=r + cfg.delay, exit_row=min(r + cfg.delay + cfg.hold, STEPS - 1),
                 fee_rate=ctx["cfg"].fee_rate, status="open", pnl=None, fill=None, rule="settle", bar=bar, want=round(min(cfg.shares, 100 * MAX_COST / ask)))
        t["text"] = (f"Open: the model put {t['p_up']:.0%} on Up rising 10c or more and {t['p_down']:.0%} on it falling (signal {s:+.2f}). "
                     f"Buying {t['want']} {t['side']} shares with Up at {mid:.1f}c; they are held until the market settles.")
        trades.append(t)
        ctx["trades"].append(t)

    async def ticker():
        g = (now_us() // STEP_US + 1) * STEP_US
        while True:
            wait = (g - now_us()) / 1e6
            if wait > 0:
                await asyncio.sleep(wait)
            else:
                stats["behind_ms"] = max(stats["behind_ms"] * 0.995, -wait * 1000)
                await asyncio.sleep(0)
            vals = btc.step(g)
            for ctx in list(markets.values()):
                m = ctx["market"]
                r = m.step(g, vals)
                if r is None:
                    continue
                if not math.isfinite(m.strike) and r >= 9:
                    m.strike = btc.twap_at.get(m.start, math.nan)
                on_row(ctx, r)
                if ctx["tradable"] and r >= cfg.first_step and (r - cfg.first_step) % cfg.stride == 0 and r <= cfg.last_step and not ctx["gap"]:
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
                        e, n = orjson.loads(msg), now_us()
                        btc.on_trade(int(e["T"]) * 1000, float(e["p"]), float(e["q"]), bool(e["m"]), n)
                        lag = (n - int(e["T"]) * 1000) / 1000
                        stats["binance_lag_ms"] = lag if stats["binance_lag_ms"] is None else 0.99 * stats["binance_lag_ms"] + 0.01 * lag
            except Exception as e:
                print("binance feed:", repr(e)[:200])
                stats["reconnects"] += 1
                await asyncio.sleep(1)

    def lookup(slug):
        for attempt in range(6):
            try:
                r = requests.get(f"{GAMMA}/slug/{slug}", timeout=10)  # the ?slug= search leaves out closed markets
                if r.status_code == 200:
                    return r.json()
            except Exception as e:
                print("market lookup:", repr(e)[:200])
            time.sleep(2)
        return None

    async def follow(ctx):
        """Follow one market's book from before it opens until just after it closes, then settle anything still held."""
        loop, m = asyncio.get_running_loop(), ctx["market"]
        info = await loop.run_in_executor(None, lookup, ctx["slug"])
        if not info:
            print("no market found for", ctx["slug"])
            ctx["tradable"] = False
            return
        tokens, names = json.loads(info["clobTokenIds"]), json.loads(info["outcomes"])
        up = tokens[names.index("Up")]
        fees = info.get("feeSchedule") or {}
        ctx["cfg"] = replace(cfg, fee_rate=float(fees.get("rate", 0.0)) if info.get("feesEnabled") else 0.0)
        end = m.start + STEPS * STEP_US + 3_000_000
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
                                lag = now_us() / 1000 - float(e["timestamp"])
                                stats["clob_lag_ms"] = lag if stats["clob_lag_ms"] is None else 0.999 * stats["clob_lag_ms"] + 0.001 * lag
                            elif kind == "book":
                                if e["asset_id"] == up:
                                    m.on_book([(a["price"], a["size"]) for a in e["asks"]], [(b["price"], b["size"]) for b in e["bids"]])
                                    ctx["gap"] = False
                                    if ctx["ready_at"] is None:
                                        ctx["ready_at"] = now_us()
                                        ctx["tradable"] = ctx["ready_at"] <= m.start and ctx["warm"]
                            elif kind == "last_trade_price":
                                m.on_trade((e["asset_id"] == up) == (e["side"] == "BUY"), float(e["size"]))
                            elif kind == "market_resolved" and e.get("winning_asset_id"):
                                ctx["won_up"] = e["winning_asset_id"] == up
            except Exception as e:
                print("book feed:", ctx["slug"], repr(e)[:200])
            if now_us() < end:  # the connection dropped: no decisions until a fresh snapshot arrives
                ctx["gap"] = True
                stats["reconnects"] += 1
                await asyncio.sleep(0.5)
        held = [t for t in ctx["trades"] if t["status"] == "waiting for the result"]
        for t in ctx["trades"]:
            if t["status"] == "open":  # should not happen: the last exit row is the market's last row
                on_row(ctx, STEPS - 1)
                if t["status"] == "open":
                    t.update(status="not filled", pnl=0.0, text="The market closed before the order could be placed, so no trade happened.")
        for attempt in range(30):
            if not held or ctx["won_up"] is not None:
                break
            await asyncio.sleep(10)
            info = await loop.run_in_executor(None, lookup, ctx["slug"])
            try:
                prices = [float(p) for p in json.loads(info["outcomePrices"])]
                if info.get("closed") and max(prices) > 0.99:
                    ctx["won_up"] = prices[names.index("Up")] > 0.5
            except Exception:
                pass
        estimated = ctx["won_up"] is None
        if held and estimated:
            final = btc.twap_at.get(m.start + STEPS * STEP_US, math.nan)
            ctx["won_up"] = bool(final >= m.strike)
        for t in held:
            finish(t, ctx["won_up"] == (t["side"] == "Up"), estimated)
        markets.pop(m.start, None)

    async def schedule():
        while True:
            now = now_us()
            warm = len(btc.seconds) == 60
            if warm and stats["note"].startswith("Warming"):
                stats["note"] = "Running"
            nxt = (now // (STEPS * STEP_US) + 1) * STEPS * STEP_US
            if nxt not in markets and now >= nxt - 50_000_000:
                s = nxt // 1_000_000
                ctx = dict(market=Market(nxt), slug=f"btc-updown-5m-{s}", label=f"{clock(nxt)[:5]} to {clock(nxt + STEPS * STEP_US)[:5]} UTC",
                           trades=[], free=0, busy=False, tradable=False, warm=warm, gap=False, ready_at=None, won_up=None, cfg=cfg)
                markets[nxt] = ctx
                asyncio.create_task(follow(ctx))
            await asyncio.sleep(0.5)

    def summary():
        done = [t for t in trades if t["status"] == "closed"]
        fees = sum(t["fill"]["buy_fee"] + t["fill"]["sell_fee"] for t in done)
        total, curve = 0.0, []
        for t in done:
            total += t["pnl"]
            curve.append([t["at"], round(total, 2)])
        return dict(trades=len(done), wins=sum(t["pnl"] > 0 for t in done), pnl=round(total, 2), fees=round(fees, 2),
                    before_fees=round(total + fees, 2), open=sum(t["status"] in ("open", "waiting for the result") for t in trades),
                    not_filled=sum(t["status"] == "not filled" for t in trades), curve=curve[-2000:],
                    first=trades[0]["at"] if trades else None)

    async def save_signals():
        while True:
            await asyncio.sleep(10)
            try:
                for k in list(signals):
                    await paper.put.aio(k, list(signals[k]))
                    if k != hour_key():
                        signals.pop(k)
            except Exception as e:
                print("saving signals:", repr(e)[:200])

    async def publish():
        while True:
            now = now_us()
            live = next((c for c in markets.values() if 0 <= c["market"].row_at(now) < STEPS), None)
            view = None
            if live:
                m = live["market"]
                r = max(m.rows - 1, 0)
                b = m.book[r]
                view = dict(label=live["label"], seconds_left=round((STEPS - m.rows) / 10), tradable=bool(live["tradable"] and not live["gap"]),
                            up_bid=None if b[2] < 0 else float(b[2]) / 10, up_ask=None if b[0] < 0 else float(b[0]) / 10,
                            btc=None if not math.isfinite(btc.spot) else btc.spot,
                            btc_vs_open_bp=None if not (math.isfinite(m.strike) and math.isfinite(btc.spot)) else 1e4 * (btc.spot / m.strike - 1),
                            fee_rate=live["cfg"].fee_rate, trades_here=len(live["trades"]))
            try:
                control = await paper.get.aio("control", {})
                if stats.pop("unsaved", False):
                    await paper.put.aio("trades", trades)
                await paper.put.aio("state", dict(heartbeat=time.time(), stats=stats, market=view, summary=summary(), trades=trades[-300:][::-1],
                                                  rule=dict(threshold=threshold, shares=cfg.shares, delay_s=cfg.delay / 10, hold_s=cfg.hold / 10, bars=dict(bands=BANDS, bars=BARS, max_cost=MAX_COST), banded_from=next((t["id"] for t in trades if "want" in t), len(trades) + 1), settle_from=next((t["id"] for t in trades if t.get("rule") == "settle"), len(trades) + 1)),
                                                  run_until=control.get("run_until", 0)))
                if control.get("run_until", 0) < time.time():
                    print("run window is over, stopping")
                    return
            except Exception as e:
                print("publish:", repr(e)[:200])
            await asyncio.sleep(2)

    async def main():
        tasks = [asyncio.create_task(f()) for f in (binance, ticker, schedule, save_signals)]
        await publish()
        for k, rows in signals.items():
            await paper.put.aio(k, rows)
        for t in tasks:
            t.cancel()

    asyncio.run(main())


@app.function(schedule=modal.Period(minutes=3), timeout=120)
def watchdog():
    """Restart the trader if it should be running and has gone quiet (a crash, or Modal's 24-hour limit)."""
    import time
    control, state = paper.get("control", {}), paper.get("state", {})
    if control.get("run_until", 0) > time.time() and time.time() - state.get("heartbeat", 0) > 60:
        print("starting trader")
        trader.spawn()
