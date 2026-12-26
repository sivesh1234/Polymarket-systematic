"""Start or stop the paper trader:  python paper_ctl.py start [hours]  |  stop  |  reset  |  status"""
import sys
import time

import modal

paper = modal.Dict.from_name("pmlob-paper", create_if_missing=True)
cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
if cmd == "start":
    paper["control"] = dict(run_until=time.time() + 3600 * float(sys.argv[2] if len(sys.argv) > 2 else 24))
    if time.time() - paper.get("state", {}).get("heartbeat", 0) > 60:
        modal.Function.from_name("polymarket-lob-paper", "trader").spawn()
    print("running until", time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(paper["control"]["run_until"])))
elif cmd == "stop":
    paper["control"] = dict(run_until=0)
    print("stop requested; the trader exits within a few seconds")
elif cmd == "reset":
    paper["trades"] = []
    print("trade log cleared")
else:
    s = paper.get("state", {})
    print({k: s.get(k) for k in ("heartbeat", "stats", "market", "run_until")}, {k: v for k, v in s.get("summary", {}).items() if k != "curve"})
    for t in s.get("trades", [])[:5]:
        print(t["id"], t["status"], t["text"])
