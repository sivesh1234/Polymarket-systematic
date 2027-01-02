"""What was left of $1,000, market by market, on the five test days: python making_chart.py (reads results/market-making.json)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
paths = json.loads((HERE / "results/market-making.json").read_text())["money_left_by_day"]
fig, ax = plt.subplots(figsize=(7, 5), dpi=200, facecolor="#fcfcfb")
ax.set_facecolor("#fcfcfb")
for name, color, label, at in (("no signal", "#8a8984", "Without the signal", (0.8, 50)), ("signal", "#2a78d6", "With the LOBformer signal", (1.95, 760))):
    x, y = np.array(paths[name]).T
    ax.plot(x, y, color=color, lw=2, solid_joinstyle="round")
    ax.text(*at, label, color="#0b0b0b", fontsize=12)
    ax.plot(at[0] - 0.13, at[1] + 14, "s", color=color, ms=8, clip_on=False)
ax.set(xlim=(0, 5), ylim=(0, 1100), xticks=np.arange(5) + 0.5, xticklabels=[f"{d} Dec" for d in range(19, 24)], yticks=[0, 250, 500, 750, 1000])
ax.set_yticklabels(["$0", "$250", "$500", "$750", "$1,000"])
ax.tick_params(length=0, labelsize=11, colors="#52514e")
ax.grid(axis="y", color="#e9e8e4", lw=0.8)
ax.set_axisbelow(True)
ax.spines[:].set_visible(False)
fig.text(0.03, 0.95, "Market making used up almost all of the $1,000", fontsize=15, weight="bold", color="#0b0b0b")
fig.text(0.03, 0.905, "Money left on days not used to choose the settings, before maker rebates", fontsize=11, color="#52514e")
fig.subplots_adjust(left=0.11, right=0.97, top=0.86, bottom=0.08)
fig.savefig(HERE / "charts/market_making_1000.png")
