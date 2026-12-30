"""README charts and paper figures for the NEX comparison: python nex_charts.py (after baselines.py).

Reads results/results-hist.json (LOBformer's test), results/baselines.json; writes charts/nex_*.png and docs/paper/figures/{nexpnl,speed}.tex.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
FIG = HERE.parent / "docs/paper/figures"
BLUE, GREY, INK, SOFT = "#2a78d6", "#b9b8b4", "#0b0b0b", "#52514e"


def load():
    days = json.loads((HERE / "results/results-hist.json").read_text())["flow"]["by_day"]
    return days, json.loads((HERE / "results/baselines.json").read_text())


def money(v):
    return f"{'-' if v < 0 else '+'}${abs(v):,.0f}"


def settled(speed):
    """Share of the five-second move already in the price, by seconds since the Binance move ended."""
    c = np.array(speed["cents"])
    return np.array(speed["lag"]), 100 * c / c[-1]


def png(days, base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]

    def clean(ax):
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(length=0, labelsize=11)
        ax.grid(axis="y", color="#efeeeb", lw=0.8)
        ax.set_axisbelow(True)

    # 1. profit a day
    x, y = np.arange(len(days)), np.array([d[2] for d in days])
    cut = [d[0] for d in days].index("2026-12-14")
    fig, ax = plt.subplots(figsize=(7, 4.4), dpi=170)
    ax.bar(x, y, 0.72, color=[BLUE if i < cut else GREY for i in x])
    ax.axhline(0, color=SOFT, lw=0.8)
    ax.axvline(cut - 0.5, color=INK, lw=1.2, ls="--")
    ax.set_ylim(-850, 1150)
    ax.text(cut - 0.7, 1130, f"Before NEX\n{money(y[:cut].sum())}", ha="right", va="top", fontsize=12, weight="bold", color=INK)
    ax.text(cut - 0.3, 1130, f"After NEX\n{money(y[cut:].sum())}", ha="left", va="top", fontsize=12, weight="bold", color=INK)
    ax.set_xticks(x[::3], [str(int(d[0][-2:])) for d in days][::3])
    ax.set_xlabel("Day in December 2026", fontsize=11)
    ax.yaxis.set_major_formatter(lambda v, _: f"-${-v:.0f}" if v < 0 else f"${v:.0f}")
    clean(ax)
    ax.set_title("LOBformer's profit each day, same rule throughout", loc="left", fontsize=13, weight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(HERE / "charts/nex_profit_by_day.png")

    # 2. how fast Polymarket follows Binance
    fig, ax = plt.subplots(figsize=(7, 4.4), dpi=170)
    for name, colour, label, at in (("after NEX", GREY, "After NEX", (1.0, 102)), ("before NEX", BLUE, "Before NEX", (1.35, 66))):
        lag, share = settled(base["speed"][name])
        ax.plot(lag, share, color=colour, lw=2.4)
        ax.text(*at, label, fontsize=12, weight="bold", color=INK, va="bottom" if name == "after NEX" else "top")
    ax.axvline(0.6, color=INK, lw=1.2, ls="--")
    ax.text(0.66, 8, "our order arrives\n(0.6 s after the move)", fontsize=10.5, color=SOFT)
    ax.set_xlim(-0.5, 4)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlabel("Seconds after a sharp Bitcoin move on Binance", fontsize=11)
    clean(ax)
    ax.set_title("Share of Polymarket's price move already made", loc="left", fontsize=13, weight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(HERE / "charts/nex_reaction_speed.png")


def tex(days, base):
    bars = lambda some: "".join(f"({d[0]},{d[2]})" for d in some)
    pre, post = [d for d in days if d[0] < "2026-12-14"], [d for d in days if d[0] >= "2026-12-14"]
    total = lambda some: sum(d[2] for d in some)
    sign = lambda v: rf"${'-' if v < 0 else '+'}\us{abs(v):,.0f}$".replace(",", "{,}")
    (FIG / "nexpnl.tex").write_text(rf"""\begin{{tikzpicture}}
\begin{{axis}}[paper,ybar,width=13.5cm,height=5.8cm,bar width=9pt,date coordinates in=x,xticklabel={{\day/\month}},xtick={{2026-12-03,2026-12-06,2026-12-09,2026-12-12,2026-12-15,2026-12-18,2026-12-21}},
 ymin=-850,ymax=1150,xmin=2026-12-02,xmax=2026-12-24,ylabel={{Profit after fees (\us)}},axis x line*=bottom,extra y ticks={{0}},extra y tick style={{grid=major,major grid style={{black,thin}}}}]
\addplot[fill=ink,draw=none,bar shift=0pt] coordinates {{{bars(pre)}}};
\addplot[fill=lt,draw=none,bar shift=0pt] coordinates {{{bars(post)}}};
\draw[dashed] (axis cs:2026-12-13 12:00,-850)--(axis cs:2026-12-13 12:00,1130);
\node[font=\footnotesize,anchor=north east,align=right] at (axis cs:2026-12-13 08:00,1140) {{Before NEX\\{sign(total(pre))}}};
\node[font=\footnotesize,anchor=north west,align=left] at (axis cs:2026-12-13 16:00,1140) {{After NEX\\{sign(total(post))}}};
\end{{axis}}
\end{{tikzpicture}}
""")
    lines = {k: "".join(f"({a:.1f},{b:.1f})" for a, b in zip(*settled(base["speed"][k])) if -0.5 <= a <= 4) for k in ("before NEX", "after NEX")}
    (FIG / "speed.tex").write_text(rf"""\begin{{tikzpicture}}
\begin{{axis}}[paper,width=12cm,height=6cm,xmin=-0.5,xmax=4,ymin=0,ymax=112,ytick={{0,25,50,75,100}},yticklabel={{$\pgfmathprintnumber{{\tick}}\%$}},ymajorgrids,major grid style={{black!8}},
 xlabel={{Seconds after a sharp Bitcoin move on Binance}},ylabel={{Share of price move made}},legend style={{at={{(0.98,0.08)}},anchor=south east}}]
\addplot[black!45,very thick,densely dashed] coordinates {{{lines["after NEX"]}}};
\addplot[ink,very thick] coordinates {{{lines["before NEX"]}}};
\legend{{After NEX,Before NEX}}
\draw[black!65,thin] (axis cs:0.6,0)--(axis cs:0.6,108);
\node[anchor=west,font=\footnotesize,text=black!65] at (axis cs:0.64,8) {{Our order arrives}};
\end{{axis}}
\end{{tikzpicture}}
""")


if __name__ == "__main__":
    d, b = load()
    png(d, b)
    tex(d, b)
