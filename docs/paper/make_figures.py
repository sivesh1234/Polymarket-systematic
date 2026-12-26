"""Write the paper's generated figures: python docs/paper/make_figures.py (needs numpy), then run pdflatex on lobformer.tex.

model.tex     four-step picture of the model; the heat strip and attention weights are illustrative
live.tex      running profit of the live run inside the band of random favourite buyers
null.tex      distribution of random favourite buyers against the live run
loss.tex      training and validation loss of LOBformer and DeepLOB, from research/results/training-curves.json
The live and null charts come from research/paper_null.py, so they match the README's versions.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "research"))
import paper_null as pn  # noqa: E402

FIG = HERE / "figures"


def model():
    random.seed(4)
    o = [r"\begin{tikzpicture}[x=1cm,y=1cm,font=\footnotesize]"]
    a = o.append

    def step(y, n, title, sub):
        a(rf"\node[circle,fill=black,text=white,font=\footnotesize\bfseries,inner sep=1.6pt] at (0.25,{y}) {{{n}}};")
        a(rf"\node[anchor=base west] at (0.6,{y - .1:.2f}) {{\textbf{{{title}}}\enspace\textcolor{{black!65}}{{{sub}}}}};")

    # 1. input
    step(0, 1, "Input.", "100 snapshots of the last ten seconds, 45 values in each")
    x0, cw, y = 3.0, 0.11, -0.45
    for name, sub, rows, rh in ((r"10 ask levels", "price, size", 10, .105), ("10 bid levels", "price, size", 10, .105), ("Trades", "both venues", 5, .15)):
        top = y
        for r in range(rows):
            v, c0 = random.random(), 0
            for c in range(101):
                new = c < 100 and random.random() < (0.05 if rows == 10 else 0.6)
                if (new or c == 100) and c > c0:
                    a(rf"\fill[ink!{8 + 82 * v:.0f}] ({x0 + c0 * cw:.2f},{y:.3f}) rectangle ({x0 + c * cw:.2f},{y - rh + .008:.3f});")
                    c0 = c
                if new:
                    v = random.random() ** 1.5
            y -= rh
        a(rf"\node[anchor=east,align=right] at ({x0 - .12},{(top + y) / 2:.2f}) {{{name}\\[-2pt]{{\scriptsize\textcolor{{black!65}}{{{sub}}}}}}};")
        y -= .12
    a(rf"\node[anchor=north west,font=\scriptsize,inner sep=1pt] at ({x0},{y + .04:.2f}) {{10 s ago}};")
    a(rf"\node[anchor=north east,font=\scriptsize,inner sep=1pt] at ({x0 + 11:.2f},{y + .04:.2f}) {{now}};")

    # 2. tokens
    y = -4.35
    step(y, 2, "Embedding.", r"Each snapshot becomes a token in $\mathbb{R}^{128}$, plus a learned position")
    xs = [0.7 + 1.0 * k for k in range(10)]
    tok = r"draw=ink,fill=ink!10,rounded corners=1.5pt,minimum size=.55cm,inner sep=0pt"
    ctx = r"draw=acc,fill=acc!12,thick,rounded corners=1.5pt,minimum width=1.7cm,minimum height=.6cm"
    for k, x in enumerate(xs):
        a(rf"\node at ({x},{y - .65:.2f}) {{$\cdots$}};" if k == 5 else rf"\node[{tok}] at ({x},{y - .65:.2f}) {{}};")
    a(rf"\node[{ctx}] at (13.1,{y - .65:.2f}) {{Context}};")
    a(rf"\node[anchor=north west,font=\scriptsize,inner sep=0pt] at (.42,{y - 1.05:.2f}) {{100 snapshot tokens}};")
    a(rf"\node[anchor=north east,font=\scriptsize,inner sep=0pt] at (13.95,{y - 1.05:.2f}) {{1 context token: price, time left, Bitcoin against its opening price}};")

    # 3. attention
    y = -6.35
    step(y, 3, "Transformer encoder, six layers.", "Every token attends to every other token")
    a(rf"\draw[black!30,rounded corners=3pt,fill=black!2] (0,{y - .35:.2f}) rectangle (14,{y - 3.05:.2f});")
    ay, by = y - .8, y - 2.15
    weight = [.1, .15, .12, .5, .2, 0, .25, .9, .4, 1]
    for k, x in enumerate(xs):
        if k == 5:
            continue
        w = weight[k]
        a(rf"\draw[acc!{35 + 60 * w:.0f},line width={.4 + 2.4 * w:.2f}pt] ({x},{ay - .27:.2f}) .. controls ({x},{by + .25:.2f}) and ({max(9.6, x + .3):.2f},{by + .1:.2f}) .. (12.25,{by});")
    for k, x in enumerate(xs):
        a(rf"\node at ({x},{ay:.2f}) {{$\cdots$}};" if k == 5 else rf"\node[{tok}] at ({x},{ay:.2f}) {{}};")
    a(rf"\node[{ctx}] at (13.1,{by:.2f}) {{Context}};")
    a(rf"\node[anchor=west,align=left] at (.3,{y - 2.55:.2f}) {{Self-attention with 8 heads (thicker line: more weight),\\then a feed-forward network of width 512 for each token}};")

    # 4. output
    y = -9.95
    step(y, 4, "Output.", "Nine probabilities, read off the context token")
    for c, t in enumerate(("Fall", "No large move", "Rise")):
        a(rf"\node at ({6.3 + 2.5 * c},{y - .5:.2f}) {{{t}}};")
    for r, (t, cents) in enumerate(((10, 5), (30, 10), (60, 15))):
        yy, main = y - .95 - .52 * r, r == 1
        lab = f"{t} seconds, over {cents} cents"
        a(rf"\node[anchor=east] at (4.95,{yy:.2f}) {{{r'\textbf{' + lab + '}' if main else lab}}};")
        for c in range(3):
            hot = main and c != 1
            sym = (r"$\hat p^{\,-}_{30}$", "", r"$\hat p^{\,+}_{30}$")[c] if main else ""
            a(rf"\node[draw={'acc,thick,fill=acc!12' if hot else 'black!30'},rounded corners=1.5pt,minimum width=2.3cm,minimum height=.42cm,inner sep=0pt] at ({6.3 + 2.5 * c},{yy:.2f}) {{{sym}}};")
    a(rf"\node[fill=black!88,text=white,rounded corners=2pt,minimum width=14cm,minimum height=.7cm] at (7,{y - 2.75:.2f}) {{Signal $s(t)=\hat p^{{\,+}}_{{30}}(t)-\hat p^{{\,-}}_{{30}}(t)$, averaged over three separately trained copies}};")
    a(r"\end{tikzpicture}")
    (FIG / "model.tex").write_text("\n".join(o) + "\n")


def charts():
    d, trades = pn.load()
    pnl = np.array([t["pnl"] for t in trades])
    first, end = int(trades[0]["slug"].split("-")[-1]), 1798316100

    paths = pn.null(d, 30, 120, first, end, len(pnl), paths=True)
    lo, hi = np.c_[[0, 0], np.quantile(paths, [.05, .95], axis=1)]
    mean = np.r_[0, paths.mean(1)]
    run = pnl.cumsum()
    print('trades outside the band:', int(((run < lo[1:]) | (run > hi[1:])).sum()), 'of', len(run))
    pts = lambda v: "".join(f"({i},{x:.1f})" for i, x in enumerate(v))
    (FIG / "live.tex").write_text(rf"""\begin{{tikzpicture}}
\begin{{axis}}[paper,width=12.9cm,height=7.2cm,xmin=0,xmax=102,ymin=-350,ymax=500,xlabel={{Trade number}},ylabel={{Cumulative profit (\us)}},clip=false,
 ytick={{-300,-200,-100,0,100,200,300,400,500}},ymajorgrids,major grid style={{black!8}},axis on top=false]
\addplot[name path=lo,draw=none,forget plot] coordinates {{{pts(lo)}}};
\addplot[name path=hi,draw=none,forget plot] coordinates {{{pts(hi)}}};
\addplot[black!10,forget plot] fill between[of=lo and hi];
\draw[black!45,thin] (axis cs:0,0)--(axis cs:102,0);
\addplot[black!65,dashed,thick] coordinates {{{pts(mean)}}};
\addplot[ink,very thick] coordinates {{{pts(np.r_[0, pnl.cumsum()])}}};
\node[anchor=west,align=left,font=\footnotesize] at (axis cs:102.5,{pnl.sum() + 8:.0f}) {{\textbf{{LOBformer}}\\$+\us{pnl.sum():.0f}$}};
\node[anchor=west,align=left,font=\footnotesize,text=black!65] at (axis cs:102.5,{mean[-1] - 8:.0f}) {{Random mean\\$+\us{mean[-1]:.0f}$}};
\node[anchor=east,align=right,font=\footnotesize,text=black!65] at (axis cs:99,-185) {{Nine in ten random traders\\end inside the band}};
\end{{axis}}
\end{{tikzpicture}}
""")

    bins = np.arange(-900, 1000, 40)
    o = [r"\begin{tikzpicture}", r"""\begin{groupplot}[group style={group size=1 by 2,vertical sep=1.35cm},paper,width=13.2cm,height=5cm,ybar interval,grid=none,xmajorgrids=false,axis on top,
 xmin=-900,xmax=1000,ymin=0,ymax=9,axis y line=none,axis x line*=bottom,xtick={-750,-500,-250,0,250,500,750},x tick label as interval=false,title style={font=\small,yshift=-2pt}]"""]
    for k, (name, top) in enumerate((("final minute", 60), ("final two minutes", 120))):
        rep = pn.null(d, 30, top, first, end, len(pnl))[2]
        share = np.histogram(rep, bins)[0] / len(rep) * 100
        m, p = rep.mean(), (rep >= pnl.sum()).mean()
        print(name, round(m, 1), p)
        o.append(rf"\nextgroupplot[title={{({'ab'[k]}) Buying the favourite in the {name}: {p * 100:.0f}\% of random traders do as well}}{',xlabel={Total profit over 102 trades (' + chr(92) + 'us)}' if k else ''}]")
        o.append(r"\addplot[fill=lt,draw=white] coordinates {" + "".join(f"({b},{s:.3f})" for b, s in zip(bins, np.r_[share, 0])) + "};")
        sign = "+" if m >= 0 else "-"
        o.append(rf"\draw[black!65,dashed,thick] (axis cs:{m:.1f},0)--(axis cs:{m:.1f},8.2);\node[anchor=south east,xshift=-3pt,font=\footnotesize,text=black!65,inner sep=2pt] at (axis cs:{m:.1f},7.75) {{Random mean ${sign}\us{abs(m):.0f}$}};")
        o.append(rf"\draw[ink,ultra thick] (axis cs:{pnl.sum():.1f},0)--(axis cs:{pnl.sum():.1f},8.2);\node[anchor=south west,font=\footnotesize,inner sep=2pt] at (axis cs:{pnl.sum() + 6:.1f},7.75) {{\textbf{{LOBformer}} $+\us{pnl.sum():.0f}$}};")
    o += [r"\end{groupplot}", r"\end{tikzpicture}"]
    (FIG / "null.tex").write_text("\n".join(o) + "\n")


def losses():
    runs = json.loads((pn.HERE / "results/training-curves.json").read_text())["runs"]
    o = [r"\begin{tikzpicture}", r"""\begin{groupplot}[group style={group size=2 by 1,horizontal sep=1.5cm},paper,width=7.6cm,height=6.2cm,xmin=0,xmax=10.2,xlabel={Passes over the training data},
 xtick={0,2,4,6,8,10},yticklabel style={/pgf/number format/fixed,/pgf/number format/precision=3,/pgf/number format/fixed zerofill},title style={font=\small,yshift=-3pt},ymajorgrids,major grid style={black!8}]"""]
    look = (("context", "acc,semithick,densely dashed", "DeepLOB"), ("flow", "ink,semithick", r"\LOB{}"))
    for title, lim, val in (("(a) Training loss, all horizons", "ymin=0.828,ymax=0.872", False), ("(b) Validation loss, 30 seconds", "ymin=0.881,ymax=0.893", True)):
        o.append(rf"\nextgroupplot[title={{{title}}},{lim}{',ylabel={Cross-entropy}' if not val else ''}]")
        for name, style, label in look:
            for seed in range(3):
                r = runs[f"{name}/{seed}"]
                if val:
                    pts = [(v[0], v[2]) for v in r["val"]]
                else:  # average the 100-step readings over quarter passes; the first quarter is off the scale
                    t = np.array(r["train"])
                    q = np.ceil(t[:, 0] * 4 - 1e-9)
                    pts = [(k / 4 - .125, t[q == k, 1].mean()) for k in np.unique(q) if k > 1]
                mark = ",mark=*,mark size=1.1pt,mark options={solid}" if val else ""
                o.append(rf"\addplot[{style}{mark}{',forget plot' if seed else ''}] coordinates {{" + "".join(f"({a:.3f},{b:.4f})" for a, b in pts) + "};")
            if not val:
                o.append(rf"\addlegendentry{{{label}}}")
    o += [r"\end{groupplot}", r"\end{tikzpicture}"]
    (FIG / "loss.tex").write_text("\n".join(o) + "\n")


if __name__ == "__main__":
    model()
    losses()
    charts()
