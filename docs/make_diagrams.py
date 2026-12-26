"""Draw the two README diagrams: python docs/make_diagrams.py (needs playwright with Chromium). Patterns inside them are illustrative."""
import os
import random
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).parent
INK, SOFT, LINE, BLUE, PALE, ORANGE, CREAM = "#0b0b0b", "#52514e", "#d9d8d4", "#2a78d6", "#e6f0fc", "#eb6834", "#fdeee7"
random.seed(4)
out = []


def text(x, y, s, size=20, color=INK, weight=400, anchor="start"):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>')


def box(x, y, w, h, fill="#fff", stroke=LINE, r=10, sw=1.5):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')


def arrow(x1, y1, x2, y2, color=SOFT):
    out.append(f'<path d="M{x1} {y1}L{x2} {y2}" stroke="{color}" stroke-width="2.5" marker-end="url(#a)"/>')


def step(y, n, title, sub):
    out.append(f'<circle cx="46" cy="{y - 8}" r="17" fill="{INK}"/>')
    text(46, y - 1, n, 20, "#fff", 700, "middle")
    text(76, y, title, 25, INK, 700)
    text(76, y + 29, sub, 20, SOFT)


def save(name, w, h):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="Inter, Arial, sans-serif"><defs><marker id="a" viewBox="0 0 10 10" refX="8" refY="5" '
           f'markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="{SOFT}"/></marker></defs><rect width="{w}" height="{h}" fill="#fff"/>{"".join(out)}</svg>')
    out.clear()
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
        page = b.new_page(viewport=dict(width=w, height=h), device_scale_factor=2)
        page.set_content(f'<body style="margin:0">{svg}</body>')
        page.screenshot(path=str(HERE / name))
        b.close()


def model():
    # 1. input
    step(44, 1, "Look at the last 10 seconds", "100 snapshots, one every 0.1 s, 45 numbers in each")
    x0, y0, cw = 170, 96, 5.2
    groups = [("10 sell levels", 10, "price, size"), ("10 buy levels", 10, "price, size"), ("trades", 5, "both markets")]
    y = y0
    for name, rows, sub in groups:
        rh = 7 if rows == 10 else 9
        for r in range(rows):
            v = random.random()
            for c in range(100):
                if random.random() < (0.05 if rows == 10 else 0.6):
                    v = random.random() ** 1.5
                out.append(f'<rect x="{x0 + c * cw:.1f}" y="{y + r * rh}" width="{cw + .3:.1f}" height="{rh + .3}" fill="{BLUE}" fill-opacity="{0.1 + 0.85 * v:.2f}"/>')
        h = rows * rh
        text(158, y + h / 2 - 1, name, 18, INK, 600, "end")
        text(158, y + h / 2 + 19, sub, 16, SOFT, 400, "end")
        y += h + 8
    text(x0, y + 16, "10 s ago", 17, SOFT)
    text(x0 + 520, y + 16, "now", 17, SOFT, 400, "end")

    # 2. tokens
    out.append('<g transform="translate(0,30)">')
    step(340, 2, "Turn each snapshot into a token", "Every token is a list of 128 learned numbers, plus its place in time")
    ty, xs = 392, [40 + 50 * k for k in range(10)]
    for k, x in enumerate(xs):
        if k == 5:
            text(x + 20, ty + 28, "...", 26, SOFT, 700, "middle")
            continue
        box(x, ty, 40, 40, PALE, BLUE, 8)
    text(40, ty + 64, "100 snapshot tokens", 18, SOFT)
    box(580, ty, 110, 40, CREAM, ORANGE, 8, 2.5)
    text(635, ty + 27, "context", 19, INK, 700, "middle")
    text(690, ty + 64, "1 token: price, time left,", 17, SOFT, 400, "end")
    text(690, ty + 85, "Bitcoin vs the price to beat", 17, SOFT, 400, "end")

    # 3. transformer
    step(526, 3, "Let the tokens look at each other, 6 times", "Attention finds which past moments matter for this one")
    box(30, 574, 660, 250, "#fafaf8", LINE, 14)
    text(50, 606, "One of the 6 layers", 19, INK, 700)
    ay, by = 634, 742
    weight = [.1, .15, .12, .5, .2, 0, .25, .9, .4, 1]
    for k, x in enumerate(xs):
        if k == 5:
            text(x + 34, ay + 21, "...", 24, SOFT, 700, "middle")
            continue
        out.append(f'<path d="M{x + 34} {ay + 28}C{x + 34} {by - 20},{max(480, x + 40)} {by - 10},560 {by}" stroke="{ORANGE}" stroke-width="{1 + 5 * weight[k]:.1f}" stroke-opacity="{.25 + .65 * weight[k]:.2f}" fill="none"/>')
        box(x + 20, ay, 28, 28, PALE, BLUE, 6)
    box(560, by - 20, 110, 40, CREAM, ORANGE, 8, 2.5)
    text(615, by + 7, "context", 19, INK, 700, "middle")
    text(50, 762, "Attention: 8 heads, thicker = more weight", 18, INK, 600)
    text(50, 786, "(weights drawn here are illustrative)", 16, SOFT)
    text(50, 810, "then a small 512-unit network for each token", 18, INK, 600)

    # 4. output
    step(876, 4, "Read the answer off the context token", "Nine probabilities: fall, flat or rise, over three horizons")
    text(330, 940, "fall", 18, SOFT, 600, "middle"); text(450, 940, "flat", 18, SOFT, 600, "middle"); text(570, 940, "rise", 18, SOFT, 600, "middle")
    for r, (t, cents) in enumerate((("10 seconds", "5c"), ("30 seconds", "10c"), ("60 seconds", "15c"))):
        yy = 952 + r * 46
        main = r == 1
        text(255, yy + 26, f"{t}, over {cents}", 19, INK, 700 if main else 400, "end")
        for c in range(3):
            hot = main and c != 1
            box(275 + 120 * c, yy, 110, 38, CREAM if hot else "#fff", ORANGE if hot else LINE, 8, 2.5 if hot else 1.5)
    box(30, 1106, 660, 82, INK, INK, 14)
    text(360, 1141, "signal = chance of a rise − chance of a fall", 24, "#fff", 700, "middle")
    text(360, 1171, "30-second row, averaged over three separately trained copies", 18, "#d9d8d4", 400, "middle")
    out.append("</g>")
    save("model.png", 720, 1240)


def compare():
    text(180, 44, "DeepLOB (2018)", 25, INK, 700, "middle"); text(540, 44, "LOBformer", 25, INK, 700, "middle")
    left = [("Order book, last 100 updates", "40 numbers each", "#fff"), ("Convolutions", "blend neighbouring price levels", PALE), ("Inception block", "patterns of several lengths", PALE),
            ("LSTM", "reads the past in order,", PALE), ("Fall / flat / rise", "of the next price move", "#fff")]
    right = [("Order book + trades, 10 s", "45 numbers each, plus context", "#fff"), ("Linear embedding", "whole snapshot to one token", CREAM), ("Position", "tells the model when it was", CREAM),
             ("6 transformer layers", "every moment sees every other,", CREAM), ("Fall / flat / rise", "three horizons at once", "#fff")]
    for x, rows, edge in ((20, left, BLUE), (380, right, ORANGE)):
        y = 66
        for k, (a, b, fill) in enumerate(rows):
            h = 104 if k == 3 else 78
            box(x, y, 320, h, fill, LINE if fill == "#fff" else edge, 12, 1.5 if fill == "#fff" else 2)
            text(x + 160, y + 33, a, 21, INK, 700, "middle")
            text(x + 160, y + 60, b, 19, SOFT, 400, "middle")
            if k == 3:
                text(x + 160, y + 84, "one step at a time" if x == 20 else "directly, in parallel", 19, SOFT, 400, "middle")
            if k < 4:
                arrow(x + 160, y + h + 2, x + 160, y + h + 21)
            y += h + 24
    save("deeplob_vs_transformer.png", 720, 600)


if __name__ == "__main__":
    model()
    compare()
