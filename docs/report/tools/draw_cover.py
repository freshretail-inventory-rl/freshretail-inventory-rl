"""Draw the cover illustration: docs/report/cover_inventory.svg.

Isometric 2-level rack with boxes beside 4 falling cost bars; the last (orange) bar is the lower cost of the
learned ordering policy. Flat faces in the deck palette, outlined in ink. Run from the repository root:
    python docs/report/tools/draw_cover.py
"""
import math
from pathlib import Path

C, S = math.cos(math.pi / 6), 0.5
INK = "#111111"
out = []

def P(x, y, z):
    return ((x - y) * C, (x + y) * S - z)

def poly(pts, fill):
    out.append((pts, fill))

def box(x, y, z, w, d, h, top, left, right):
    """Visible faces: right (+X), left (+Y), top (+Z)."""
    X, Y, Z = x + w, y + d, z + h
    poly([(X, y, z), (X, Y, z), (X, Y, Z), (X, y, Z)], right)
    poly([(x, Y, z), (X, Y, z), (X, Y, Z), (x, Y, Z)], left)
    poly([(x, y, Z), (X, y, Z), (X, Y, Z), (x, Y, Z)], top)

G = dict(box=("#d9d9d4", "#c9c9c3", "#9a9a94"),
         post=("#c9c9c3", "#9a9a94", "#5f5f5a"),
         deck=("#f0f0ec", "#d9d9d4", "#c9c9c3"),
         bar=("#ffffff", "#f0f0ec", "#d9d9d4"),
         org=("#f0915f", "#e2531c", "#b9431a"))

# --- rack: footprint W x D, decks at z, posts t x t inside corners ---
W, D, t, th = 150, 62, 6, 6
decks = [8, 86, 164]
corner = {"back": (0, 0), "right": (W - t, 0), "left": (0, D - t), "front": (W - t, D - t)}

def posts(names, z0, z1):
    for n in names:
        px, py = corner[n]
        box(px, py, z0, t, t, z1 - z0, *G["post"])

# feet below the bottom deck
posts(["back"], 0, decks[0]); posts(["right", "left", "front"], 0, decks[0])
shelf_boxes = {
    0: [(14, 14, 40, 34, 34), (62, 14, 40, 34, 42), (110, 14, 28, 34, 26)],
    1: [(14, 14, 50, 34, 30), (74, 14, 30, 34, 40)],
}
for i in range(len(decks)):
    zb = decks[i]
    box(0, 0, zb, W, D, th, *G["deck"])
    if i == len(decks) - 1:
        break
    zt = zb + th
    posts(["back"], zt, decks[i + 1])
    for bx, by, bw, bd, bh in sorted(shelf_boxes[i], key=lambda b: b[0] + b[1]):
        box(bx, by, zt, bw, bd, bh, *G["box"])
    posts(["right", "left", "front"], zt, decks[i + 1])

# --- bar chart: 4 bars along X stepping down, last orange ---
bx0, bw, gap, by, bd = 214, 34, 12, 14, 34
for k, h in enumerate([150, 112, 80, 46]):
    box(bx0 + k * (bw + gap), by, 0, bw, bd, h, *G["org" if k == 3 else "bar"])

# --- fit to 600x600, ~500px span ---
xs = [P(*p)[0] for pts, _ in out for p in pts]
ys = [P(*p)[1] for pts, _ in out for p in pts]
sc = 500 / max(max(xs) - min(xs), max(ys) - min(ys))
ox = 300 - sc * (max(xs) + min(xs)) / 2
oy = 300 - sc * (max(ys) + min(ys)) / 2

def fmt(p):
    u, v = P(*p)
    return f"{ox + sc * u:.2f},{oy + sc * v:.2f}"

body = []
for pts, fill in out:
    s = " ".join(fmt(p) for p in pts)
    body.append(f'<polygon points="{s}" fill="{fill}"/>')

svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 600" role="img" '
       'aria-label="상자를 쌓은 2단 선반과 낮아지는 막대 그래프, 마지막 막대는 주황색">\n'
       f'<g stroke="{INK}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round">\n'
       + "\n".join(body) + "\n</g>\n</svg>\n")
path = Path(__file__).resolve().parents[1] / "cover_inventory.svg"
path.write_text(svg)
print(path, len(out), "shapes")
