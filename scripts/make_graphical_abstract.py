#!/usr/bin/env python3
"""
make_graphical_abstract.py — submission graphical abstract for NeuroGen4D_TMI.
A single self-contained visual narrative (promise -> catch -> decisive test -> verdict).
Every number matches the paper. Okabe-Ito palette; vector PDF (+ high-res PNG).
Standalone submission asset (not embedded in the manuscript PDF).
"""
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse, Rectangle

OUT = Path("/DATA/NeuroGen-4D-Starter/NeuroGen_4D/audit/figures"); OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GREEN, VERM, GRAY, DARK = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#8a8a8a", "#1f2a33"
def tint(hexc, a):
    h = hexc.lstrip("#"); r, g, b = (int(h[i:i+2], 16) for i in (0, 2, 4))
    return "#%02x%02x%02x" % tuple(int(c + (255 - c) * (1 - a)) for c in (r, g, b))
plt.rcParams.update({"font.size": 8.5, "savefig.facecolor": "white", "figure.facecolor": "white", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(9.4, 5.9)); ax.set_xlim(0, 12); ax.set_ylim(0, 9); ax.axis("off")

def rbox(x, y, w, h, fc, ec, lw=1.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.10",
                                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2))
def arrow(x0, y0, x1, y1, c=DARK, lw=2.2, ms=15):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c, zorder=3))
def brain(cx, cy, s=1.0):
    ax.add_patch(Ellipse((cx, cy), 1.45*s, 1.0*s, facecolor=tint(GRAY, .4), edgecolor=DARK, lw=1.0, zorder=4))
    for dy in (-.22, 0, .22):
        xx = np.linspace(cx-.5*s, cx+.5*s, 30); ax.plot(xx, cy+dy*s+0.045*s*np.sin(xx*7), color=DARK, lw=.55, zorder=5)
def graphicon(cx, cy, s=1.0):
    rng = np.random.default_rng(2); P = rng.uniform(-.5, .5, (6, 2))*s + [cx, cy]
    for i in range(6):
        for j in range(i+1, 6):
            if np.linalg.norm(P[i]-P[j]) < .62*s: ax.plot([P[i,0],P[j,0]],[P[i,1],P[j,1]], color=BLUE, lw=.8, zorder=4)
    ax.scatter(P[:,0], P[:,1], s=38, color=BLUE, edgecolor="white", lw=.6, zorder=5)

# ---------- top banner ----------
rbox(0.2, 8.1, 11.6, 0.8, tint(BLUE, .12), BLUE, 1.6)
ax.text(6, 8.5, "Can a fetal MRI reveal the developing cortex's molecular state?",
        ha="center", va="center", fontsize=13, fontweight="bold", color=DARK)

# ---------- ACT 1 ----------
rbox(0.2, 2.65, 3.7, 5.05, tint(GREEN, .07), GREEN, 1.3)
ax.text(2.05, 7.4, "(1)  The promise", ha="center", fontsize=10.5, fontweight="bold", color=DARK)
brain(1.05, 6.35, .8); ax.text(2.95, 6.35, "fetal MRI\n115 ROIs", ha="center", va="center", fontsize=7.8)
arrow(2.05, 5.8, 2.05, 5.4)
graphicon(1.05, 4.75, .8); ax.text(2.95, 4.75, "ST-GAT\nmodel", ha="center", va="center", fontsize=7.8)
arrow(2.05, 4.15, 2.05, 3.78)
ax.text(2.05, 3.55, "predicts 28 gene modules", ha="center", fontsize=7.6)
ax.text(2.05, 3.12, r"$R = 0.833$", ha="center", fontsize=13, color=GREEN, fontweight="bold")
ax.text(2.05, 2.82, "looks predictive", ha="center", fontsize=7.6, color=GREEN, style="italic")

# ---------- ACT 2 ----------
rbox(4.15, 2.65, 3.7, 5.05, tint(VERM, .07), VERM, 1.3)
ax.text(6.0, 7.4, "(2)  The hidden catch", ha="center", fontsize=10.5, fontweight="bold", color=DARK)
bx, by, bw = 5.15, 4.95, 0.66
for i, (lab, v, c) in enumerate([("ST-GAT", 0.808, BLUE), ("no-image\nbaseline", 0.879, ORANGE)]):
    ax.add_patch(Rectangle((bx + i*1.45, by), bw, v*1.7, facecolor=c, edgecolor="none", zorder=4))
    ax.text(bx + i*1.45 + bw/2, by + v*1.7 + 0.12, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.text(bx + i*1.45 + bw/2, by - 0.18, lab, ha="center", va="top", fontsize=7.0)
ax.annotate("", xy=(bx+1.45+bw/2, by+0.879*1.7), xytext=(bx+bw/2, by+0.808*1.7),
            arrowprops=dict(arrowstyle="-|>", color=VERM, lw=1.7), zorder=6)
ax.text(6.0, 3.55, "a baseline using NO image wins", ha="center", fontsize=7.4, style="italic")
ax.text(6.0, 3.12, r"$\Delta = -0.072$", ha="center", fontsize=13, color=VERM, fontweight="bold")
ax.text(6.0, 2.82, r"spatial null $\approx 0$", ha="center", fontsize=7.6, color=VERM, style="italic")

# ---------- ACT 3 ----------
rbox(8.1, 2.65, 3.7, 5.05, tint(BLUE, .06), BLUE, 1.3)
ax.text(9.95, 7.4, "(3)  The decisive test", ha="center", fontsize=10.5, fontweight="bold", color=DARK)
ax.text(9.95, 6.75, "register 3-D Nissl\ncytoarchitecture (DHARANI)\ninto fetal MRI space",
        ha="center", va="center", fontsize=7.6)
ax.add_patch(Rectangle((8.95, 4.55), 0.55, 0.03, facecolor=GRAY, edgecolor="none", zorder=4))
ax.add_patch(Rectangle((10.35, 4.55), 0.55, 0.83*1.1, facecolor=GREEN, edgecolor="none", zorder=4))
ax.text(9.22, 4.40, "bulk\n0.00", ha="center", va="top", fontsize=6.6)
ax.text(10.62, 4.55+0.83*1.1+0.12, "0.83", ha="center", fontsize=7.4, fontweight="bold")
ax.text(10.62, 4.40, "cytoarch.", ha="center", va="top", fontsize=6.6)
ax.text(9.95, 3.5, "within-structure signal is real", ha="center", fontsize=7.4, style="italic")
ax.text(9.95, 3.08, r"yet $\Delta = -0.073$", ha="center", fontsize=11.5, color=VERM, fontweight="bold")
ax.text(9.95, 2.80, r"($p = 0.34$, NS)", ha="center", fontsize=7.6, color=VERM, style="italic")

arrow(3.95, 5.1, 4.12, 5.1, lw=2.6, ms=18); arrow(7.9, 5.1, 8.07, 5.1, lw=2.6, ms=18)

# ---------- verdict banner ----------
rbox(0.2, 0.3, 11.6, 2.0, DARK, DARK, 0)
ax.text(6, 1.6, "Fetal MRI encodes WHICH region a voxel is—not WHAT it expresses.",
        ha="center", va="center", fontsize=12, fontweight="bold", color="white")
ax.text(6, 0.78, "Apparent radiogenomic accuracy is a re-measurement of the atlas. We release a leakage-free "
        "benchmark and\nquantify the paired data ($\\sim$40 specimens) needed to change the answer.",
        ha="center", va="center", fontsize=8.6, color="#dfe6ea", linespacing=1.4)

fig.savefig(OUT / "fig_graphical_abstract.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig_graphical_abstract.png", bbox_inches="tight", dpi=400)
print("saved", OUT / "fig_graphical_abstract.pdf")
