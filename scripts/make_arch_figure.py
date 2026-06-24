#!/usr/bin/env python3
"""
make_arch_figure.py — submission-ready ST-GAT architecture diagram (Fig. 1).
Faithful to scripts/rigorous_evaluation.py (SpatiotemporalGAT / NativeGATLayer /
NeuralODEApprox). Output: vector PDF (+ PNG preview). Okabe-Ito palette, double-column.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path("/DATA/NeuroGen-4D-Starter/NeuroGen_4D/audit/figures"); OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GREEN, GRAY, BLACK = "#0072B2", "#E69F00", "#009E73", "#999999", "#222222"
def tint(hexc, a):  # light tint over white
    h = hexc.lstrip("#"); r, g, b = (int(h[i:i+2], 16) for i in (0, 2, 4))
    r, g, b = (int(c + (255 - c) * (1 - a)) for c in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"

plt.rcParams.update({"font.size": 7, "savefig.facecolor": "white", "figure.facecolor": "white",
                     "pdf.fonttype": 42, "ps.fonttype": 42})
fig, ax = plt.subplots(figsize=(7.16, 4.35)); ax.set_xlim(0, 13); ax.set_ylim(0, 6.4); ax.axis("off")

def box(x, w, title, body, edge, fill, y=4.35, h=1.45, tfs=7.3, bfs=6.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.12",
                                linewidth=1.3, edgecolor=edge, facecolor=fill, zorder=2))
    ax.text(x + w/2, y + h - 0.22, title, ha="center", va="top", fontsize=tfs, fontweight="bold", zorder=3)
    ax.text(x + w/2, y + h - 0.56, body, ha="center", va="top", fontsize=bfs, zorder=3, linespacing=1.35)
    return (x, x + w, y + h/2)

def arrow(x0, x1, y=5.07, label=None, rad=0.0, color=BLACK, ls="-", lw=1.4):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=11,
                                 lw=lw, color=color, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1))
    if label: ax.text((x0 + x1)/2, y + 0.16, label, ha="center", va="bottom", fontsize=6)

# ---- main data-flow spine ----
a = box(0.10, 2.05, "Input", r"$X \in \mathbb{R}^{N\times 11}$" "\n" r"10 radiomics $+$ PCW" "\n"
        r"graph $A$: $k$-NN ($k{=}5$)", GRAY, tint(GRAY, .22))
b = box(2.55, 2.35, "Graph-Attention 1", r"$11 \rightarrow 64$, single head" "\n" r"$\oplus$ Linear proj"
        "\n" r"LayerNorm $\cdot$ Dropout 0.3", BLUE, tint(BLUE, .16))
c = box(5.30, 2.35, "Graph-Attention 2", r"$64 \rightarrow 64$, single head" "\n" r"$\oplus$ identity"
        "\n" r"LayerNorm $\cdot$ Dropout 0.3", BLUE, tint(BLUE, .16))
d = box(8.05, 2.05, "Neural-ODE", r"3 Euler steps" "\n" r"$f{:}\,64{\rightarrow}64$" "\n" r"$\oplus$ identity",
        ORANGE, tint(ORANGE, .18))
e = box(10.45, 1.45, "Readout", r"Linear" "\n" r"$64 \rightarrow 28$", GREEN, tint(GREEN, .18))
f = box(12.05, 0.92, "Output", r"$\hat{Y}$" "\n" r"$N{\times}28$", GRAY, tint(GRAY, .22), tfs=7.0, bfs=6.0)

arrow(a[1], b[0]); arrow(b[1], c[0], label=r"$h_1{:}\,N{\times}64$")
arrow(c[1], d[0], label=r"$h_2{:}\,N{\times}64$"); arrow(d[1], e[0], label=r"$h_3{:}\,N{\times}64$")
arrow(e[1], f[0], label=r"$N{\times}28$")
# residual arcs (above)
for (x0, x1, lab) in [(b[0]+.2, b[1]-.2, "proj $11{\\rightarrow}64$"), (c[0]+.2, c[1]-.2, "identity"),
                      (d[0]+.2, d[1]-.2, "identity")]:
    arrow(x0, x1, y=5.95, rad=-0.45, color=GRAY, ls=(0, (3, 2)), lw=1.0)
    ax.text((x0+x1)/2, 6.18, lab, ha="center", va="bottom", fontsize=5.6, color="#555")
ax.text(6.5, 6.33, "residual connections", ha="center", va="bottom", fontsize=5.6, color="#555", style="italic")

# ---- detail insets ----
def inset(x, w, title, lines, edge):
    ax.add_patch(FancyBboxPatch((x, 0.55), w, 2.95, boxstyle="round,pad=0.02,rounding_size=0.1",
                                linewidth=1.1, edgecolor=edge, facecolor="white", zorder=2))
    ax.text(x + 0.18, 3.30, title, ha="left", va="top", fontsize=7.0, fontweight="bold")
    for i, ln in enumerate(lines):
        ax.text(x + 0.30, 2.80 - i*0.5, ln, ha="left", va="top", fontsize=6.6)

inset(0.10, 6.05, "Single-head graph attention (each layer)", [
    r"$h_i = W x_i$",
    r"$e_{ij} = \mathrm{LeakyReLU}_{0.2}(a^{\top}[\,h_i \, \| \, h_j\,])$",
    r"$\alpha_{ij} = \mathrm{softmax}_{\,j \in \mathcal{N}(i)}(e_{ij})$   (masked by $A$)",
    r"$h_i' = \mathrm{ELU}(\sum_{j \in \mathcal{N}(i)} \alpha_{ij}\, h_j)$"], BLUE)
inset(6.45, 6.45, "Neural-ODE residual block (3 Euler steps)", [
    r"$z^{(0)} = h$",
    r"$z^{(k+1)} = z^{(k)} + \frac{1}{3}\, f(z^{(k)}), \quad k=0,1,2$",
    r"$f(z) = W_2\, \tanh(W_1 z)$",
    r"output $= z^{(3)} + h$   (block residual)"], ORANGE)

# ---- footer hyperparameters ----
ax.text(6.5, 0.18, r"hidden dim $64$ $\cdot$ single attention head $\cdot$ dropout $0.3$ $\cdot$ "
        r"$\approx 26.5$k parameters $\cdot$ masked MSE $\cdot$ Adam (lr $10^{-3}$, wd $10^{-4}$, "
        r"cosine $\rightarrow 10^{-5}$) $\cdot$ grad-clip $1.0$ $\cdot$ $150$ epochs $\cdot$ $N{=}115$ ROIs",
        ha="center", va="bottom", fontsize=5.9, color=BLACK)

fig.savefig(OUT / "fig_architecture.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig_architecture.png", bbox_inches="tight", dpi=400)
print("saved", OUT / "fig_architecture.pdf")
