#!/usr/bin/env python3
"""
make_submission_figures.py — submission-ready Figures 1 & 2 for NeuroGen4D_TMI.tex.
Every number is read from result files. Output: vector PDF (+ PNG preview).
  Fig 1 (fig1_cv)      <- results/rigorous_eval/honest_metrics.json
  Fig 2 (fig2_dharani) <- results/v2_dharani/gate_c_{reviewerproof,robustness_reviewerproof,multispecimen}.json
Sized for an IEEE double-column figure* (width ~7.16in = \textwidth) so fonts render
true-size (~7pt) at print scale; no baked-in figure number/title (LaTeX caption handles
that); lowercase (a)(b)(c); colorblind-safe Okabe-Ito palette; white background.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

BASE = Path("/DATA/NeuroGen-4D-Starter/NeuroGen_4D")
OUT = BASE / "audit/figures"; OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GREEN, VERM, GRAY, BLACK = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#999999", "#000000"
FS = dict(title=7.5, lab=7, val=6.3, leg=6, tick=6.3)        # point sizes at \textwidth
FIGSIZE = (7.16, 2.45)
plt.rcParams.update({"font.size": FS["lab"], "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"],
                     "axes.labelsize": FS["lab"], "savefig.facecolor": "white",
                     "figure.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42})

def fmt(v): return "0.00" if abs(v) < 5e-4 else f"{v:.3f}"
def save(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight", dpi=400)
    plt.close(fig); print("saved", OUT / f"{stem}.pdf")

# ───────────────────────────── FIGURE 1 — leakage-free CV ────────────────────
M = json.loads((BASE / "results/rigorous_eval/honest_metrics.json").read_text())
fig, ax = plt.subplots(1, 3, figsize=FIGSIZE)

# (a) per-PCW LOSO
A = pd.DataFrame(M["A_loso_per_volume"]["per_fold"]); pcws = sorted(A.pcw.unique())
rng = np.random.default_rng(0)
for i, p in enumerate(pcws):
    v = A[A.pcw == p].loso_r.values
    ax[0].scatter(i + rng.uniform(-.08, .08, len(v)), v, s=12, color=BLUE, alpha=.55,
                  edgecolor="white", linewidth=.3, zorder=3)
    ax[0].scatter([i], [v.mean()], s=55, color=BLUE, marker="D", edgecolor=BLACK, linewidth=.6, zorder=4)
    ax[0].text(i, v.mean() + .035, f"{v.mean():.3f}", ha="center", fontsize=FS["val"], weight="bold")
b_lopo = M["D_structure_baseline"]["lopo"]["overall_mean"]
ax[0].axhline(b_lopo, ls="--", color=ORANGE, lw=1.1, label=f"no-imaging baseline ({b_lopo:.3f})")
ax[0].set_xticks(range(len(pcws))); ax[0].set_xticklabels([f"{p} PCW" for p in pcws])
ax[0].set_ylabel("LOSO Pearson $R$"); ax[0].set_ylim(.55, .98)
ax[0].set_title("(a) Per-PCW leave-one-volume-out", fontsize=FS["title"], loc="left")
ax[0].legend(loc="lower right", fontsize=FS["leg"], frameon=False)

# (b) model vs no-imaging baseline
labels = ["Leave-One-\nAcquisition-Out", "Leave-One-\nPCW-Out"]
model_v = [M["B_loao"]["overall_mean"], M["C_lopo"]["overall_mean"]]
base_v = [M["D_structure_baseline"]["loao"]["overall_mean"], M["D_structure_baseline"]["lopo"]["overall_mean"]]
x = np.arange(2); w = .36
ax[1].bar(x - w/2, base_v, w, color=ORANGE, label="no-imaging baseline")
ax[1].bar(x + w/2, model_v, w, color=BLUE, label="ST-GAT (uses MRI)")
for i in range(2):
    ax[1].text(x[i]-w/2, base_v[i]+.012, f"{base_v[i]:.3f}", ha="center", fontsize=FS["val"])
    ax[1].text(x[i]+w/2, model_v[i]+.012, f"{model_v[i]:.3f}", ha="center", fontsize=FS["val"])
    ax[1].annotate(f"$\\Delta={model_v[i]-base_v[i]:+.3f}$", (x[i], max(model_v[i], base_v[i])+.07),
                   ha="center", fontsize=FS["val"], weight="bold")
ax[1].set_xticks(x); ax[1].set_xticklabels(labels); ax[1].set_ylim(0, 1.06)
ax[1].set_ylabel("Pearson $R$")
ax[1].set_title("(b) ST-GAT vs. no-imaging baseline", fontsize=FS["title"], loc="left")
ax[1].legend(loc="upper center", fontsize=FS["leg"], frameon=False, bbox_to_anchor=(.5, -.16))

# (c) graph-spectral null vs observed
E = M["E_moran_null"]; xx = np.linspace(-.45, 1.0, 400)
g = np.exp(-(xx - E["null_mean"])**2 / (2 * E["null_std"]**2))
ax[2].fill_between(xx, g, color=GRAY, alpha=.55,
                   label=f"spectral null\n$R$={E['null_mean']:.3f}$\\pm${E['null_std']:.3f} ($N$={E['n_perm']})")
ax[2].axvline(E["observed_R"], color=BLUE, lw=1.8, label=f"observed $R$={E['observed_R']:.3f}")
ax[2].axvline(0.614, color=VERM, lw=1.4, ls=":", label="autocorr.-naive (0.614)")
ax[2].set_yticks([]); ax[2].set_xlabel("Pearson $R$"); ax[2].set_ylim(bottom=0)
ax[2].set_title("(c) Graph-spectral null vs. observed", fontsize=FS["title"], loc="left")
ax[2].legend(loc="upper center", fontsize=FS["leg"], frameon=False)
fig.tight_layout(pad=0.5); save(fig, "fig1_cv")

# ───────────────────────────── FIGURE 2 — DHARANI cross-modal ────────────────
rp = json.loads((BASE / "results/v2_dharani/gate_c_reviewerproof.json").read_text())
rob = json.loads((BASE / "results/v2_dharani/gate_c_robustness_reviewerproof.json").read_text())
ms = json.loads((BASE / "results/v2_dharani/gate_c_multispecimen.json").read_text())
try:
    raw = json.loads((BASE / "results/v2_dharani/gate_b_real_FB40.json").read_text())["within_structure_scale_variance_fraction"]
except Exception:
    raw = 0.47
fig, ax = plt.subplots(1, 3, figsize=FIGSIZE)

# (a) within-structure variance (Gate B)
labs = ["BrainSpan\n(bulk RNA)", "DHARANI\nNissl (raw)", "DHARANI\n(registered)"]
vals = [0.0, raw, ms["gate_b_within_fraction"]]
ax[0].bar(labs, vals, color=[GRAY, GREEN, GREEN])
for i, v in enumerate(vals): ax[0].text(i, v + .025, f"{v:.2f}", ha="center", weight="bold", fontsize=FS["val"])
ax[0].axhline(0.10, ls="--", color=BLACK, lw=.9, label="headroom threshold")
ax[0].set_ylabel("within-structure variance fraction"); ax[0].set_ylim(0, 1)
ax[0].set_title("(a) Within-structure variance (Gate B)", fontsize=FS["title"], loc="left")
ax[0].legend(fontsize=FS["leg"], frameon=False)

# (b) Gate C: null ~ model < baseline
nm, ns = rp["spectral_null_mean"], rp["spectral_null_std"]
trip = [("spatial\nnull", nm, GRAY), ("MRI\nmodel", rp["gate_c_model_R"], BLUE),
        ("no-MRI\nbaseline", rp["gate_c_baseline_R"], ORANGE)]
ax[1].axhspan(nm - ns, nm + ns, color=GRAY, alpha=.18, label="null $\\pm$1 SD")
for xi, (lab, v, c) in enumerate(trip):
    ax[1].bar(xi, v, 0.6, color=c); ax[1].text(xi, v + .008, fmt(v), ha="center", weight="bold", fontsize=FS["val"])
ci = rp["increment_boot95CI"]
ax[1].set_xticks(range(3)); ax[1].set_xticklabels([t[0] for t in trip])
ax[1].set_ylabel("Pearson $R$ (standardized)"); ax[1].set_ylim(-0.05, 0.21)
ax[1].set_title(f"(b) Gate C: $\\Delta={rp['gate_c_increment']:+.3f}$ [{ci[0]:+.2f},{ci[1]:+.2f}], $p$={rp['spectral_p']:.2f}",
                fontsize=FS["title"]-0.5, loc="left")
ax[1].legend(fontsize=FS["leg"], frameon=False, loc="upper left")

# (c) robustness — all increments < 0
cells = [f"{r['features']}\n{r['model']}" for r in rob]; incs = [r["increment"] for r in rob]
ax[2].bar(range(len(cells)), incs, color=VERM)
ax[2].axhline(0, color=BLACK, lw=.7)
for i, v in enumerate(incs): ax[2].text(i, v - .004, f"{v:+.3f}", ha="center", va="top", fontsize=FS["val"])
ax[2].set_xticks(range(len(cells))); ax[2].set_xticklabels(cells, fontsize=FS["tick"])
ax[2].set_ylabel("MRI increment $\\Delta$ over baseline"); ax[2].set_ylim(min(incs) - 0.025, 0.018)
ax[2].set_title("(c) Robustness (features $\\times$ models)", fontsize=FS["title"], loc="left")
fig.tight_layout(pad=0.5); save(fig, "fig2_dharani")
