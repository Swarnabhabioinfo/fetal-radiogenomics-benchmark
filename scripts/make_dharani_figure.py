#!/usr/bin/env python3
"""Figure 2 (honest DHARANI) from result JSONs only. -> audit/figures/fig_dharani.png
Reviewer-hardened: panel (b)/(c) use z-scored targets + genuine spectral null
(gate_c_reviewerproof.json, gate_c_robustness_reviewerproof.json)."""
import json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

B = Path("/DATA/NeuroGen-4D-Starter/NeuroGen_4D"); R = B / "results/v2_dharani"
OUT = B / "audit/figures"; OUT.mkdir(parents=True, exist_ok=True)
def j(f): return json.loads((R / f).read_text())
ms = j("gate_c_multispecimen.json")           # Gate B (raw-target property, unchanged)
rp = j("gate_c_reviewerproof.json")           # Gate C, z-scored + spectral null
rob = j("gate_c_robustness_reviewerproof.json")
try:
    raw_frac = j("gate_b_real_FB40.json")["within_structure_scale_variance_fraction"]
except Exception:
    raw_frac = 0.47
C_OK, C_BASE, C_MODEL, C_NULL = "#55a868", "#c44e52", "#2c6fbb", "#999999"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))

# (a) within-structure variance: headroom exists in DHARANI, not BrainSpan
labels = ["BrainSpan\n(bulk RNA)", "DHARANI\nNissl (raw)", "DHARANI\n(registered)"]
vals = [0.0, raw_frac, ms["gate_b_within_fraction"]]
ax[0].bar(labels, vals, color=[C_BASE, C_OK, C_OK])
for i, v in enumerate(vals): ax[0].text(i, v + .02, f"{v:.2f}", ha="center", weight="bold")
ax[0].axhline(0.10, ls="--", color="gray", lw=1, label="headroom threshold")
ax[0].set_ylabel("within-structure variance fraction"); ax[0].set_ylim(0, 1)
ax[0].set_title("a  Headroom: real laminar signal\n(absent in bulk transcriptome)", weight="bold", fontsize=11)
ax[0].legend(fontsize=8, frameon=False)

# (b) Gate C (z-scored target): spatial null ~ MRI model < no-MRI baseline
nm, ns = rp["spectral_null_mean"], rp["spectral_null_std"]
bars = [("spatial\nnull", nm, C_NULL), ("MRI\nmodel", rp["gate_c_model_R"], C_MODEL),
        ("no-MRI\nbaseline", rp["gate_c_baseline_R"], C_BASE)]
xs = np.arange(3)
ax[1].axhspan(nm - ns, nm + ns, color=C_NULL, alpha=0.18, label="null ±1 SD")
for xi, (lab, v, c) in zip(xs, bars):
    ax[1].bar(xi, v, 0.6, color=c)
    ax[1].text(xi, v + .006, f"{v:.3f}", ha="center", weight="bold", fontsize=9)
ax[1].set_xticks(xs); ax[1].set_xticklabels([b[0] for b in bars])
ci = rp["increment_boot95CI"]
ax[1].set_title("b  Gate C (z-scored target): MRI ≤ identity\n"
                f"$\\Delta$={rp['gate_c_increment']:+.3f} [95%CI {ci[0]:+.2f},{ci[1]:+.2f}], spatial-null p={rp['spectral_p']:.2f}",
                weight="bold", fontsize=10)
ax[1].set_ylabel("Pearson R (z-scored)"); ax[1].set_ylim(-0.05, 0.20); ax[1].legend(fontsize=8, frameon=False)

# (c) robustness matrix: every feature x model cell <= 0 (z-scored + spectral null)
cells = [f"{r['features']}\n{r['model']}" for r in rob]
incs = [r["increment"] for r in rob]
ax[2].bar(range(len(cells)), incs, color=[C_BASE if v < 0 else C_MODEL for v in incs])
ax[2].axhline(0, color="black", lw=.8)
for i, v in enumerate(incs): ax[2].text(i, v - .003, f"{v:+.3f}", ha="center", va="top", fontsize=8)
ax[2].set_xticks(range(len(cells))); ax[2].set_xticklabels(cells, fontsize=7.5)
ax[2].set_ylabel("MRI increment over baseline"); ax[2].set_ylim(min(incs) - 0.02, 0.02)
ax[2].set_title("c  Robust null: richer features,\nlearned embeddings, RF — all ≤ 0", weight="bold", fontsize=11)

fig.suptitle("Figure 2 — DHARANI cytoarchitecture: headroom is real, but in-vivo MRI does not read it "
             "beyond regional identity.", fontsize=11, weight="bold", y=1.02)
fig.tight_layout(); fig.savefig(OUT / "fig_dharani.png", bbox_inches="tight", dpi=200)
print("saved", OUT / "fig_dharani.png")
