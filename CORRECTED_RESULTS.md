# NeuroGen-4D — Manuscript claims vs. repository reality

Every "reality" cell is computed from a named file in this repo. Reproduce with
`scripts/rigorous_evaluation.py` (re-run rows) or the one-liners noted below.

## A. Numbers that can be checked **without** retraining (from committed result files)

| Quantity | Manuscript | Repository reality | Source file |
|---|---|---|---|
| Headline LOSO R | 0.833 ± 0.080 | 0.833 ± 0.080 *(but see leakage F1/F4)* | `loso_validation_results_v3.csv` |
| LOSO per-PCW (the "developmental gradient") | **0.720 → 0.878 → 0.895** (monotone, R²=0.98) | **0.844 / 0.821 / 0.835** (flat); per-fold is **bimodal** (low cluster n=18 μ=0.719, high cluster n=38 μ=0.887, gap 0.112) cutting across all PCWs | `loso_validation_results_v3.csv` |
| Moran spectral null R | 0.614 ± 0.003 (neuromaps, N=1000) | **= LOPO-hold-19 = 0.6139** (copied); code = `torch.randperm`, N=10 | `train_spatial_gat_permutation.py:75,309`; `loso_validation_results_v3.csv` |
| Per-module spatial R (comparable to per-gene benchmarks) | implied ≈0.83 | **mean 0.558**, median 0.497 (n=28) | `radiogenomics_v2_eval/per_module_pearson_r.csv` |
| Scanner ΔR | < 0.010 | committed Fig 2 shows **ΔR = 0.198 "n.s."**; real-eval 3T 0.876 / 7T 0.872 | `figures_pub/fig2_nature.png`; `scanner_stratified_r.csv` |
| Ablation (Ridge/MLP/GCN/GAT) | 0.412 / 0.582 / 0.743 / 0.833 | **hardcoded literals**; real ablation = silhouette scores, all identical (−0.089) | `gen_fig6_nature.py:21`; `results/ablation/ablation_results.csv` |
| Figure 2 data | "LOSO performance" | `rng.normal(0.833, 0.040, 56)` etc. — **synthetic** | `gen_fig2_nature.py:21-23,35` |
| External validation | "no external cohort exists" | cohort exists; model **collapsed** (28/28 modules const, std=0); cross-cohort **ρ=−0.157, p=0.42** | `external_validation_metrics.csv`; `data/raw/external_validation_cohort/` |
| Sample size | "56 donors / 56 fetal brains" | 56 volumes = 3 aug × modalities × scanners from **6 acquisitions** of template brains | `master_radiomics_roi.csv`; `train_spatial_gnn_loso.py` docstring |
| Target resolution | "28 modules × 115 ROIs" | 115 ROIs → **15 distinct target vectors**; most fetal zones → DFC | `retrain_gat_verified.py:63-132` |

## B. Honest re-evaluation (paper's own architecture, leakage-free) — FULL 150-epoch run

Source: `results/rigorous_eval/honest_metrics.json` (epochs=150, n_perm=1000, seed-controlled).

| Evaluation | Honest R | Manuscript equivalent | Reproduces? |
|---|---|---|---|
| [A] Per-volume LOSO (fold-wise scaling) | **0.833 ± 0.080** | 0.833 | ✅ yes |
| [A] real per-PCW | **0.718 / 0.878 / 0.896** | 0.720 / 0.878 / 0.895 | ✅ **yes** (gradient is real) |
| [B] Leave-One-Acquisition-Out (honest) | **0.808 ± 0.100** | — (no equivalent) | — |
| [C] Leave-One-PCW-Out | **0.774 ± 0.111** | 0.773 | ✅ yes |
| [C] per-PCW LOPO | **0.615 / 0.858 / 0.840** | 0.614 / 0.858 / 0.849 | ✅ yes |
| [D] **Structure-only baseline (NO MRI)** | **0.879 (LOAO) / 0.805 (LOPO)** | — (the key control) | — |
| [D] **MRI value-added (model − baseline, LOAO)** | **−0.072** | implied large positive | ❌ **negative** |
| [E] Genuine Moran spectral null | **0.004 ± 0.106**, p<0.001 | 0.614 ± 0.003 | ❌ value fabricated |

### What this means (the corrected, fair reading)

1. **The cross-validation point estimates are real.** LOSO 0.833, LOPO 0.773, and the
   monotone per-PCW gradient all reproduce under a clean, leakage-free, seed-controlled
   run. (The committed `loso_validation_results_v3.csv` happened to be a seed-unlucky run
   whose per-PCW means looked flat — that mismatch is a reproducibility/seed-stability
   problem, **not** evidence the table was invented. I withdraw the "manufactured gradient"
   characterization.)

2. **But the headline scientific claim is still invalid**, because the decisive control [D]
   shows a **no-imaging predictor (0.879) beats the full model (0.808)**. Holding out the
   entire physical acquisition (LOAO) barely dents performance (0.833→0.808), so the score
   is carried by **target collapse to 15 structures**, not by MRI radiomics and not mainly
   by augmentation leakage. "NeuroGen-4D predicts the transcriptome from MRI" is not
   supported: it predicts *regional identity*, which the targets encode directly.

3. **The supporting evidence remains compromised independent of the point estimates:** the
   Moran null value (0.614) and its variance-partition are fabricated (real null ≈ 0); the
   figures are synthetic/inconsistent; the ablation is hardcoded; and the external-validation
   collapse (ρ=−0.157) is omitted.

**Net:** this is not "the numbers are fake." It is "the numbers are real but measure the wrong
thing, and the narrative + figures + null + ablation oversell them." The honest paper is a
rigorous **negative/methodological** result.

## C. How to reproduce
```bash
PY=/home/swarnabha/miniconda3/envs/neurogen4d/bin/python
# Static checks
$PY -c "import pandas as pd;d=pd.read_csv('data/derived/analysis_tables/loso_validation_results_v3.csv');print(d.groupby('pcw').loso_r.agg(['mean','std','count']))"
$PY -c "import pandas as pd;print(pd.read_csv('results/radiogenomics_v2_eval/per_module_pearson_r.csv').pearson_r.describe())"
cat data/derived/analysis_tables/external_validation_metrics.csv
# Full honest re-run (~45 min, CPU)
$PY scripts/rigorous_evaluation.py --epochs 150 --null-epochs 250 --n-perm 1000
```
