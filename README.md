# Fetal Imaging-Transcriptomics: A Leakage-Free Benchmark

Code, frozen model, and results for the paper **"Anatomical Identity Confounds Radiogenomic
Inference from Fetal Brain MRI: A Leakage-Free Benchmark with Spatial Nulls and Cross-Modal
Cytoarchitectural Validation"** (IEEE Transactions on Medical Imaging, under review).

> **What this is — and is not.** This is a *benchmark / evaluation framework*, not a molecular
> predictor. The central result of the paper is that, under proper controls, first-order fetal MRI
> encodes **regional identity, not sub-regional molecular state**: a no-imaging anatomical-identity
> baseline (R=0.879) beats the model (0.808), the genuine spatial null is ≈0, and the model collapses
> on an independent cohort (ρ=−0.157, p=0.42). **The model's outputs are not validated molecular
> predictions and must not be used clinically or scientifically as such.** The interactive demo exists
> to *demonstrate this finding*, by showing the model and the no-imaging baseline side by side.

## Reproduce the headline results
```bash
pip install -r requirements.txt
# Leakage-free CV: ST-GAT vs. no-imaging baseline vs. graph-spectral null  (Table I, Fig. 2)
python scripts/rigorous_evaluation.py --epochs 150 --n-perm 1000
# Cross-modal DHARANI Gate B/C  (Tables II-III, Fig. 3)
python scripts/v2_gate_c_reviewerproof.py
# Regenerate all figures from the result files only
python scripts/make_submission_figures.py && python scripts/make_arch_figure.py
```
Every number in the paper is in `results/` (machine-readable) and `CORRECTED_RESULTS.md` (provenance).

## What is included (and deliberately not)
**Included** (a few MB): the evaluation framework and cross-modal pipeline (`scripts/`), the frozen
representative model (`models/spatiotemporal_gat_best_fold.pth`), all result files (`results/`,
`data/derived/analysis_tables/`), the atlas ROI labels, the figure generators, and the demo (`app.py`).

**Not included** (point to public sources instead): the raw/augmented fetal MRI volumes and warped
atlases (hundreds of GB). The molecular and imaging references are public —
[BrainSpan](https://www.brainspan.org/), the [Gholipour fetal atlas](http://crl.med.harvard.edu/),
and the [DHARANI atlas](https://registry.opendata.aws/dharani-brain-dataset/).

## Interactive demo (Hugging Face Spaces)
`app.py` (Gradio) loads precomputed assets (`demo_assets.npz`, `models/model_state.pt`) and runs instantly
on free CPU. Pick a fetal-brain sample; it runs the frozen ST-GAT **and** the no-imaging anatomical-identity
baseline and reports how well each predicts the molecular reference. Across the bundled samples the baseline
**matches or beats** the model (e.g., model R 0.66–0.92 vs. baseline 0.86–0.95) — the paper's finding, live.
A permutation-importance panel shows the model leans on first-order intensity (i.e., regional anatomy).
Rebuild assets with `python scripts/make_demo_assets.py` (requires the full reference data).

## Licensing and attribution
- **Code** (all `*.py`, the figure generators, the demo) and the authors' own outputs (result files,
  model checkpoints, figures): **MIT License** (see `LICENSE`).
- **Bundled reference-derived data** stay under their source licenses and are included for
  **non-commercial research reproducibility** only, with attribution:
  - `atlas/` ROI labels are derived from the **Gholipour CRL fetal brain atlas** — **CC-BY-4.0**;
    cite Gholipour *et al.*, *Sci. Rep.* 7:476 (2017).
  - the radiomics (`master_radiomics_roi.csv`) and the molecular targets embedded in `demo_assets.npz`
    are derived from **BrainSpan** (Allen Institute), used under the Allen Institute Terms of Use for
    **research / non-commercial** purposes with citation; **commercial use requires Allen Institute
    permission.** Cite Miller *et al.*, *Nature* 508:199 (2014).
  - the **DHARANI** atlas (referenced, not redistributed here) is CC-BY-4.0; cite Verma *et al.*,
    *J. Comp. Neurol.* 533(2):e70006 (2025).

Please cite the paper and these sources when you use this repository.
