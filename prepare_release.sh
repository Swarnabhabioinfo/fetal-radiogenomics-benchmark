#!/usr/bin/env bash
# Assemble a CLEAN, minimal public release (a few MB) from the working tree.
# Copies ONLY the files the paper needs — NO 816 GB of raw data, NO internal/audit material.
set -euo pipefail
ROOT="/DATA/NeuroGen-4D-Starter/NeuroGen_4D"
REL="$ROOT/release"
mkdir -p "$REL"/{scripts,models,atlas,figures} \
         "$REL"/results/{rigorous_eval,v2_dharani,radiogenomics_v2_eval} \
         "$REL"/data/derived/analysis_tables

# --- code: evaluation framework + cross-modal pipeline + figure generators + radiomics ---
for f in rigorous_evaluation.py v2_register_dharani.py v2_gate_c_route2.py v2_gate_c_multispecimen.py \
         v2_gate_c_enhanced.py v2_gate_c_reviewerproof.py make_submission_figures.py make_arch_figure.py \
         make_dharani_figure.py make_graphical_abstract.py make_demo_assets.py stageA_radiomics_extractor.py; do
  cp "$ROOT/scripts/$f" "$REL/scripts/" 2>/dev/null || echo "  (skip scripts/$f)"
done

# --- frozen representative model (the ST-GAT we benchmark) ---
cp "$ROOT/models/spatiotemporal_gat_best_fold.pth" "$REL/models/" 2>/dev/null || echo "  (skip checkpoint — export from rigorous_evaluation.py)"

# --- small result files: every number in the paper ---
cp "$ROOT/results/rigorous_eval/honest_metrics.json" "$REL/results/rigorous_eval/" 2>/dev/null || true
cp "$ROOT"/results/v2_dharani/gate_c_{reviewerproof,robustness_reviewerproof,multispecimen,enhanced_affine}.json "$REL/results/v2_dharani/" 2>/dev/null || true
cp "$ROOT/results/radiogenomics_v2_eval/per_module_pearson_r.csv" "$REL/results/radiogenomics_v2_eval/" 2>/dev/null || true
cp "$ROOT/data/derived/analysis_tables/external_validation_metrics.csv" "$REL/data/derived/analysis_tables/" 2>/dev/null || true
cp "$ROOT/data/derived/analysis_tables/master_radiomics_roi.csv" "$REL/data/derived/analysis_tables/" 2>/dev/null || true
cp "$ROOT/audit/CORRECTED_RESULTS.md" "$REL/" 2>/dev/null || true

# --- atlas ROI labels (small; needed for the graph) + paper figures ---
cp "$ROOT/atlas/golipour_roi_21pcw_template256.nii.gz" "$REL/atlas/" 2>/dev/null || echo "  (skip atlas labels)"
cp "$ROOT"/audit/figures/{fig_architecture,fig1_cv,fig2_dharani,fig_graphical_abstract}.pdf "$REL/figures/" 2>/dev/null || true

# --- demo assets (pre-generated; app runs instantly on free CPU) ---
[ -f "$REL/demo_assets.npz" ] && [ -f "$REL/models/model_state.pt" ] \
  && echo "  demo_assets.npz + models/model_state.pt present" \
  || echo "  (run: python scripts/make_demo_assets.py  to (re)build demo assets)"

echo "Release assembled at: $REL"
du -sh "$REL"
echo "Next:  cd $REL && git init && git add . && git commit -m 'Public benchmark release' && git push"
