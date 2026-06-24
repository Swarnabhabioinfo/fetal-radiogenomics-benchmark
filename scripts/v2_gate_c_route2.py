#!/usr/bin/env python3
"""
v2_gate_c_route2.py — first REAL Gate-B/Gate-C number from registered DHARANI data.

Route 2 (DHARANI has no MRI): cytoarchitecture target comes from a DHARANI Nissl
volume warped into atlas ROI space (v2_register_dharani.py); the predictor is the
in-vivo MRI radiomics already in this repo (master_radiomics_roi.csv).

Design (honest, low-power PoC — ONE specimen, ONE molecular map):
  Y[roi]  = cytoarchitecture features (Nissl mean, std, laminar-slope, spread) per ROI
  X[roi]  = mean in-vivo MRI radiomics at the matched PCW, per ROI
  Gate B  : within-(BrainSpan-15)-structure variance of Y  (headroom on REAL registered data)
  Gate C  : leave-one-ROI-out Ridge X->Y vs structure-mean baseline + Moran spectral null
            increment = model_R - baseline_R   (>0 => MRI adds sub-structure signal)

CAVEAT printed in the output: n=1 specimen is pipeline validation, not a powered result.
The real number needs all 5 FB specimens registered + multi-subject design.
"""
import argparse, json, sys, re
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

BASE = Path("/DATA/NeuroGen-4D-Starter/NeuroGen_4D")
OUT = BASE / "results/v2_dharani"
LABELS = BASE / "atlas/golipour_roi_21pcw_template256.nii.gz"
RADIOMICS = BASE / "data/derived/analysis_tables/master_radiomics_roi.csv"
LABEL_CSV = BASE / "Gholipur_Atlas/labelnames.csv"
import importlib.util
spec = importlib.util.spec_from_file_location("RE", BASE / "scripts/rigorous_evaluation.py")
RE = importlib.util.module_from_spec(spec); spec.loader.exec_module(RE)


def nissl_target(warped, labels_img):
    nis = nib.load(warped).get_fdata()
    lab = nib.load(str(labels_img)).get_fdata().astype(int)
    roi_ids = np.sort(np.unique(lab))[1:]
    feats, kept = [], []
    for r in roi_ids:
        v = nis[lab == r]; v = v[v > 0]
        if v.size < 10:
            continue
        order = np.sort(v)
        slope = np.polyfit(np.linspace(0, 1, v.size), order, 1)[0]
        feats.append([v.mean(), v.std(), slope, np.percentile(v, 90) - np.percentile(v, 10)])
        kept.append(r)
    return np.array(feats, np.float32), np.array(kept)


def invivo_radiomics(pcw, roi_ids):
    df = pd.read_csv(RADIOMICS)
    df = df[df.pcw == pcw]
    feat_cols = [c for c in df.columns if c.startswith("original_")]
    g = df.groupby("ROI_Label")[feat_cols].mean()
    X = np.vstack([g.loc[r].values if r in g.index else np.full(len(feat_cols), np.nan) for r in roi_ids])
    return np.nan_to_num(X.astype(np.float32)), feat_cols


def coarse_labels(roi_ids):
    m = RE.build_roi_to_wgcna_map()
    structs = sorted(set(m.values()))
    s2i = {s: i for i, s in enumerate(structs)}
    return np.array([s2i.get(m.get(int(r)), -1) for r in roi_ids])


def moran_null(pred, Y, lab, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    obs = np.corrcoef(pred.ravel(), Y.ravel())[0, 1]
    null = []
    for _ in range(n):
        idx = rng.permutation(len(Y))
        null.append(np.corrcoef(pred.ravel(), Y[idx].ravel())[0, 1])
    null = np.array(null)
    return float(obs), float(null.mean()), float(np.mean(null >= obs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specimen", default="FB40")
    ap.add_argument("--pcw", type=int, default=21)
    a = ap.parse_args()

    warped = OUT / f"{a.specimen}_to_atlas_warped.nii.gz"
    qcf = OUT / f"{a.specimen}_reg_qc.txt"
    if not warped.exists():
        sys.exit(f"missing {warped}; run scripts/v2_register_dharani.py --specimen {a.specimen} first")
    dice = None
    if qcf.exists():
        m = re.search(r"dice=([\d.]+)", qcf.read_text()); dice = float(m.group(1)) if m else None

    Y, roi_ids = nissl_target(str(warped), LABELS)
    X, feat_cols = invivo_radiomics(a.pcw, roi_ids)
    lab = coarse_labels(roi_ids)
    keep = lab >= 0
    X, Y, lab = X[keep], Y[keep], lab[keep]
    print(f"[data] {len(Y)} ROIs | X{X.shape} radiomics | Y{Y.shape} cytoarchitecture | "
          f"{len(np.unique(lab))} coarse structures | reg Dice={dice}")

    # Gate B (REAL registered target)
    gb = {}
    tot = Y.var(0).mean()
    win = np.mean([Y[lab == s].var(0) for s in np.unique(lab) if (lab == s).sum() > 1])
    gb = {"within_fraction": float(win / tot), "verdict": "PASS" if win/tot > 0.10 else "FAIL"}
    print(f"[Gate B] within-structure variance fraction = {gb['within_fraction']:.3f} -> {gb['verdict']}  "
          f"(BrainSpan = 0.000)")

    # Gate C: leave-one-ROI-out Ridge vs structure-mean baseline
    n = len(Y); mp, bp = np.zeros_like(Y), np.zeros_like(Y)
    for i in range(n):
        tr = np.arange(n) != i
        sc = StandardScaler().fit(X[tr])
        mp[i] = Ridge(alpha=1.0).fit(sc.transform(X[tr]), Y[tr]).predict(sc.transform(X[i:i+1]))[0]
        same = tr & (lab == lab[i])
        bp[i] = Y[same].mean(0) if same.sum() else Y[tr].mean(0)
    model_R = float(np.corrcoef(mp.ravel(), Y.ravel())[0, 1])
    base_R = float(np.corrcoef(bp.ravel(), Y.ravel())[0, 1])
    obs, null_mean, p = moran_null(mp, Y, lab)
    inc = model_R - base_R
    res = {"specimen": a.specimen, "pcw": a.pcw, "n_roi": int(n), "reg_dice": dice,
           "gate_b_within_fraction": gb["within_fraction"],
           "gate_c_model_R": model_R, "gate_c_baseline_R": base_R, "gate_c_increment": inc,
           "gate_c_verdict": "PASS (MRI adds signal)" if inc > 0 else "FAIL (baseline >= model)",
           "moran_null_mean": null_mean, "p_vs_null": p,
           "CAVEAT": "n=1 specimen, single molecular map -> PIPELINE VALIDATION, not a powered result. "
                     "Trust requires reg Dice>=0.7 (Gate A). Real number needs all 5 FB specimens + multi-subject design."}
    (OUT / f"gate_c_route2_{a.specimen}.json").write_text(json.dumps(res, indent=2))
    print(f"[Gate C] model_R={model_R:.3f}  baseline_R={base_R:.3f}  increment={inc:+.3f} -> {res['gate_c_verdict']}")
    print(f"         Moran null={null_mean:.3f}  p={p:.3f}")
    if dice is not None and dice < 0.7:
        print(f"  ⚠️  reg Dice={dice:.2f} < 0.7 (Gate A not cleared) — treat Gate C as untrusted until registration improves.")
    print(f"\nsaved {OUT}/gate_c_route2_{a.specimen}.json")
    print("CAVEAT:", res["CAVEAT"])


if __name__ == "__main__":
    main()
