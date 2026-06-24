#!/usr/bin/env python3
"""
v2_gate_c_multispecimen.py — the FAIR Gate C (age-matched, multi-specimen).

Fixes the n=1 PoC confounds:
  - uses only DHARANI specimens in atlas/in-vivo range (21,22,24 GW), GA-matched to
    in-vivo radiomics (21->21pcw, 22->22pcw, 24->22pcw);
  - units = (specimen x ROI); leave-one-specimen-out CV;
  - model (Ridge MRI->cytoarchitecture) vs anatomical-identity baseline + Moran null.

Remaining honest confound (unfixable here): no PAIRED MRI exists publicly — X is from
different individuals than the molecular Y. DHARANI's per-specimen post-mortem MRI
(3T T1 MP-RAGE, co-registered to Nissl) exists but was NOT released; obtaining it
(keerthi@htic.iitm.ac.in) is the true fix.
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import importlib.util

BASE = Path("/DATA/NeuroGen-4D-Starter/NeuroGen_4D")
OUT = BASE / "results/v2_dharani"
LABELS = BASE / "atlas/golipour_roi_21pcw_template256.nii.gz"
spec = importlib.util.spec_from_file_location("G", BASE / "scripts/v2_gate_c_route2.py")
G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)

# usable specimens: code -> (GW, matched in-vivo PCW)
SPECIMENS = {"FB62": (21, 21), "FB34": (22, 22), "FB85": (24, 22)}


def main():
    avail = {fb: v for fb, v in SPECIMENS.items()
             if (OUT / f"{fb}_to_atlas_warped.nii.gz").exists()}
    if len(avail) < 2:
        sys.exit(f"need >=2 registered specimens; have {list(avail)}")
    print(f"[fair Gate C] specimens: " + ", ".join(f"{fb}({gw}GW->{pcw}pcw)" for fb,(gw,pcw) in avail.items()))

    # per-specimen cytoarchitecture target + matched radiomics, on common ROI set
    per = {}
    for fb, (gw, pcw) in avail.items():
        Y, roi_ids = G.nissl_target(str(OUT / f"{fb}_to_atlas_warped.nii.gz"), LABELS)
        per[fb] = {"Y": Y, "roi": roi_ids, "pcw": pcw}
    common = set.intersection(*[set(p["roi"].tolist()) for p in per.values()])
    common = np.array(sorted(common))
    lab_common = G.coarse_labels(common)
    keep = lab_common >= 0
    common, lab_common = common[keep], lab_common[keep]
    print(f"  common ROIs across specimens: {len(common)} | coarse structures: {len(np.unique(lab_common))}")

    Xs, Ys, grp = [], [], []
    for fb, p in per.items():
        idx = {r: i for i, r in enumerate(p["roi"])}
        Yc = np.vstack([p["Y"][idx[r]] for r in common])
        Xc, _ = G.invivo_radiomics(p["pcw"], common)
        Xs.append(Xc); Ys.append(Yc); grp += [fb] * len(common)
    X, Y, groups = np.vstack(Xs), np.vstack(Ys), np.array(grp)
    labels = np.tile(lab_common, len(per))

    # Gate B (pooled)
    tot = Y.var(0).mean()
    win = np.mean([Y[labels == s].var(0) for s in np.unique(labels) if (labels == s).sum() > 1])
    print(f"[Gate B] within-structure variance fraction = {win/tot:.3f} (BrainSpan 0.000)")

    # Gate C: leave-one-specimen-out
    uniq = np.unique(groups)
    mp = np.zeros_like(Y); bp = np.zeros_like(Y)
    for g in uniq:
        te = groups == g; tr = ~te
        sc = StandardScaler().fit(X[tr])
        mp[te] = Ridge(alpha=1.0).fit(sc.transform(X[tr]), Y[tr]).predict(sc.transform(X[te]))
        proto = {s: Y[tr][labels[tr] == s].mean(0) for s in np.unique(labels[tr])}
        bp[te] = np.vstack([proto.get(s, Y[tr].mean(0)) for s in labels[te]])
    model_R = float(np.corrcoef(mp.ravel(), Y.ravel())[0, 1])
    base_R = float(np.corrcoef(bp.ravel(), Y.ravel())[0, 1])
    obs, null_mean, p = G.moran_null(mp, Y, labels)
    inc = model_R - base_R
    if inc > 0.02 and p < 0.05:
        verdict = "PASS (MRI adds meaningful signal)"
    elif inc < -0.02:
        verdict = "FAIL (baseline beats model)"
    else:
        verdict = "NULL (MRI ~ anatomical baseline; increment ~0, not significant vs null)"
    res = {"design": "fair: age-matched, leave-one-specimen-out",
           "specimens": {fb: avail[fb] for fb in avail}, "n_units": int(len(Y)),
           "n_common_roi": int(len(common)),
           "gate_b_within_fraction": float(win/tot),
           "gate_c_model_R": model_R, "gate_c_baseline_R": base_R, "gate_c_increment": inc,
           "gate_c_verdict": verdict,
           "moran_null_mean": null_mean, "p_vs_null": p,
           "CAVEAT": "Cross-individual (no paired MRI), affine-only reg, few specimens. "
                     "If still negative, this is the honest boundary; the true fix is DHARANI's unreleased paired MRI."}
    (OUT / "gate_c_multispecimen.json").write_text(json.dumps(res, indent=2))
    print(f"[Gate C] model_R={model_R:.3f}  baseline_R={base_R:.3f}  increment={inc:+.3f} -> {res['gate_c_verdict']}")
    print(f"         Moran null={null_mean:.3f}  p={p:.3f}")
    print(f"saved {OUT}/gate_c_multispecimen.json")


if __name__ == "__main__":
    main()
