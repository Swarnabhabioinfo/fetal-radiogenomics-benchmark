#!/usr/bin/env python3
"""
v2_gate_c_enhanced.py — "be 100% sure" Gate C: rule out crude features/model as the
cause of the NULL. Tests a matrix of {feature source} x {model} on the age-matched
multi-specimen design (leave-one-specimen-out), vs the anatomical-identity baseline.

Feature sources:
  permod  : per-modality first-order radiomics (T1+T2*+PD[+FA]) = 30-40 dim (vs 10 averaged)
  embed   : 128-d Stage-A learned CNN embeddings per ROI
Models: Ridge, RandomForest (capacity check).
--reg {affine,fnirt}: which registered cytoarchitecture targets to use.

If every cell still shows increment ~0, the NULL is robust (not a method artifact).
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import importlib.util

BASE = Path("/DATA/NeuroGen-4D-Starter/NeuroGen_4D")
OUT = BASE / "results/v2_dharani"; LABELS = BASE / "atlas/golipour_roi_21pcw_template256.nii.gz"
RAD = BASE / "data/derived/analysis_tables/master_radiomics_roi.csv"
EMB_DIR = BASE / "data/derived/embedding_gene_dataset"
spec = importlib.util.spec_from_file_location("G", BASE / "scripts/v2_gate_c_route2.py")
G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
SPECIMENS = {"FB62": (21, 21), "FB34": (22, 22), "FB85": (24, 22)}


MODS = ["t1", "t2star", "pd"]   # common across all matched PCWs (fa missing at 22pcw)

def X_permod(pcw, roi_ids):
    df = pd.read_csv(RAD); df = df[(df.pcw == pcw) & (df.modality.isin(MODS))]
    feat = [c for c in df.columns if c.startswith("original_")]
    piv = df.groupby(["ROI_Label", "modality"])[feat].mean().unstack("modality")
    piv.columns = [f"{m}_{c}" for c, m in piv.columns]
    cols = [f"{m}_{c}" for m in MODS for c in feat]          # FIXED order across PCWs
    piv = piv.reindex(columns=cols)
    piv = piv.fillna(piv.mean())
    return np.vstack([piv.loc[r].values if r in piv.index else np.full(len(cols), np.nan) for r in roi_ids]), cols


def X_embed(pcw, roi_ids):
    X = np.load(EMB_DIR / "X_embeddings.npy")
    meta = pd.read_csv(EMB_DIR / "dataset_meta.csv")
    m = meta[meta.pcw == pcw]
    if len(m) == 0:  # nearest pcw
        near = meta.pcw.iloc[(meta.pcw - pcw).abs().argsort()].iloc[0]; m = meta[meta.pcw == near]
    d = {}
    for roi, g in m.groupby("roi"):
        d[int(roi)] = X[g.index.values].mean(0)
    dim = X.shape[1]
    return np.vstack([d.get(int(r), np.full(dim, np.nan)) for r in roi_ids]), [f"emb{i}" for i in range(dim)]


def assemble(reg, xsrc):
    per = {}
    for fb, (gw, pcw) in SPECIMENS.items():
        suf = "fnirt" if reg == "fnirt" else "warped"
        w = OUT / f"{fb}_to_atlas_{suf}.nii.gz"
        if not w.exists():
            continue
        Y, roi = G.nissl_target(str(w), LABELS); per[fb] = {"Y": Y, "roi": roi, "pcw": pcw}
    if len(per) < 2:
        return None
    common = np.array(sorted(set.intersection(*[set(p["roi"].tolist()) for p in per.values()])))
    lab = G.coarse_labels(common); keep = lab >= 0; common, lab = common[keep], lab[keep]
    Xs, Ys, grp = [], [], []
    for fb, p in per.items():
        idx = {r: i for i, r in enumerate(p["roi"])}
        Yc = np.vstack([p["Y"][idx[r]] for r in common])
        Xc, _ = (X_permod if xsrc == "permod" else X_embed)(p["pcw"], common)
        Xc = np.nan_to_num(Xc, nan=np.nanmean(Xc)) if np.isnan(Xc).any() else Xc
        Xs.append(Xc); Ys.append(Yc); grp += [fb] * len(common)
    return np.vstack(Xs), np.vstack(Ys), np.array(grp), np.tile(lab, len(per)), len(common)


def run(X, Y, groups, labels, model):
    mp = np.zeros_like(Y); bp = np.zeros_like(Y)
    for g in np.unique(groups):
        te = groups == g; tr = ~te
        sc = StandardScaler().fit(X[tr])
        est = Ridge(alpha=1.0) if model == "ridge" else RandomForestRegressor(
            n_estimators=300, max_depth=6, random_state=0, n_jobs=-1)
        est.fit(sc.transform(X[tr]), Y[tr]); mp[te] = est.predict(sc.transform(X[te]))
        proto = {s: Y[tr][labels[tr] == s].mean(0) for s in np.unique(labels[tr])}
        bp[te] = np.vstack([proto.get(s, Y[tr].mean(0)) for s in labels[te]])
    mR = float(np.corrcoef(mp.ravel(), Y.ravel())[0, 1]); bR = float(np.corrcoef(bp.ravel(), Y.ravel())[0, 1])
    _, nmean, p = G.moran_null(mp, Y, labels, n=500)
    return mR, bR, mR - bR, nmean, p


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--reg", default="affine", choices=["affine", "fnirt"])
    a = ap.parse_args()
    print(f"=== Enhanced Gate C ({a.reg} registration) — be-100%-sure matrix ===")
    rows = []
    print(f"{'features':10s}{'model':14s}{'model_R':>9s}{'base_R':>9s}{'increment':>11s}{'p_null':>8s}  verdict")
    print("-" * 74)
    for xsrc in ["permod", "embed"]:
        dat = assemble(a.reg, xsrc)
        if dat is None:
            print(f"{xsrc}: <2 specimens registered ({a.reg}); skip"); continue
        X, Y, groups, labels, nroi = dat
        for model in ["ridge", "rf"]:
            mR, bR, inc, nmean, p = run(X, Y, groups, labels, model)
            v = "PASS" if (inc > 0.02 and p < 0.05) else ("FAIL" if inc < -0.02 else "NULL")
            rows.append({"features": xsrc, "Xdim": int(X.shape[1]), "model": model, "n_roi": nroi,
                         "model_R": mR, "baseline_R": bR, "increment": inc, "p_null": p, "verdict": v})
            print(f"{xsrc:10s}{model:14s}{mR:9.3f}{bR:9.3f}{inc:+11.3f}{p:8.3f}  {v}")
    (OUT / f"gate_c_enhanced_{a.reg}.json").write_text(json.dumps(rows, indent=2))
    best = max((r["increment"] for r in rows), default=float("nan"))
    print(f"\nbest increment across all cells: {best:+.3f}")
    print("=> NULL is robust" if best <= 0.02 else "=> a cell shows signal — investigate")
    print(f"saved {OUT}/gate_c_enhanced_{a.reg}.json")


if __name__ == "__main__":
    main()
