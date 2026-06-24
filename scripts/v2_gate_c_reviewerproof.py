#!/usr/bin/env python3
"""
v2_gate_c_reviewerproof.py — reviewer-hardened Gate C.

Fixes raised in senior-review of NeuroGen4D_TMI.tex:
  #1  GENUINE spatial null: graph-Laplacian eigenbasis sign-flip surrogates on the
      common-ROI graph (matches rigorous_evaluation.moran_spectral_null), replacing the
      plain row-permutation null used by v2_gate_c_route2.moran_null.
  #2  Per-feature z-scoring of the 4-D cytoarchitecture target before flattening (removes
      the between-feature scale artifact that put the permutation-null floor at ~0.64),
      plus per-feature R (mu, sigma, laminar-slope, P90-P10).
  #7  Bootstrap CI on the model-minus-baseline increment.
  #3  Quantification: bootstrap SE of the increment -> independent-specimen N needed to
      detect a true Delta=0.05 at 80% power; plus the target-collapse identifiability loss.

Design unchanged & honest: age-matched, leave-one-specimen-out; 3 in-range DHARANI
specimens (FB62=21->21pcw, FB34=22->22pcw, FB85=24->22pcw); X = PCW-averaged in-vivo
radiomics (no paired MRI exists), so FB34 & FB85 share the 22-pcw predictor map.
"""
import json
from pathlib import Path
import numpy as np
import nibabel as nib
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import importlib.util

BASE = Path("/DATA/NeuroGen-4D-Starter/NeuroGen_4D")
OUT = BASE / "results/v2_dharani"
LABELS = BASE / "atlas/golipour_roi_21pcw_template256.nii.gz"
FEATNAMES = ["mean", "sd", "laminar_slope", "P90-P10"]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, BASE / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

G = _load("v2_gate_c_route2")      # nissl_target, coarse_labels, invivo_radiomics
E = _load("v2_gate_c_enhanced")    # X_permod, X_embed
SPECIMENS = {"FB62": (21, 21), "FB34": (22, 22), "FB85": (24, 22)}
RNG = np.random.default_rng(42)


def common_set():
    per = {}
    for fb, (gw, pcw) in SPECIMENS.items():
        w = OUT / f"{fb}_to_atlas_warped.nii.gz"
        if not w.exists():
            continue
        Y, roi = G.nissl_target(str(w), LABELS)
        per[fb] = {"Y": Y, "roi": roi, "pcw": pcw}
    common = np.array(sorted(set.intersection(*[set(p["roi"].tolist()) for p in per.values()])))
    lab = G.coarse_labels(common); keep = lab >= 0
    return per, common[keep], lab[keep]


def roi_graph(common, k=5):
    """k-NN graph on common-ROI centroids -> combinatorial-Laplacian eigenbasis + degenerate blocks
    (same construction family as the main-model Moran null)."""
    lab = nib.load(str(LABELS)).get_fdata().astype(int)
    cent = []
    for r in common:
        xyz = np.argwhere(lab == int(r))
        cent.append(xyz.mean(0))
    cent = np.array(cent)
    N = len(common)
    nn = NearestNeighbors(n_neighbors=min(k + 1, N)).fit(cent)
    A = np.zeros((N, N))
    for i, nbrs in enumerate(nn.kneighbors(cent, return_distance=False)):
        for j in nbrs[1:]:
            A[i, j] = A[j, i] = 1.0
    L = np.diag(A.sum(1)) - A
    evals, evecs = np.linalg.eigh(L)
    blocks, s = [], 0
    for i in range(1, N + 1):
        if i == N or not np.isclose(evals[i], evals[s], atol=1e-8):
            blocks.append((s, i)); s = i
    return evecs, blocks, N


def assemble(xsrc, per, common, lab):
    """Return X, Y(raw 4-D), groups, labels(tiled) in common-ROI order, specimen-major."""
    Xs, Ys, grp = [], [], []
    for fb, p in per.items():
        idx = {r: i for i, r in enumerate(p["roi"])}
        Yc = np.vstack([p["Y"][idx[r]] for r in common])
        if xsrc == "rad10":
            Xc, _ = G.invivo_radiomics(p["pcw"], common)
        elif xsrc == "permod":
            Xc, _ = E.X_permod(p["pcw"], common); Xc = np.nan_to_num(Xc, nan=np.nanmean(Xc))
        else:
            Xc, _ = E.X_embed(p["pcw"], common); Xc = np.nan_to_num(Xc, nan=np.nanmean(Xc))
        Xs.append(Xc); Ys.append(Yc); grp += [fb] * len(common)
    return np.vstack(Xs), np.vstack(Ys), np.array(grp), np.tile(lab, len(per))


def loso_predict(X, Yz, groups, labels, model="ridge"):
    mp, bp = np.zeros_like(Yz), np.zeros_like(Yz)
    for g in np.unique(groups):
        te = groups == g; tr = ~te
        sc = StandardScaler().fit(X[tr])
        est = Ridge(alpha=1.0) if model == "ridge" else RandomForestRegressor(
            n_estimators=300, max_depth=6, random_state=0, n_jobs=-1)
        est.fit(sc.transform(X[tr]), Yz[tr]); mp[te] = est.predict(sc.transform(X[te]))
        proto = {s: Yz[tr][labels[tr] == s].mean(0) for s in np.unique(labels[tr])}
        bp[te] = np.vstack([proto.get(s, Yz[tr].mean(0)) for s in labels[te]])
    return mp, bp


def flatR(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def spectral_null(pred, Yz, n_spec, evecs, blocks, n=1000):
    """Sign-flip spectral coeffs within degenerate eigen-blocks, per specimen & per feature."""
    N = evecs.shape[0]; obs = flatR(pred, Yz)
    blocksY = [Yz[s * N:(s + 1) * N] for s in range(n_spec)]
    null = []
    for _ in range(n):
        surr = []
        for T in blocksY:
            coeff = evecs.T @ T
            signs = np.ones(N)
            for (a, b) in blocks:
                signs[a:b] = RNG.choice([-1.0, 1.0])
            surr.append(evecs @ (coeff * signs[:, None]))
        tn = np.vstack(surr)
        if tn.std() < 1e-9:
            continue
        null.append(flatR(pred, tn))
    null = np.array(null)
    return obs, float(null.mean()), float(null.std()), float(np.mean(null >= obs)), len(null)


def main():
    per, common, lab = common_set()
    n_spec = len(per); N = len(common)
    evecs, blocks, _ = roi_graph(common)
    print(f"specimens={list(per)}  common ROIs={N}  units={N*n_spec}  "
          f"coarse structures={len(np.unique(lab))}")

    # ---- headline: 10-D radiomics, Ridge, z-scored target ----
    X, Yraw, groups, labels = assemble("rad10", per, common, lab)
    Yz = StandardScaler().fit_transform(Yraw)          # #2 per-feature z-score
    mp, bp = loso_predict(X, Yz, groups, labels, "ridge")
    mR, bR = flatR(mp, Yz), flatR(bp, Yz)
    inc = mR - bR
    obs, nmean, nstd, p_spec, nperm = spectral_null(mp, Yz, n_spec, evecs, blocks)  # #1

    # per-feature R (#2)
    perfeat = {FEATNAMES[j]: {"model_R": float(np.corrcoef(mp[:, j], Yz[:, j])[0, 1]),
                              "base_R": float(np.corrcoef(bp[:, j], Yz[:, j])[0, 1])}
               for j in range(Yz.shape[1])}

    # bootstrap CI on increment over common ROIs (#7)
    boot = []
    for _ in range(2000):
        ridx = RNG.integers(0, N, N)
        sel = np.concatenate([ridx + s * N for s in range(n_spec)])
        boot.append(flatR(mp[sel], Yz[sel]) - flatR(bp[sel], Yz[sel]))
    boot = np.array(boot)
    ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    se = float(boot.std())

    # #3 quantification: N independent specimens to detect true Delta=0.05 @80% power, a=0.05
    se_per_spec = se * np.sqrt(n_spec)          # SE for 1 specimen-equivalent (SE ~ 1/sqrt(n))
    n_needed = float((2.8 * se_per_spec / 0.05) ** 2)
    collapse_loss = 1 - 15 / 115               # fraction of ROIs non-identifiable under bulk ref

    res = {
        "design": "age-matched LOSO, 3 specimens; X=PCW-averaged radiomics (FB34&FB85 share 22pcw map)",
        "n_specimens": n_spec, "n_common_roi": N, "n_units": N * n_spec,
        "target_zscored_per_feature": True,
        "gate_c_model_R": mR, "gate_c_baseline_R": bR, "gate_c_increment": inc,
        "increment_boot95CI": ci, "increment_SE": se,
        "spectral_null_mean": nmean, "spectral_null_std": nstd, "spectral_p": p_spec, "n_perm": nperm,
        "per_feature_R": perfeat,
        "power_N_specimens_for_delta0.05_80pct": n_needed,
        "target_collapse_identifiability_loss": collapse_loss,
        "verdict": "NULL (model ~ baseline ~ spatial null; increment CI spans 0)"
                   if ci[0] <= 0 <= ci[1] else "CHECK",
    }
    (OUT / "gate_c_reviewerproof.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "per_feature_R"}, indent=2))
    print("per-feature R (model/base):",
          {k: (round(v["model_R"], 3), round(v["base_R"], 3)) for k, v in perfeat.items()})

    # ---- robustness grid with z-scored target + spectral null (#1,#2) ----
    grid = []
    for xsrc in ["permod", "embed"]:
        Xg, Yg, gg, lg = assemble(xsrc, per, common, lab)
        Yzg = StandardScaler().fit_transform(Yg)
        for model in ["ridge", "rf"]:
            mpg, bpg = loso_predict(Xg, Yzg, gg, lg, model)
            mRg, bRg = flatR(mpg, Yzg), flatR(bpg, Yzg)
            _, _, _, pg, _ = spectral_null(mpg, Yzg, n_spec, evecs, blocks, n=1000)
            grid.append({"features": xsrc, "Xdim": int(Xg.shape[1]), "model": model,
                         "model_R": mRg, "baseline_R": bRg, "increment": mRg - bRg, "spectral_p": pg})
            print(f"  {xsrc:7s} {model:6s} model={mRg:.3f} base={bRg:.3f} inc={mRg-bRg:+.3f} p_spec={pg:.3f}")
    (OUT / "gate_c_robustness_reviewerproof.json").write_text(json.dumps(grid, indent=2))
    best = max(r["increment"] for r in grid)
    print(f"best robustness increment: {best:+.3f}")


if __name__ == "__main__":
    main()
