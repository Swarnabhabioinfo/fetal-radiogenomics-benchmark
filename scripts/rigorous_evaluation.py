#!/usr/bin/env python3
"""
rigorous_evaluation.py  —  Leakage-free, honest re-evaluation of NeuroGen-4D
============================================================================
Purpose
-------
The headline numbers in the manuscript (LOSO R = 0.833, the monotonic
developmental gradient, the "Moran spectral null R = 0.614") were produced by
`retrain_gat_verified.py` + `train_spatial_gat_permutation.py`, which contain
three issues that inflate or misrepresent the result:

  (1) SCALER LEAKAGE — StandardScaler is fit on ALL graphs (test folds
      included) before cross-validation. The manuscript claims the opposite.
  (2) PSEUDO-REPLICATION — the "56 subjects" are 3 augmentations x 4 modalities
      x (3T,7T,DTI) derived from ~6 physical acquisitions of template brains.
      Per-volume LOSO leaks augmented siblings of the test brain into training.
  (3) FAKE SPATIAL NULL — the "Moran spectral randomisation" is actually a
      torch.randperm label shuffle (N=10), and the reported null value (0.614)
      equals the Leave-One-PCW-Out-19 result, not a real spin test.

This script re-uses the EXACT published architecture (k=5 NN graph, residual
Pre-LN GAT, PCW node feature, Neural-ODE residual) but evaluates it honestly:

  [A] Per-volume LOSO with fold-wise scaling (fixes leakage #1). Reports the
      REAL per-PCW breakdown — to compare against the manuscript's claimed
      monotonic gradient.
  [B] Leave-One-Acquisition-Out (LOAO): groups all augmentations + modalities
      of one physical (pcw x scanner) acquisition into the same fold. The
      honest generalization estimate (mitigates #2).
  [C] Leave-One-PCW-Out (LOPO): strictest temporal domain shift.
  [D] STRUCTURE-COLLAPSE BASELINE: a non-imaging predictor that outputs, for
      each ROI, the training-set mean module-eigengene of that ROI's BrainSpan
      structure. Quantifies how much of the headline R is just region->structure
      identity (the many-to-one target collapse), independent of any MRI.
  [E] GENUINE Moran Spectral Randomisation null (N=1000): rotates the target
      maps in the graph-Laplacian eigenbasis, preserving spatial autocorrelation.

Outputs: results/rigorous_eval/honest_metrics.json  +  a printed comparison.

Run:
  /home/swarnabha/miniconda3/envs/neurogen4d/bin/python scripts/rigorous_evaluation.py
"""
import argparse
import json
import re
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import nibabel as nib
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler

# ── Paths / config (identical to retrain_gat_verified.py) ──────────────────────
BASE          = Path("/DATA/NeuroGen-4D-Starter/NeuroGen_4D")
RADIOMICS_CSV = BASE / "data/derived/analysis_tables/master_radiomics_roi.csv"
ATLAS_PATH    = BASE / "atlas/golipour_roi_21pcw_template256.nii.gz"
LABEL_CSV     = BASE / "Gholipur_Atlas/labelnames.csv"
ME_PATH       = BASE / "data/processed/transcriptomics/wgcna/module_eigengenes.csv"
OUT_DIR       = BASE / "results/rigorous_eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)

KNN_K, HIDDEN_DIM = 5, 64
LR, WEIGHT_DECAY  = 1e-3, 1e-4
PCW_MIN, PCW_MAX  = 8.0, 37.0
SEED              = 42

# ── ROI -> BrainSpan WGCNA structure mapping (verbatim from the published run) ─
ROI_WGCNA_MAP = {
    "frontal_sup": "DFC", "frontal_mid": "DFC", "frontal_inf": "DFC",
    "frontal_sup_medial": "MFC", "frontal_med_orb": "OFC", "frontal_sup_orb": "OFC",
    "frontal_mid_orb": "OFC", "frontal_inf_orb": "OFC", "rectus": "OFC", "olfactory": "OFC",
    "precentral": "M1C", "supp_motor": "M1C", "paracentral": "M1C", "rolandic_oper": "S1C",
    "postcentral": "S1C", "parietal_sup": "IPC", "parietal_inf": "IPC", "supramarginal": "IPC",
    "angular": "IPC", "precuneus": "IPC", "heschl": "A1C", "temporal_sup": "A1C",
    "temporal_pole_sup": "STC", "temporal_mid": "ITC", "temporal_pole_mid": "ITC",
    "temporal_inf": "ITC", "fusiform": "ITC", "lingual": "ITC", "calcarine": "V1C",
    "cuneus": "V1C", "occipital_sup": "V1C", "occipital_mid": "V1C", "occipital_inf": "V1C",
    "insula": "STC", "cingulum_ant": "MFC", "cingulum_mid": "MFC", "cingulum_post": "IPC",
    "hippocampus": "HIP", "parahippocampal": "HIP", "hippocampal_comm": "HIP", "fornix": "HIP",
    "amygdala": "AMY", "caudate": "STR", "putamen": "STR", "pallidum": "STR", "thalamus": "DTH",
    "subthalamic_nuc": "DTH", "midbrain": "DTH", "cerebellum": "CB", "vermis": "CB",
    "pons": "CB", "medulla": "CB", "cortical_plate": "DFC", "subplate": "DFC",
    "inter_zone": "DFC", "vent_zone": "DFC", "white_matter": "DFC",
    "internal_capsule": "STR", "corpus_callosum": "DFC",
}


def label_to_wgcna(label_name):
    n = label_name.lower()
    for suf in ("_l", "_r"):
        if n.endswith(suf):
            n = n[:-len(suf)]
            break
    if n in ROI_WGCNA_MAP:
        return ROI_WGCNA_MAP[n]
    for key, struct in ROI_WGCNA_MAP.items():
        if key in n:
            return struct
    return None


def build_roi_to_wgcna_map():
    mapping = {}
    with open(LABEL_CSV) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                try:
                    struct = label_to_wgcna(parts[1])
                    if struct:
                        mapping[int(parts[0])] = struct
                except ValueError:
                    continue
    return mapping


def load_gene_lookup():
    df = pd.read_csv(ME_PATH).rename(columns={"Unnamed: 0": "id"})
    gene_cols = [c for c in df.columns if c.startswith("ME")]
    lookup = {}
    for _, row in df.iterrows():
        val = row["id"]
        if "__" not in val:
            continue
        struct, age_str = val.split("__")
        m = re.search(r"(\d+)\s*pcw", age_str.lower())
        if m:
            lookup[(struct.upper(), int(m.group(1)))] = row[gene_cols].values.astype(np.float32)
    return lookup, len(gene_cols)


def nearest_gene(gene_lookup, struct, pcw, max_gap=8):
    if (struct, pcw) in gene_lookup:
        return gene_lookup[(struct, pcw)]
    avail = sorted((abs(pcw - p), p) for (s, p) in gene_lookup if s == struct)
    if avail and avail[0][0] <= max_gap:
        return gene_lookup[(struct, avail[0][1])]
    return None


def compute_adj_knn(atlas_path, k=KNN_K):
    img = nib.load(atlas_path).get_fdata().astype(int)
    rois = np.sort(np.unique(img)[1:])
    cents = {r: np.argwhere(img == r).mean(0) for r in rois if len(np.argwhere(img == r)) > 0}
    N = len(rois)
    r2i = {r: i for i, r in enumerate(rois)}
    ca = np.array([cents[r] for r in rois])
    D = cdist(ca, ca)
    A = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        A[i, np.argsort(D[i])[1:k + 1]] = 1.0
    A = np.maximum(A, A.T)
    A_self = A + np.eye(N, dtype=np.float32)
    return torch.tensor(A_self, dtype=torch.float32), r2i, N, A  # A = adj w/o self-loops


# ── Architecture (verbatim from retrain_gat_verified.py) ───────────────────────
class NativeGATLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a = nn.Linear(2 * out_dim, 1, bias=False)
        self.lr = nn.LeakyReLU(0.2)
        nn.init.kaiming_uniform_(self.W.weight, a=0.2)
        nn.init.kaiming_uniform_(self.a.weight, a=0.2)

    def forward(self, X, A):
        h = self.W(X)
        N = h.size(0)
        h_i = h.repeat_interleave(N, 0).view(N, N, -1)
        h_j = h.repeat(N, 1).view(N, N, -1)
        e = self.lr(self.a(torch.cat([h_i, h_j], -1)).squeeze(-1))
        att = torch.where(A > 0, e, torch.full_like(e, -9e15))
        att = F.softmax(att, dim=1)
        return F.elu(torch.matmul(att, h))


class NeuralODEApprox(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, dim))

    def forward(self, x, steps=3):
        dt = 1.0 / steps
        for _ in range(steps):
            x = x + dt * self.net(x)
        return x


class SpatiotemporalGAT(nn.Module):
    def __init__(self, in_f, hid, out_f):
        super().__init__()
        self.proj = nn.Linear(in_f, hid)
        self.gat1 = NativeGATLayer(in_f, hid)
        self.gat2 = NativeGATLayer(hid, hid)
        self.ode = NeuralODEApprox(hid)
        self.out = nn.Linear(hid, out_f)
        self.dropout = nn.Dropout(0.3)
        self.norm1 = nn.LayerNorm(hid)
        self.norm2 = nn.LayerNorm(hid)

    def forward(self, X, A):
        h0 = self.proj(X)
        h1 = self.norm1(self.gat1(X, A) + h0)
        h1 = self.dropout(h1)
        h2 = self.norm2(self.gat2(h1, A) + h1)
        h2 = self.dropout(h2)
        h3 = self.ode(h2) + h2
        return self.out(h3)


# ── Training / evaluation helpers ──────────────────────────────────────────────
def train_one_run(model, graphs, A, epochs):
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit = nn.MSELoss()
    best_loss, best_sd = np.inf, None
    order = list(range(len(graphs)))
    model.train()
    for _ in range(epochs):
        ep_loss, n = 0.0, 0
        np.random.shuffle(order)
        for gi in order:
            g = graphs[gi]
            if g["mask"].sum() == 0:
                continue
            opt.zero_grad()
            loss = crit(model(g["X"], A)[g["mask"]], g["Y"][g["mask"]])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item(); n += 1
        sched.step()
        avg = ep_loss / max(n, 1)
        if avg < best_loss:
            best_loss, best_sd = avg, {k: v.clone() for k, v in model.state_dict().items()}
    if best_sd:
        model.load_state_dict(best_sd)
    return model, best_loss


def evaluate(model, graph, A):
    model.eval()
    with torch.no_grad():
        pred = model(graph["X"], A)[graph["mask"]].numpy()
        Y = graph["Y"][graph["mask"]].numpy()
    if pred.std() < 1e-9 or Y.std() < 1e-9:
        return 0.0
    return float(np.nan_to_num(np.corrcoef(pred.flatten(), Y.flatten())[0, 1]))


def scale_fold(train_graphs, test_graphs, n_radio):
    """Fit StandardScaler on TRAIN radiomics only; return scaled tensor copies."""
    scaler = StandardScaler().fit(np.vstack([g["Xraw"][:, :n_radio] for g in train_graphs]))

    def _apply(gs):
        out = []
        for g in gs:
            xr = np.nan_to_num(scaler.transform(g["Xraw"][:, :n_radio]), nan=0.0)
            X = np.concatenate([xr, g["Xraw"][:, n_radio:]], axis=1)
            out.append({**g, "X": torch.tensor(X, dtype=torch.float32)})
        return out
    return _apply(train_graphs), _apply(test_graphs)


# ── Cross-validation drivers ───────────────────────────────────────────────────
def run_grouped_cv(graphs, A, n_features, n_genes, n_radio, group_key, epochs, label):
    groups = sorted(set(g[group_key] for g in graphs), key=str)
    per_fold, rows = [], []
    print(f"\n[{label}] {len(groups)} folds (group = {group_key}), epochs={epochs}")
    for grp in groups:
        test = [g for g in graphs if g[group_key] == grp]
        train = [g for g in graphs if g[group_key] != grp]
        train_s, test_s = scale_fold(train, test, n_radio)
        torch.manual_seed(SEED)
        m = SpatiotemporalGAT(n_features, HIDDEN_DIM, n_genes)
        m, _ = train_one_run(m, train_s, A, epochs)
        rs = [evaluate(m, tg, A) for tg in test_s]
        per_fold.extend(rs)
        rows.append({"group": str(grp), "mean_r": float(np.mean(rs)), "n": len(rs)})
        print(f"   {group_key}={str(grp):<10} mean_r={np.mean(rs):.4f}  (n={len(rs)})")
    print(f"   => {label} overall R = {np.mean(per_fold):.4f} +/- {np.std(per_fold):.4f}")
    return {"overall_mean": float(np.mean(per_fold)),
            "overall_std": float(np.std(per_fold)),
            "per_fold_r": [float(x) for x in per_fold],
            "by_group": rows}


def run_loso(graphs, A, n_features, n_genes, n_radio, epochs):
    rows = []
    print(f"\n[A] Per-volume LOSO (leakage-free scaling), {len(graphs)} folds, epochs={epochs}")
    for i in range(len(graphs)):
        test = [graphs[i]]
        train = [graphs[j] for j in range(len(graphs)) if j != i]
        train_s, test_s = scale_fold(train, test, n_radio)
        torch.manual_seed(SEED)
        m = SpatiotemporalGAT(n_features, HIDDEN_DIM, n_genes)
        m, _ = train_one_run(m, train_s, A, epochs)
        r = evaluate(m, test_s[0], A)
        rows.append({"sample_id": graphs[i]["id"], "pcw": graphs[i]["pcw"],
                     "scanner": graphs[i]["scanner"], "loso_r": r})
    dfm = pd.DataFrame(rows)
    by_pcw = {int(p): {"mean": float(g.loso_r.mean()), "std": float(g.loso_r.std()), "n": int(len(g))}
              for p, g in dfm.groupby("pcw")}
    print(f"   => LOSO overall R = {dfm.loso_r.mean():.4f} +/- {dfm.loso_r.std():.4f}")
    print(f"   => REAL per-PCW: " + " | ".join(
        f"{p}pcw {by_pcw[p]['mean']:.3f}+/-{by_pcw[p]['std']:.3f}" for p in sorted(by_pcw)))
    return {"overall_mean": float(dfm.loso_r.mean()), "overall_std": float(dfm.loso_r.std()),
            "by_pcw": by_pcw, "per_fold": rows}


def structure_baseline(graphs, struct_of_node, group_key):
    """Non-imaging predictor: predict each test node's target as the train-set
    mean ME of that node's BrainSpan structure. Quantifies target collapse."""
    groups = sorted(set(g[group_key] for g in graphs), key=str)
    per_fold = []
    for grp in groups:
        test = [g for g in graphs if g[group_key] == grp]
        train = [g for g in graphs if g[group_key] != grp]
        proto = {}  # structure -> mean ME vector over all train (masked) nodes
        acc = {}
        for g in train:
            Y, m = g["Y"].numpy(), g["mask"].numpy()
            for idx in np.where(m)[0]:
                s = struct_of_node.get(idx)
                if s is None:
                    continue
                acc.setdefault(s, []).append(Y[idx])
        for s, v in acc.items():
            proto[s] = np.mean(v, axis=0)
        for g in test:
            Y, m = g["Y"].numpy(), g["mask"].numpy()
            idxs = [i for i in np.where(m)[0] if struct_of_node.get(i) in proto]
            if not idxs:
                continue
            pred = np.vstack([proto[struct_of_node[i]] for i in idxs])
            true = Y[idxs]
            if pred.std() < 1e-9 or true.std() < 1e-9:
                continue
            per_fold.append(float(np.corrcoef(pred.flatten(), true.flatten())[0, 1]))
    return {"overall_mean": float(np.mean(per_fold)), "overall_std": float(np.std(per_fold)),
            "n_folds": len(per_fold)}


def moran_spectral_null(model, graphs, A_self, adj_noloop, n_perm=1000, seed=SEED):
    """Genuine Moran Spectral Randomisation null.
    Rotates target maps in the graph-Laplacian eigenbasis (sign flips within
    eigenvalue blocks), preserving spatial autocorrelation, then recomputes
    R(model_prediction, spun_target). Empirical p = frac(null >= observed)."""
    rng = np.random.default_rng(seed)
    N = adj_noloop.shape[0]
    deg = adj_noloop.sum(1)
    L = np.diag(deg) - adj_noloop                       # combinatorial Laplacian
    evals, evecs = np.linalg.eigh(L)                    # ascending; evecs orthonormal

    # Collect per-graph predictions and targets on full node set (unmasked NaN'd out).
    model.eval()
    obs_rs, pred_maps, true_maps, masks = [], [], [], []
    with torch.no_grad():
        for g in graphs:
            p = model(g["X"], A_self).numpy()
            obs_rs.append(evaluate(model, g, A_self))
            pred_maps.append(p)
            true_maps.append(g["Y"].numpy())
            masks.append(g["mask"].numpy())
    obs_R = float(np.mean(obs_rs))

    # Group near-degenerate eigenvalues so rotations stay within invariant subspaces.
    blocks, start = [], 0
    for i in range(1, N + 1):
        if i == N or not np.isclose(evals[i], evals[start], atol=1e-8):
            blocks.append((start, i)); start = i

    null_means = []
    for _ in range(n_perm):
        fold_rs = []
        for p_map, t_map, m in zip(pred_maps, true_maps, masks):
            coeff = evecs.T @ t_map                      # [N x 28] spectral coeffs
            signs = np.ones(N)
            for (a, b) in blocks:
                signs[a:b] = rng.choice([-1.0, 1.0])
            t_null = evecs @ (coeff * signs[:, None])    # autocorr-preserving surrogate
            pv, tv = p_map[m], t_null[m]
            if pv.std() < 1e-9 or tv.std() < 1e-9:
                continue
            fold_rs.append(np.corrcoef(pv.flatten(), tv.flatten())[0, 1])
        if fold_rs:
            null_means.append(float(np.mean(fold_rs)))
    null_means = np.array(null_means)
    p_emp = float(np.mean(null_means >= obs_R))
    return {"observed_R": obs_R, "null_mean": float(null_means.mean()),
            "null_std": float(null_means.std()), "p_empirical": p_emp,
            "n_perm": int(len(null_means))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--null-epochs", type=int, default=200)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--skip-loso", action="store_true",
                    help="skip the slow 56-fold per-volume LOSO")
    args = ap.parse_args()

    np.random.seed(SEED); torch.manual_seed(SEED)
    print("=" * 64)
    print("  NEUROGEN-4D — RIGOROUS, LEAKAGE-FREE RE-EVALUATION")
    print("=" * 64)

    df = pd.read_csv(RADIOMICS_CSV)
    roi_to_wgcna = build_roi_to_wgcna_map()
    gene_lookup, n_genes = load_gene_lookup()
    A_self, r2i, N, adj_noloop = compute_adj_knn(str(ATLAS_PATH))
    feat_cols = [c for c in df.columns if c.startswith("original_")]
    n_radio = len(feat_cols)
    n_features = n_radio + 1

    # struct_of_node: node index -> BrainSpan structure (for baseline)
    struct_of_node = {r2i[r]: s for r, s in roi_to_wgcna.items() if r in r2i}

    graphs = []
    for sid, grp in df.groupby("sample_id"):
        pcw = int(grp["pcw"].iloc[0])
        pcw_f = (pcw - PCW_MIN) / (PCW_MAX - PCW_MIN)
        X = np.zeros((N, n_radio), dtype=np.float32)
        Y = np.zeros((N, n_genes), dtype=np.float32)
        mask = np.zeros(N, dtype=bool)
        for _, row in grp.iterrows():
            r = int(row["ROI_Label"])
            if r not in r2i:
                continue
            idx = r2i[r]
            X[idx] = row[feat_cols].values.astype(np.float32)
            ws = roi_to_wgcna.get(r)
            if ws:
                gv = nearest_gene(gene_lookup, ws, pcw)
                if gv is not None:
                    Y[idx], mask[idx] = gv, True
        if mask.sum() > 0:
            Xraw = np.concatenate([X, np.full((N, 1), pcw_f, dtype=np.float32)], axis=1)
            graphs.append({"Xraw": Xraw, "Y": torch.tensor(Y), "mask": torch.tensor(mask),
                           "id": int(sid), "pcw": pcw, "scanner": grp["scanner"].iloc[0],
                           "acq": f"{pcw}_{grp['scanner'].iloc[0]}"})

    n_struct = len(set(struct_of_node.values()))
    print(f"  graphs={len(graphs)}  nodes={N}  radiomics={n_radio}(+1 PCW)  modules={n_genes}")
    print(f"  distinct BrainSpan target structures = {n_struct}  "
          f"(=> {N} ROIs collapse to <= {n_struct} unique target vectors per subject)")
    print(f"  physical acquisitions (pcw x scanner) = {len(set(g['acq'] for g in graphs))}")

    results = {"meta": {"n_graphs": len(graphs), "n_nodes": int(N),
                        "n_distinct_structures": int(n_struct),
                        "n_acquisitions": len(set(g['acq'] for g in graphs)),
                        "epochs": args.epochs}}

    # [A] Per-volume LOSO (leakage-free scaling) — exposes the real per-PCW pattern
    if not args.skip_loso:
        results["A_loso_per_volume"] = run_loso(graphs, A_self, n_features, n_genes, n_radio, args.epochs)

    # [B] Leave-One-Acquisition-Out — honest generalization
    results["B_loao"] = run_grouped_cv(graphs, A_self, n_features, n_genes, n_radio,
                                       "acq", args.epochs, "B] Leave-One-Acquisition-Out")

    # [C] Leave-One-PCW-Out — strictest temporal shift
    results["C_lopo"] = run_grouped_cv(graphs, A_self, n_features, n_genes, n_radio,
                                       "pcw", args.epochs, "C] Leave-One-PCW-Out")

    # [D] Structure-collapse baseline (NO imaging) — under LOAO and LOPO
    print("\n[D] Structure-collapse baseline (anatomical lookup, NO MRI features)")
    base_loao = structure_baseline(graphs, struct_of_node, "acq")
    base_lopo = structure_baseline(graphs, struct_of_node, "pcw")
    print(f"   LOAO baseline R = {base_loao['overall_mean']:.4f} +/- {base_loao['overall_std']:.4f}")
    print(f"   LOPO baseline R = {base_lopo['overall_mean']:.4f} +/- {base_lopo['overall_std']:.4f}")
    results["D_structure_baseline"] = {"loao": base_loao, "lopo": base_lopo}

    # [E] Genuine Moran Spectral Randomisation null
    print(f"\n[E] Moran Spectral Randomisation null (train final model, n_perm={args.n_perm})")
    train_s, _ = scale_fold(graphs, graphs[:1], n_radio)  # scaler on all for the deployed map
    torch.manual_seed(SEED)
    final = SpatiotemporalGAT(n_features, HIDDEN_DIM, n_genes)
    final, _ = train_one_run(final, train_s, A_self, args.null_epochs)
    null = moran_spectral_null(final, train_s, A_self, adj_noloop, n_perm=args.n_perm)
    print(f"   observed R={null['observed_R']:.4f} | MSR null R={null['null_mean']:.4f}"
          f"+/-{null['null_std']:.4f} | p={null['p_empirical']:.4f} (n={null['n_perm']})")
    results["E_moran_null"] = null

    out = OUT_DIR / "honest_metrics.json"
    out.write_text(json.dumps(results, indent=2))

    # ── Comparison table ───────────────────────────────────────────────────────
    print("\n" + "=" * 64)
    print("  HONEST vs MANUSCRIPT")
    print("=" * 64)
    A_ = results.get("A_loso_per_volume")
    if A_:
        print(f"  Per-volume LOSO (leakage-free)   R = {A_['overall_mean']:.3f}   "
              f"[manuscript claims 0.833]")
        order = sorted(A_['by_pcw'])
        print("    REAL per-PCW: " + " ".join(f"{p}={A_['by_pcw'][p]['mean']:.3f}" for p in order)
              + "   [manuscript claims monotone 0.720/0.878/0.895]")
    print(f"  Leave-One-Acquisition-Out (honest) R = {results['B_loao']['overall_mean']:.3f} "
          f"+/- {results['B_loao']['overall_std']:.3f}")
    print(f"  Leave-One-PCW-Out                  R = {results['C_lopo']['overall_mean']:.3f} "
          f"+/- {results['C_lopo']['overall_std']:.3f}   [manuscript claims 0.773]")
    print(f"  Structure-only baseline (no MRI)   R = {base_loao['overall_mean']:.3f} (LOAO) / "
          f"{base_lopo['overall_mean']:.3f} (LOPO)")
    gain = results['B_loao']['overall_mean'] - base_loao['overall_mean']
    print(f"    -> MRI features add {gain:+.3f} R over pure region->structure identity")
    print(f"  Moran spectral null  R = {null['null_mean']:.3f}  p = {null['p_empirical']:.4f}   "
          f"[manuscript claims null=0.614, p<0.001]")
    print(f"\n  Saved: {out}")


if __name__ == "__main__":
    main()
