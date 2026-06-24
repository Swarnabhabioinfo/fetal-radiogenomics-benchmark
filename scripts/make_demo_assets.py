#!/usr/bin/env python3
"""
make_demo_assets.py — precompute everything the Hugging Face demo needs, so the Space runs
instantly on free CPU (no heavy pipeline at runtime). Faithful to scripts/rigorous_evaluation.py.

Outputs (into release/):
  models/model_state.pt   — the paper's ST-GAT weights (extracted from the frozen checkpoint)
  demo_assets.npz         — per-sample scaled radiomics X, reference targets Y, the no-imaging
                            anatomical-identity baseline Yb, the atlas-centroid k-NN adjacency A, mask.
"""
import importlib.util
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.preprocessing import StandardScaler

B = Path("/DATA/NeuroGen-4D-Starter/NeuroGen_4D"); REL = B / "release"
(REL / "models").mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("RE", B / "scripts/rigorous_evaluation.py")
RE = importlib.util.module_from_spec(spec); spec.loader.exec_module(RE)

# ---- extract the ST-GAT weights from the wrapped checkpoint and verify they load ----
ckpt = torch.load(B / "models/spatiotemporal_gat_best_fold.pth", map_location="cpu")
sd = ckpt["best_fold_sd"] if "best_fold_sd" in ckpt else ckpt.get("model", ckpt)
df = pd.read_csv(RE.RADIOMICS_CSV)
feat = [c for c in df.columns if c.startswith("original_")]
n_radio = len(feat); n_feat = n_radio + 1
roi2w = RE.build_roi_to_wgcna_map(); gl, n_genes = RE.load_gene_lookup()
A_self, r2i, N, _ = RE.compute_adj_knn(str(RE.ATLAS_PATH))
model = RE.SpatiotemporalGAT(n_feat, RE.HIDDEN_DIM, n_genes)
missing = model.load_state_dict(sd, strict=False)
print("load_state_dict ->", missing)
torch.save(model.state_dict(), REL / "models/model_state.pt")

# ---- build per-sample graphs (X, Y, mask) exactly as in the paper ----
son = {r2i[r]: s for r, s in roi2w.items() if r in r2i}
samples = []
for sid, g in df.groupby("sample_id"):
    pcw = int(g.pcw.iloc[0]); pcw_f = (pcw - RE.PCW_MIN) / (RE.PCW_MAX - RE.PCW_MIN)
    X = np.zeros((N, n_radio), np.float32); Y = np.zeros((N, n_genes), np.float32); m = np.zeros(N, bool)
    for _, row in g.iterrows():
        r = int(row.ROI_Label)
        if r not in r2i: continue
        idx = r2i[r]; X[idx] = row[feat].values.astype(np.float32)
        ws = roi2w.get(r)
        if ws:
            gv = RE.nearest_gene(gl, ws, pcw)
            if gv is not None: Y[idx], m[idx] = gv, True
    if m.sum() == 0: continue
    Xraw = np.concatenate([X, np.full((N, 1), pcw_f, np.float32)], 1)
    samples.append({"sid": int(sid), "pcw": pcw, "X": Xraw, "Y": Y, "mask": m})

# ---- no-imaging anatomical-identity baseline: each node -> its structure's mean target ----
allY = np.concatenate([s["Y"][s["mask"]] for s in samples])
alln = np.concatenate([np.where(s["mask"])[0] for s in samples])
proto = {}
for st in set(son.values()):
    idx = [i for i, nd in enumerate(alln) if son.get(nd) == st]
    if idx: proto[st] = allY[idx].mean(0)
def baseline_for(mask):
    return np.vstack([proto.get(son.get(i), allY.mean(0)) for i in range(N)]).astype(np.float32)

# ---- global feature scaling (StandardScaler over all masked nodes), keep ~12 varied samples ----
scaler = StandardScaler().fit(np.concatenate([s["X"][s["mask"]] for s in samples]))
pick, seen = [], {}
for s in sorted(samples, key=lambda s: s["pcw"]):
    if seen.get(s["pcw"], 0) < 4:               # up to 4 per PCW -> ~12 samples
        seen[s["pcw"]] = seen.get(s["pcw"], 0) + 1; pick.append(s)
Xs = np.stack([scaler.transform(s["X"]).astype(np.float32) for s in pick])
Ys = np.stack([s["Y"] for s in pick]); Yb = np.stack([baseline_for(s["mask"]) for s in pick])
masks = np.stack([s["mask"] for s in pick]); meta = np.array([[s["sid"], s["pcw"]] for s in pick])

np.savez_compressed(REL / "demo_assets.npz", X=Xs, Y=Ys, Yb=Yb, A=A_self.numpy().astype(np.float32),
                    mask=masks, meta=meta, feat=np.array(feat + ["pcw_norm"]))

# ---- sanity: model vs baseline agreement on one sample ----
with torch.no_grad():
    p = model(torch.tensor(Xs[0]), A_self).numpy()
mm = masks[0]
r_mb = np.corrcoef(p[mm].ravel(), Yb[0][mm].ravel())[0, 1]
print(f"saved {len(pick)} samples. demo model-vs-baseline agreement (sample 0): r={r_mb:.3f}")
print("assets:", REL / "demo_assets.npz", "|", REL / "models/model_state.pt")
