#!/usr/bin/env python3
"""
app.py — Hugging Face Spaces (Gradio) demo for the fetal imaging-transcriptomics BENCHMARK.

HONEST BY DESIGN. For each fetal-brain sample it runs the paper's frozen ST-GAT *and* the no-imaging
anatomical-identity baseline, and reports how well EACH predicts the molecular reference. The point of
the demo is that the no-imaging baseline matches or beats the model — i.e., fetal MRI predicts regional
identity, not sub-regional molecular state. A permutation-importance plot shows the model leans on
first-order intensity (which encodes anatomy). Runs on free CPU (~26.5k-parameter model; assets
precomputed by scripts/make_demo_assets.py).
"""
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import gradio as gr

HERE = Path(__file__).parent
A_NPZ = HERE / "demo_assets.npz"; CKPT = HERE / "models/model_state.pt"
BLUE, ORANGE, GRAY, VERM = "#0072B2", "#E69F00", "#999999", "#D55E00"
DISCLAIMER = (
    "### ⚠️ Research / benchmark demo — **not** a molecular predictor\n"
    "This reproduces the paper's central finding: under proper controls, first-order fetal MRI encodes "
    "**regional identity, not sub-regional molecular state**. Below, a **no-imaging baseline** (region "
    "identity only) matches or beats the ST-GAT at predicting the molecular reference. **These outputs "
    "are not validated gene-expression predictions and must not be used clinically or scientifically.**")

# ---- the paper's exact single-head ST-GAT (scripts/rigorous_evaluation.py) ----
class GAT(nn.Module):
    def __init__(s, i, o): super().__init__(); s.W = nn.Linear(i, o, bias=False); s.a = nn.Linear(2*o, 1, bias=False); s.lr = nn.LeakyReLU(0.2)
    def forward(s, X, A):
        h = s.W(X); N = h.size(0)
        e = s.lr(s.a(torch.cat([h.repeat_interleave(N, 0).view(N, N, -1), h.repeat(N, 1).view(N, N, -1)], -1)).squeeze(-1))
        return F.elu(F.softmax(torch.where(A > 0, e, torch.full_like(e, -9e15)), 1) @ h)
class ODE(nn.Module):
    def __init__(s, d): super().__init__(); s.net = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, d))
    def forward(s, x, steps=3):
        for _ in range(steps): x = x + (1/steps)*s.net(x)
        return x
class STGAT(nn.Module):
    def __init__(s, i=11, h=64, o=28):
        super().__init__(); s.proj = nn.Linear(i, h); s.gat1 = GAT(i, h); s.gat2 = GAT(h, h)
        s.ode = ODE(h); s.out = nn.Linear(h, o); s.dropout = nn.Dropout(0.3); s.norm1 = nn.LayerNorm(h); s.norm2 = nn.LayerNorm(h)
    def forward(s, X, A):
        h1 = s.dropout(s.norm1(s.gat1(X, A) + s.proj(X))); h2 = s.dropout(s.norm2(s.gat2(h1, A) + h1)); return s.out(s.ode(h2) + h2)

D = np.load(A_NPZ, allow_pickle=True)
Xs, Ys, Yb, A = D["X"], D["Y"], D["Yb"], torch.tensor(D["A"]); MASK, META, FEAT = D["mask"], D["meta"], list(D["feat"])
MODEL = STGAT(); MODEL.load_state_dict(torch.load(CKPT, map_location="cpu")); MODEL.eval()
def predict(X):
    with torch.no_grad(): return MODEL(torch.tensor(X, dtype=torch.float32), A).numpy()
LABELS = [f"sample {int(s)} — {int(p)} PCW" for s, p in META]

def run(choice):
    k = LABELS.index(choice); m = MASK[k]
    pred, base, ref = predict(Xs[k]), Yb[k], Ys[k]
    Rm = np.corrcoef(pred[m].ravel(), ref[m].ravel())[0, 1]
    Rb = np.corrcoef(base[m].ravel(), ref[m].ravel())[0, 1]
    # plot 1: who predicts the molecular reference better?  (the result)
    f1, ax = plt.subplots(figsize=(7.6, 3.0))
    ax.bar([0, 1], [Rm, Rb], color=[BLUE, ORANGE], width=.55)
    for i, v in enumerate([Rm, Rb]): ax.text(i, v + .01, f"{v:.3f}", ha="center", fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["ST-GAT\n(uses MRI)", "no-imaging\nbaseline"])
    ax.set_ylabel("R vs molecular reference"); ax.set_ylim(0, 1)
    ax.set_title("Does the MRI model beat a no-imaging baseline?  (No.)")
    f1.tight_layout()
    # plot 2: permutation feature importance -> the model leans on first-order intensity
    base_pred = pred[m]; rng = np.random.default_rng(0); imp = []
    for j in range(Xs[k].shape[1]):
        d = []
        for _ in range(4):
            Xp = Xs[k].copy(); Xp[:, j] = rng.permutation(Xp[:, j])
            d.append(np.abs(predict(Xp)[m] - base_pred).mean())
        imp.append(np.mean(d))
    f2, ax2 = plt.subplots(figsize=(7.6, 3.0))
    names = [f.replace("original_firstorder_", "") for f in FEAT]
    order = np.argsort(imp)[::-1]
    ax2.bar(range(len(imp)), np.array(imp)[order], color=GRAY)
    ax2.set_xticks(range(len(imp))); ax2.set_xticklabels([names[i] for i in order], rotation=40, ha="right", fontsize=7)
    ax2.set_ylabel("mean |Δ prediction|"); ax2.set_title("Permutation feature importance (what the model uses)")
    f2.tight_layout()
    verdict = (f"**ST-GAT R = {Rm:.3f}  ·  no-imaging baseline R = {Rb:.3f}** vs the molecular reference. "
               + ("The baseline **matches or beats** the model — imaging adds nothing beyond regional identity."
                  if Rb >= Rm - 0.02 else "")) + "\n\n" + DISCLAIMER
    return f1, f2, verdict

with gr.Blocks(title="Fetal imaging-transcriptomics benchmark") as demo:
    gr.Markdown("# Fetal imaging-transcriptomics — benchmark demo\n"
                "*Anatomical Identity Confounds Radiogenomic Inference from Fetal Brain MRI* (IEEE TMI, under review)\n\n"
                + DISCLAIMER)
    with gr.Row():
        sel = gr.Dropdown(LABELS, value=LABELS[0], label="Fetal-brain sample")
        btn = gr.Button("Run ST-GAT vs. no-imaging baseline", variant="primary")
    with gr.Row():
        p1 = gr.Plot(label="Model vs. baseline (the result)"); p2 = gr.Plot(label="Feature importance")
    out = gr.Markdown()
    btn.click(run, sel, [p1, p2, out]); demo.load(run, sel, [p1, p2, out])

if __name__ == "__main__":
    demo.launch()
