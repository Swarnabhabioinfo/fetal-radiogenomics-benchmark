#!/usr/bin/env python3
"""
v2_register_dharani.py — register a DHARANI 3D Nissl volume into the Gholipour
atlas (STA21 T2 template) so cytoarchitecture can be sampled per atlas ROI.

Route 2 (the only feasible route): DHARANI's public bucket has NO post-mortem MRI,
so we cross-modally register the Nissl cell-density volume to the STA T2 template
(shared grid with the ROI labels). Output = Nissl warped into ROI space + QC.

Steps: load Nissl RGB -> cell-density grayscale (dark=dense=high) -> downsample to
0.8 mm -> ANTs Rigid+Affine+SyN (MI) to STA template -> warp -> Dice QC vs template.
"""
import argparse, subprocess, shutil, sys
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage

BASE = Path("/DATA/NeuroGen-4D-Starter/NeuroGen_4D")
DHARANI = BASE / "data/raw/dharani"
OUT = BASE / "results/v2_dharani"; OUT.mkdir(parents=True, exist_ok=True)
NISSL = {"FB34":"FB34_nisl_128mpp_rgb_masked.nii.gz","FB40":"FB40_nisl_128mpp_rgb_masked.nii.gz",
         "FB62":"FB62_nisl_128mpp_rgb_masked.nii.gz","FB74":"FB74_nisl_128mpp_rgb_masked.nii.gz",
         "FB85":"FB85_nisl_128mpp_rgb_masked.nii.gz"}
# STA template by approx GA; FB ages vary 14-24wk -> default to STA21 (mid 2nd tri)
TEMPLATE = BASE / "Gholipur_Atlas/T2MRI_Atlas/STA21.nii.gz"
LABELS   = BASE / "atlas/golipour_roi_21pcw_template256.nii.gz"


def find_ants(name):
    p = shutil.which(name)
    if p: return p
    for c in Path("/home/swarnabha/miniconda3/pkgs").glob(f"ants-*/bin/{name}"):
        return str(c)
    sys.exit(f"{name} not found")


def prep_nissl(fb, target_mm=0.8):
    vol = DHARANI / NISSL[fb]
    if not vol.exists(): sys.exit(f"missing {vol} (run harness ingest --specimens {fb})")
    print(f"[load] {vol.name}")
    img = nib.load(str(vol))
    arr = np.asarray(img.dataobj, dtype=np.float32)          # avoid float64 blowup
    arr = np.squeeze(arr)                                     # (X,Y,Z,3) after dropping singleton
    if arr.ndim == 4: arr = arr.mean(-1)                     # RGB -> luminance
    mask = arr > 0
    dens = np.where(mask, arr.max() - arr, 0.0)              # invert: dense Nissl -> high
    zoom = np.array(img.header.get_zooms()[:3]) / target_mm
    print(f"[downsample] {dens.shape} @ {np.round(img.header.get_zooms()[:3],3)}mm -> {target_mm}mm (zoom {np.round(zoom,3)})")
    ds = ndimage.zoom(dens, zoom, order=1)
    ds = (ds - ds.min()) / (ds.ptp() + 1e-8)                 # normalize 0..1
    aff = np.diag([target_mm, target_mm, target_mm, 1.0])    # simple RAS-ish affine; ANTs COM-init handles offset
    out = OUT / f"{fb}_nissl_{target_mm}mm.nii.gz"
    nib.save(nib.Nifti1Image(ds.astype(np.float32), aff), str(out))
    print(f"[saved] {out}  shape={ds.shape}")
    return out


def register(fb, moving, template=None):
    """FSL FLIRT cross-modal MI affine (ANTs binary in this env is broken)."""
    import os
    fixed = template or str(TEMPLATE)
    pref = str(OUT / f"{fb}_to_atlas_")
    warped = f"{pref}warped.nii.gz"
    env = dict(os.environ, FSLDIR="/home/swarnabha/fsl", FSLOUTPUTTYPE="NIFTI_GZ",
               PATH="/home/swarnabha/fsl/bin:" + os.environ.get("PATH", ""))
    cmd = ["/home/swarnabha/fsl/bin/flirt", "-in", moving, "-ref", fixed,
           "-out", warped, "-omat", f"{pref}affine.mat",
           "-cost", "mutualinfo", "-searchcost", "mutualinfo", "-dof", "12",
           "-searchrx", "-90", "90", "-searchry", "-90", "90", "-searchrz", "-90", "90"]
    print(f"[FLIRT] {fb} -> {Path(fixed).name} (cross-modal MI affine)...")
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        print(r.stdout[-1500:]); print(r.stderr[-1500:]); sys.exit("FLIRT failed")
    return warped


def qc(warped):
    w = nib.load(warped).get_fdata()
    t = nib.load(str(TEMPLATE)).get_fdata()
    wm, tm = w > w.mean()*0.1, t > t.mean()*0.1
    dice = 2*(wm & tm).sum() / (wm.sum() + tm.sum() + 1e-9)
    return float(dice)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specimen", default="FB40")
    ap.add_argument("--mm", type=float, default=0.8)
    a = ap.parse_args()
    moving = prep_nissl(a.specimen, a.mm)
    warped = register(a.specimen, str(moving))
    dice = qc(warped)
    print("\n" + "="*56)
    print(f"  REGISTRATION DONE: {a.specimen} -> atlas")
    print(f"  warped: {warped}")
    print(f"  QC Dice(warped-brain, template-brain) = {dice:.3f}")
    print(f"  {'OK (>=0.7)' if dice>=0.7 else 'LOW — inspect; cross-modal reg may need tuning'}")
    print("="*56)
    (OUT / f"{a.specimen}_reg_qc.txt").write_text(f"dice={dice:.4f}\nwarped={warped}\n")


if __name__ == "__main__":
    main()
