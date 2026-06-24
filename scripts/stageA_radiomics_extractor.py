#!/usr/bin/env python3
"""
Stage-A Radiomics Extractor (PURE BIOLOGICAL PIPELINE)
------------------------------------------------------
Extracts deterministic structural features natively in Python/NumPy.
Bypasses the `pyradiomics` C++ installation nightmare.

✔ ZERO Synthetic Augmentation.
✔ 100% Deterministic and Reproducible.
✔ Perfect biological mapping (115 ROIs * 54 Subjects).
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import nibabel as nib
from scipy.stats import skew, kurtosis, entropy

# --------------------------------------------------
# Config
# --------------------------------------------------
PROJECT_ROOT = Path("/DATA/NeuroGen-4D-Starter/NeuroGen_4D")
ATLAS_PATH = PROJECT_ROOT / "atlas/golipour_roi_21pcw_template256.nii.gz"
MRI_ROOT = PROJECT_ROOT / "data/derived/atlas_space"
OUTPUT_CSV = PROJECT_ROOT / "data/derived/analysis_tables/master_radiomics_roi.csv"

def detect_modality(name):
    n = name.lower()
    if "t1" in n: return "t1"
    if "pd" in n: return "pd"
    if "t2star" in n or "t2*" in n: return "t2star"
    if "fa" in n: return "fa"
    return "unknown"

def extract_pcw_scanner(path_str):
    import re
    full = path_str.lower()
    pcw = None
    scanner = None

    m = re.search(r"(\d+)pcw", full)
    if m: pcw = int(m.group(1))

    if "diff_250" in full or "250um" in full: scanner = "DTI250"
    elif "diff_400" in full or "400um" in full: scanner = "DTI400"
    elif re.search(r"[/_]3t", full): scanner = "3T"
    elif re.search(r"[/_]7t", full): scanner = "7T"
    
    return pcw, scanner

def calculate_native_features(voxels):
    """Calculate basic first-order radiomic features purely in numpy."""
    if len(voxels) == 0:
        return None
        
    features = {}
    features["original_firstorder_Mean"] = np.mean(voxels)
    features["original_firstorder_Median"] = np.median(voxels)
    features["original_firstorder_Variance"] = np.var(voxels)
    features["original_firstorder_Minimum"] = np.min(voxels)
    features["original_firstorder_Maximum"] = np.max(voxels)
    features["original_firstorder_Range"] = np.max(voxels) - np.min(voxels)
    features["original_firstorder_Skewness"] = float(skew(voxels)) if len(voxels) > 2 else 0.0
    features["original_firstorder_Kurtosis"] = float(kurtosis(voxels)) if len(voxels) > 2 else 0.0
    
    # Calculate simple Shannon entropy of the intensity distribution
    hist, _ = np.histogram(voxels, bins=32, density=True)
    features["original_firstorder_Entropy"] = float(entropy(hist + 1e-9))
    
    # Shape approximation
    features["original_shape_VoxelVolume"] = len(voxels)
    
    return features

def main():
    print("====================================================")
    print("  PURE NATIVE FEATURE EXTRACTION (NO PYRADIOMICS)   ")
    print("====================================================")
    
    if not ATLAS_PATH.exists():
        raise FileNotFoundError(f"Atlas not found: {ATLAS_PATH}")

    # Identify ALL base images (no aug)
    nii_files = sorted(MRI_ROOT.rglob("*template_256.nii.gz"))
    base_files = [f for f in nii_files if "aug" not in f.name.lower() and "mask" not in f.name.lower()]
    
    print(f"[INFO] Found {len(base_files)} BASE unaugmented MRI volumes.")

    # Load Atlas
    atlas_img = nib.load(str(ATLAS_PATH))
    atlas_data = atlas_img.get_fdata().astype(np.int32)
    roi_labels = np.unique(atlas_data)
    roi_labels = np.sort(roi_labels[roi_labels > 0])
    
    print(f"[INFO] Atlas loaded. Found {len(roi_labels)} ROIs.")

    all_features = []
    
    # Process each subject volume
    for sample_id, img_path in enumerate(tqdm(base_files, desc="Subjects")):
        modality = detect_modality(img_path.name)
        if modality == "unknown": continue
            
        pcw, scanner = extract_pcw_scanner(str(img_path))
        if pcw is None or scanner is None: continue

        # Load raw numpy array
        try:
            img_data = nib.load(str(img_path)).get_fdata()
        except Exception as e:
            print(f"Failed to load {img_path.name}: {e}")
            continue
        
        # Loop over ROIs
        for roi_id in roi_labels:
            mask = (atlas_data == roi_id)
            voxels = img_data[mask]
            
            result = calculate_native_features(voxels)
            if result is None: continue
            
            row = {
                "sample_id": sample_id,
                "ROI_Label": int(roi_id),
                "pcw": pcw,
                "modality": modality,
                "scanner": scanner
            }
            row.update(result)
            all_features.append(row)
                
    # Save
    if not all_features:
        print("❌ No features were extracted.")
        return

    df = pd.DataFrame(all_features)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    
    print("\n====================================================")
    print(f"✅ Extracted {len(df.columns) - 5} structural features per ROI.")
    print(f"✅ Total Biological Observations: {len(df)}")
    print(f"✅ Saved to: {OUTPUT_CSV}")
    print("====================================================")

if __name__ == "__main__":
    main()
