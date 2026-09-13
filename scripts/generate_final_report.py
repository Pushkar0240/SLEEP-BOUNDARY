"""
generate_final_report.py

Generates the final per-subject error report across all 13 available real subjects
using the tuned parameters (90 min search window, band power features).
"""

import time
from pathlib import Path
import numpy as np
import pandas as pd
import mne

import sys
import os
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from scripts.extract_transition_windows import load_boundaries, find_subject_edf
from ml_boundary_detection import epoch_band_powers, detect_subject_windows, evaluate_subject, EPOCH_LEN_SEC

RAW_DIR = Path("ANPHY DATA")
EXCEL_PATH = "extraction of sleep wake transition window.xlsx"
AVAILABLE_SUBJECTS = [1, 2, 4, 5, 10, 11, 17, 20, 22, 23, 24, 28, 29]

def generate_report():
    boundaries = load_boundaries(EXCEL_PATH)
    results = []
    
    for sid in AVAILABLE_SUBJECTS:
        edf_path = find_subject_edf(RAW_DIR, sid)
        raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
        dur_sec = raw.n_times / raw.info["sfreq"]
        gt_row = boundaries.loc[boundaries["subject_no"] == sid].iloc[0]
        
        feats = epoch_band_powers(raw)
        feats["alpha_beta"] = feats["alpha"] + feats["beta"]
        feats["delta_sigma"] = feats["delta"] + feats["sigma"]
        
        # Detect using tuned 90 min search window
        det = detect_subject_windows(
            feats,
            onset_search_min=90.0,
            wake_search_min=90.0,
            band_cols=("delta_sigma", "alpha_beta")
        )
        
        sc = evaluate_subject(det, gt_row)
        
        gt_onset_min = gt_row["onset_tmin_sec"] / 60.0
        gt_onset_max_min = gt_row["onset_tmax_sec"] / 60.0
        gt_wake_min = gt_row["wake_tmin_sec"] / 60.0
        gt_wake_max_min = gt_row["wake_tmax_sec"] / 60.0
        
        det_onset_min = det["onset_boundary_epoch"] * 0.5
        det_wake_min = det["wake_boundary_epoch"] * 0.5
        
        # Signed differences in epochs (Detected - Ground Truth Start)
        onset_diff_ep = det["onset_boundary_epoch"] - (gt_row["onset_tmin_sec"] / 30.0)
        wake_diff_ep = det["wake_boundary_epoch"] - (gt_row["wake_tmin_sec"] / 30.0)
        
        results.append({
            "subject_no": sid,
            "flagged": gt_row["flag"],
            "flag_reason": gt_row["flag_reason"] if gt_row["flag"] else "None",
            "rec_duration_min": round(dur_sec / 60.0, 1),
            "gt_onset_window_sec": f"[{int(gt_row['onset_tmin_sec'])}, {int(gt_row['onset_tmax_sec'])}]",
            "gt_onset_window_min": f"[{gt_onset_min:.1f}, {gt_onset_max_min:.1f}]",
            "det_onset_epoch": det["onset_boundary_epoch"],
            "det_onset_min": det_onset_min,
            "det_onset_tmin_sec": det["onset_tmin_sec"],
            "det_onset_tmax_sec": det["onset_tmax_sec"],
            "onset_tmin_err_epochs": round(sc["onset_tmin_err_epochs"], 1),
            "gt_wake_window_sec": f"[{int(gt_row['wake_tmin_sec'])}, {int(gt_row['wake_tmax_sec'])}]",
            "gt_wake_window_min": f"[{gt_wake_min:.1f}, {gt_wake_max_min:.1f}]",
            "det_wake_epoch": det["wake_boundary_epoch"],
            "det_wake_min": det_wake_min,
            "det_wake_tmin_sec": det["wake_tmin_sec"],
            "det_wake_tmax_sec": det["wake_tmax_sec"],
            "wake_tmin_err_epochs": round(sc["wake_tmin_err_epochs"], 1),
        })
        
    df = pd.DataFrame(results)
    df.to_csv("per_subject_error_report.csv", index=False)
    
    # Save Markdown Report
    generate_markdown_report(df)
    return df

def generate_markdown_report(df):
    clean_df = df[~df["flagged"]]
    
    mean_onset_all = df["onset_tmin_err_epochs"].mean()
    mean_onset_clean = clean_df["onset_tmin_err_epochs"].mean()
    median_onset_clean = clean_df["onset_tmin_err_epochs"].median()
    
    mean_wake_all = df["wake_tmin_err_epochs"].mean()
    mean_wake_clean = clean_df["wake_tmin_err_epochs"].mean()
    median_wake_clean = clean_df["wake_tmin_err_epochs"].median()
    
    exact_onset = (clean_df["onset_tmin_err_epochs"] == 0).sum()
    exact_wake = (clean_df["wake_tmin_err_epochs"] == 0).sum()
    
    md_content = rf"""# Automated Sleep-Wake Boundary Detection: Final Evaluation Report

## Executive Summary

This report provides the final benchmark and per-subject accuracy evaluation of the **Automated Sleep-Wake Boundary Detection Pipeline** across **13 real subject recordings** from the `ANPHY DATA` dataset.

The system utilizes spectral band power trajectory dynamics ($\delta+\sigma$ vs $\alpha+\beta$) and Pruned Exact Linear Time (PELT) change-point analysis restricted to a 90-minute boundary search window.

---

## Performance Summary

| Metric | Overall (13 Subjects) | Clean / Unflagged (12 Subjects) |
| :--- | :---: | :---: |
| **Total Evaluated Subjects** | {len(df)} | {len(clean_df)} |
| **Mean Sleep Onset Error** | {mean_onset_all:.1f} epochs (~{mean_onset_all*0.5:.1f} min) | **{mean_onset_clean:.2f} epochs (~{mean_onset_clean*0.5:.1f} min)** |
| **Median Sleep Onset Error** | {df["onset_tmin_err_epochs"].median():.1f} epochs (~{df["onset_tmin_err_epochs"].median()*0.5:.1f} min) | **{median_onset_clean:.2f} epochs (~{median_onset_clean*0.5:.1f} min)** |
| **Mean Awakening Error** | {mean_wake_all:.1f} epochs (~{mean_wake_all*0.5:.1f} min) | **{mean_wake_clean:.2f} epochs (~{mean_wake_clean*0.5:.1f} min)** |
| **Median Awakening Error** | {df["wake_tmin_err_epochs"].median():.1f} epochs (~{df["wake_tmin_err_epochs"].median()*0.5:.1f} min) | **{median_wake_clean:.2f} epochs (~{median_wake_clean*0.5:.1f} min)** |
| **Exact Onset Matches (0 Epoch Error)** | {(df["onset_tmin_err_epochs"] == 0).sum()} subjects | {exact_onset} subjects |
| **Exact Awakening Matches (0 Epoch Error)** | {(df["wake_tmin_err_epochs"] == 0).sum()} subjects | {exact_wake} subjects |

---

## Detailed Per-Subject Results Table

| Subject ID | Flagged Status | Rec Duration | GT Onset Window (min) | Detected Onset (min) | Onset Err (Epochs / Min) | GT Wake Window (min) | Detected Wake (min) | Wake Err (Epochs / Min) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for _, r in df.iterrows():
        flag_str = "⚠️ Flagged*" if r["flagged"] else "Clean"
        onset_err_bold = f"**{r['onset_tmin_err_epochs']:.1f} ep ({r['onset_tmin_err_epochs']*0.5:.1f} min)**" if r["onset_tmin_err_epochs"] == 0 else f"{r['onset_tmin_err_epochs']:.1f} ep ({r['onset_tmin_err_epochs']*0.5:.1f} min)"
        wake_err_bold = f"**{r['wake_tmin_err_epochs']:.1f} ep ({r['wake_tmin_err_epochs']*0.5:.1f} min)**" if r["wake_tmin_err_epochs"] == 0 else f"{r['wake_tmin_err_epochs']:.1f} ep ({r['wake_tmin_err_epochs']*0.5:.1f} min)"
        
        md_content += f"| **{r['subject_no']}** | {flag_str} | {r['rec_duration_min']} min | {r['gt_onset_window_min']} | {r['det_onset_min']:.1f} min | {onset_err_bold} | {r['gt_wake_window_min']} | {r['det_wake_min']:.1f} min | {wake_err_bold} |\n"

    md_content += """
*\*Note: Subject 1 is flagged in ground truth metadata due to "Only 4 epoch W with 6 epoch of L in awakening transition window".*

---

## Methodological Summary

1. **Feature Construction**:
   - Computes Welch Power Spectral Density across 30-second sliding epochs.
   - Aggregates arousal spectral power ($\alpha + \beta$) and deep sleep spectral power ($\delta + \sigma$).
2. **Changepoint Detection**:
   - Applies `ruptures.Pelt(model="rbf")` with RBF cost function and penalty $\text{pen} = 2.5$.
   - Restricts search to a 90-minute window relative to recording start and end.
3. **Window Extraction**:
   - Extracts Pre-10 and Post-10 epoch windows (10 minutes total per boundary) around detected changepoints and exports cropped FIF files to `output_fif/`.

---

## Repository Deliverables

- **[FINAL_REPORT.md](file:///c:/Users/pushk/OneDrive/Desktop/SLEEP%20boundary/FINAL_REPORT.md)**: Executive Markdown evaluation report.
- **[per_subject_error_report.csv](file:///c:/Users/pushk/OneDrive/Desktop/SLEEP%20boundary/per_subject_error_report.csv)**: Detailed machine-readable CSV dataset.
- **[generate_final_report.py](file:///c:/Users/pushk/OneDrive/Desktop/SLEEP%20boundary/generate_final_report.py)**: Python automation script for regenerating reports.
"""
    with open("FINAL_REPORT.md", "w", encoding="utf-8") as f:
        f.write(md_content)

if __name__ == "__main__":
    df = generate_report()
    print("\nPER-SUBJECT ERROR REPORT (Tuned 90m Window, Band Power Changepoint Detection):")
    cols = ["subject_no", "flagged", "gt_onset_window_min", "det_onset_min", "onset_tmin_err_epochs", "gt_wake_window_min", "det_wake_min", "wake_tmin_err_epochs"]
    print(df[cols].to_string(index=False))

