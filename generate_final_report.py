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

from extract_transition_windows import load_boundaries, find_subject_edf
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
    return df

if __name__ == "__main__":
    df = generate_report()
    print("\nPER-SUBJECT ERROR REPORT (Tuned 90m Window, Band Power Changepoint Detection):")
    cols = ["subject_no", "flagged", "gt_onset_window_min", "det_onset_min", "onset_tmin_err_epochs", "gt_wake_window_min", "det_wake_min", "wake_tmin_err_epochs"]
    print(df[cols].to_string(index=False))
