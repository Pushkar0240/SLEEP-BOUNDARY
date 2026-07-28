"""
run_full_benchmark.py

Full pipeline benchmark across all available ANPHY EEG recordings:
1. Feature extraction using fast chunked epoch_band_powers()
2. Changepoint detection using detect_subject_windows()
3. Evaluation against manual ground truth Excel sheet (load_boundaries)
4. Reporting per-subject error in epochs and seconds for onset_tmin/tmax and wake_tmin/tmax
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

def run_benchmark(onset_search_min=150.0, wake_search_min=150.0, band_cols=("delta", "theta", "alpha", "sigma", "beta")):
    boundaries = load_boundaries(EXCEL_PATH)
    results = []
    
    print(f"\n========================================================")
    print(f"RUNNING BENCHMARK ACROSS {len(AVAILABLE_SUBJECTS)} SUBJECTS")
    print(f"Search parameters: onset_search_min={onset_search_min}m, wake_search_min={wake_search_min}m")
    print(f"Features used: {band_cols}")
    print(f"========================================================\n")
    
    for sid in AVAILABLE_SUBJECTS:
        t0 = time.time()
        try:
            edf_path = find_subject_edf(RAW_DIR, sid)
            raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
        except Exception as e:
            print(f"Subject {sid:02d}: ERROR loading EDF - {e}")
            continue
            
        dur_sec = raw.n_times / raw.info["sfreq"]
        dur_min = dur_sec / 60.0
        
        # Ground truth row
        gt_row = boundaries.loc[boundaries["subject_no"] == sid].iloc[0]
        
        # Feature extraction
        features = epoch_band_powers(raw)
        
        # Changepoint detection
        detected = detect_subject_windows(
            features, 
            onset_search_min=onset_search_min, 
            wake_search_min=wake_search_min,
            band_cols=band_cols
        )
        
        # Evaluation against manual ground truth
        score = evaluate_subject(detected, gt_row)
        
        # Compute raw epoch differences (detected - manual) to see directional bias (+ = late, - = early)
        gt_onset_marker_epoch = gt_row["onset_marker_sec"] / EPOCH_LEN_SEC if pd.notna(gt_row["onset_marker_sec"]) else (gt_row["onset_tmin_sec"] + 300) / EPOCH_LEN_SEC
        gt_wake_marker_epoch = gt_row["wake_marker_sec"] / EPOCH_LEN_SEC if pd.notna(gt_row["wake_marker_sec"]) else (gt_row["wake_tmin_sec"] + 300) / EPOCH_LEN_SEC
        
        onset_diff_epochs = detected["onset_boundary_epoch"] - gt_onset_marker_epoch
        wake_diff_epochs = detected["wake_boundary_epoch"] - gt_wake_marker_epoch
        
        elapsed = time.time() - t0
        
        res_row = {
            "subject_no": sid,
            "duration_min": round(dur_min, 1),
            "flagged": gt_row["flag"],
            "flag_reason": gt_row["flag_reason"] if gt_row["flag"] else "",
            # Manual Ground Truth
            "gt_onset_min": round(gt_row["onset_tmin_sec"]/60.0, 1),
            "gt_onset_marker_min": round(gt_row["onset_marker_sec"]/60.0, 1) if pd.notna(gt_row["onset_marker_sec"]) else None,
            "gt_wake_min": round(gt_row["wake_tmin_sec"]/60.0, 1),
            "gt_wake_marker_min": round(gt_row["wake_marker_sec"]/60.0, 1) if pd.notna(gt_row["wake_marker_sec"]) else None,
            # Detected Boundaries
            "det_onset_epoch": detected["onset_boundary_epoch"],
            "det_onset_min": round(detected["onset_boundary_epoch"] * 0.5, 1),
            "det_wake_epoch": detected["wake_boundary_epoch"],
            "det_wake_min": round(detected["wake_boundary_epoch"] * 0.5, 1),
            # Absolute Errors in Epochs
            "onset_tmin_err": round(score["onset_tmin_err_epochs"], 1) if score["onset_tmin_err_epochs"] is not None else None,
            "onset_tmax_err": round(score["onset_tmax_err_epochs"], 1) if score["onset_tmax_err_epochs"] is not None else None,
            "wake_tmin_err": round(score["wake_tmin_err_epochs"], 1) if score["wake_tmin_err_epochs"] is not None else None,
            "wake_tmax_err": round(score["wake_tmax_err_epochs"], 1) if score["wake_tmax_err_epochs"] is not None else None,
            # Signed Difference (epochs)
            "onset_bias_epochs": round(onset_diff_epochs, 1),
            "wake_bias_epochs": round(wake_diff_epochs, 1),
            "proc_time_sec": round(elapsed, 1),
        }
        results.append(res_row)
        print(f"Subject {sid:02d} | Onset GT: {res_row['gt_onset_min']}m -> Det: {res_row['det_onset_min']}m (Err: {res_row['onset_tmin_err']} ep) | Wake GT: {res_row['gt_wake_min']}m -> Det: {res_row['det_wake_min']}m (Err: {res_row['wake_tmin_err']} ep) | Time: {elapsed:.1f}s")
        
    df_res = pd.DataFrame(results)
    return df_res

if __name__ == "__main__":
    df = run_benchmark(onset_search_min=150.0, wake_search_min=150.0)
    print("\n========================================================")
    print("SUMMARY RESULTS TABLE (All 13 subjects)")
    print("========================================================")
    cols = ["subject_no", "flagged", "gt_onset_min", "det_onset_min", "onset_bias_epochs", "gt_wake_min", "det_wake_min", "wake_bias_epochs", "onset_tmin_err", "wake_tmin_err"]
    print(df[cols].to_string(index=False))
