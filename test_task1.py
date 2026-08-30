"""
test_task1.py

Task 1 verification script:
Run epoch_band_powers() + detect_subject_windows() on 2-3 real subjects (EPCTL01, EPCTL02, EPCTL05)
to confirm feature extraction and changepoint detection behave sensibly on real signal.
"""

import time
from pathlib import Path
import numpy as np
import pandas as pd
import mne

from scripts.extract_transition_windows import load_boundaries, find_subject_edf
from ml_boundary_detection import epoch_band_powers, detect_subject_windows, BANDS, EPOCH_LEN_SEC

RAW_DIR = Path("ANPHY DATA")
EXCEL_PATH = "extraction of sleep wake transition window.xlsx"

def run_task1_on_subjects(subject_nos=[1, 2, 5]):
    boundaries = load_boundaries(EXCEL_PATH)
    
    for sid in subject_nos:
        print(f"\n==========================================")
        print(f"Testing Subject {sid}...")
        print(f"==========================================")
        
        t0 = time.time()
        edf_path = find_subject_edf(RAW_DIR, sid)
        print(f"EDF path: {edf_path}")
        
        # Load raw with preload=False
        raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
        duration_sec = raw.n_times / raw.info["sfreq"]
        print(f"Raw info: sfreq={raw.info['sfreq']} Hz, n_channels={len(raw.ch_names)}, duration={duration_sec:.1f} s ({duration_sec/60:.1f} min)")
        
        # Ground truth boundaries for this subject
        gt_row = boundaries.loc[boundaries["subject_no"] == sid].iloc[0]
        print(f"Ground Truth:")
        print(f"  Onset window: {gt_row['onset_tmin_sec']} s ({gt_row['onset_tmin_sec']/60:.1f} min) - {gt_row['onset_tmax_sec']} s ({gt_row['onset_tmax_sec']/60:.1f} min)")
        print(f"  Wake window:  {gt_row['wake_tmin_sec']} s ({gt_row['wake_tmin_sec']/60:.1f} min) - {gt_row['wake_tmax_sec']} s ({gt_row['wake_tmax_sec']/60:.1f} min)")
        print(f"  Flagged: {gt_row['flag']} ({gt_row['flag_reason']})")
        
        # Pick EEG channels and load data
        eeg_picks = mne.pick_types(raw.info, eeg=True, eog=False, ecg=False, emg=False)
        if len(eeg_picks) > 0:
            raw_eeg = raw.copy().pick(eeg_picks)
        else:
            raw_eeg = raw.copy()
            
        t_feat0 = time.time()
        features = epoch_band_powers(raw_eeg)
        t_feat = time.time() - t_feat0
        print(f"Extracted features for {len(features)} epochs in {t_feat:.2f} s")
        print("Feature stats (mean log-power per band):")
        print(features[list(BANDS.keys())].mean().to_dict())
        
        # Run changepoint detection with current defaults vs wide search window
        print("\n--- Testing detect_subject_windows ---")
        gt_onset_min = gt_row['onset_tmin_sec'] / 60.0
        
        # Test 1: default 20 min search window
        det_def = detect_subject_windows(features, onset_search_min=20.0, wake_search_min=20.0)
        print(f"Default search (20 min onset / 20 min wake):")
        print(f"  Detected Onset boundary: epoch {det_def['onset_boundary_epoch']} ({det_def['onset_boundary_epoch']*30} s, {det_def['onset_boundary_epoch']*0.5:.1f} min)")
        print(f"  Detected Wake boundary:  epoch {det_def['wake_boundary_epoch']} ({det_def['wake_boundary_epoch']*30} s, {det_def['wake_boundary_epoch']*0.5:.1f} min)")
        
        # Test 2: Wide search window based on full recording / ground truth range
        wide_onset_search = max(60.0, gt_onset_min + 20.0)
        wide_wake_search = max(60.0, (duration_sec - gt_row['wake_tmin_sec'])/60.0 + 20.0)
        det_wide = detect_subject_windows(features, onset_search_min=wide_onset_search, wake_search_min=wide_wake_search)
        print(f"Wide search ({wide_onset_search:.1f} min onset / {wide_wake_search:.1f} min wake):")
        print(f"  Detected Onset boundary: epoch {det_wide['onset_boundary_epoch']} ({det_wide['onset_boundary_epoch']*30} s, {det_wide['onset_boundary_epoch']*0.5:.1f} min)")
        print(f"  Detected Wake boundary:  epoch {det_wide['wake_boundary_epoch']} ({det_wide['wake_boundary_epoch']*30} s, {det_wide['wake_boundary_epoch']*0.5:.1f} min)")

if __name__ == "__main__":
    run_task1_on_subjects()
