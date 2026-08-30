"""
tune_pipeline.py

Systematic parameter sweep to optimize onset_search_min, wake_search_min,
and band-power feature combinations for classical ML sleep boundary detection.
"""

import time
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from scripts.extract_transition_windows import load_boundaries, find_subject_edf
from ml_boundary_detection import epoch_band_powers, detect_subject_windows, evaluate_subject, EPOCH_LEN_SEC

RAW_DIR = Path("ANPHY DATA")
EXCEL_PATH = "extraction of sleep wake transition window.xlsx"
AVAILABLE_SUBJECTS = [1, 2, 4, 5, 10, 11, 17, 20, 22, 23, 24, 28, 29]

def load_all_features():
    print("Pre-computing features for all 13 subjects...")
    boundaries = load_boundaries(EXCEL_PATH)
    features_dict = {}
    gt_dict = {}
    
    for sid in AVAILABLE_SUBJECTS:
        t0 = time.time()
        edf_path = find_subject_edf(RAW_DIR, sid)
        raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
        dur_sec = raw.n_times / raw.info["sfreq"]
        
        feats = epoch_band_powers(raw)
        
        # Add derived ratio feature: sleep_index = (delta + sigma) - (alpha + beta)
        feats["sleep_ratio"] = (feats["delta"] + feats["sigma"]) - (feats["alpha"] + feats["beta"])
        feats["alpha_beta"] = feats["alpha"] + feats["beta"]
        feats["delta_sigma"] = feats["delta"] + feats["sigma"]
        
        gt_row = boundaries.loc[boundaries["subject_no"] == sid].iloc[0]
        features_dict[sid] = (feats, dur_sec)
        gt_dict[sid] = gt_row
        print(f"  Subject {sid:02d} features ready ({len(feats)} epochs, {time.time()-t0:.1f}s)")
        
    return features_dict, gt_dict

def test_config(features_dict, gt_dict, onset_search_min, wake_search_min, band_cols):
    scores = []
    for sid in AVAILABLE_SUBJECTS:
        feats, dur_sec = features_dict[sid]
        gt_row = gt_dict[sid]
        
        det = detect_subject_windows(
            feats,
            onset_search_min=onset_search_min,
            wake_search_min=wake_search_min,
            band_cols=band_cols
        )
        sc = evaluate_subject(det, gt_row)
        sc["subject_no"] = sid
        scores.append(sc)
        
    df_sc = pd.DataFrame(scores)
    mean_onset_err = df_sc["onset_tmin_err_epochs"].mean()
    median_onset_err = df_sc["onset_tmin_err_epochs"].median()
    mean_wake_err = df_sc["wake_tmin_err_epochs"].mean()
    median_wake_err = df_sc["wake_tmin_err_epochs"].median()
    
    return {
        "onset_search_min": onset_search_min,
        "wake_search_min": wake_search_min,
        "features": ",".join(band_cols),
        "mean_onset_err_ep": round(mean_onset_err, 2),
        "median_onset_err_ep": round(median_onset_err, 2),
        "mean_wake_err_ep": round(mean_wake_err, 2),
        "median_wake_err_ep": round(median_wake_err, 2),
        "total_err_ep": round(mean_onset_err + mean_wake_err, 2),
    }

def main():
    features_dict, gt_dict = load_all_features()
    
    search_windows = [30.0, 45.0, 60.0, 90.0, 120.0, 150.0]
    feature_sets = [
        ("delta", "theta", "alpha", "sigma", "beta"),
        ("delta", "alpha", "sigma", "beta"),
        ("delta", "sigma"),
        ("sleep_ratio",),
        ("delta_sigma", "alpha_beta"),
    ]
    
    sweep_results = []
    print("\nRunning parameter grid search...")
    for win in search_windows:
        for fset in feature_sets:
            res = test_config(features_dict, gt_dict, onset_search_min=win, wake_search_min=win, band_cols=fset)
            sweep_results.append(res)
            
    df_sweep = pd.DataFrame(sweep_results)
    df_sweep = df_sweep.sort_values("total_err_ep")
    print("\nTOP 10 CONFIGURATIONS BY LOWEST COMBINED ERROR:")
    print(df_sweep.head(10).to_string(index=False))

if __name__ == "__main__":
    main()
