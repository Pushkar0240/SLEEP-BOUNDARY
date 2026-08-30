"""
save_cropped_fif.py

Saves the ML-detected onset and awakening transition windows per subject as .fif files
using crop_window() from extract_transition_windows.py.
"""

import time
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from scripts.extract_transition_windows import crop_window, find_subject_edf
from ml_boundary_detection import epoch_band_powers, detect_subject_windows

RAW_DIR = Path("ANPHY DATA")
OUT_DIR = Path("output_fif")
EXCEL_PATH = "extraction of sleep wake transition window.xlsx"
AVAILABLE_SUBJECTS = [1, 2, 4, 5, 10, 11, 17, 20, 22, 23, 24, 28, 29]

def save_all_fif():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"\nBulk saving ML-cropped transition windows (.fif) to {OUT_DIR.absolute()}...")
    
    for sid in AVAILABLE_SUBJECTS:
        t0 = time.time()
        edf_path = find_subject_edf(RAW_DIR, sid)
        raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
        
        feats = epoch_band_powers(raw)
        feats["alpha_beta"] = feats["alpha"] + feats["beta"]
        feats["delta_sigma"] = feats["delta"] + feats["sigma"]
        
        det = detect_subject_windows(
            feats,
            onset_search_min=90.0,
            wake_search_min=90.0,
            band_cols=("delta_sigma", "alpha_beta")
        )
        
        subj_out = OUT_DIR / f"sub-{sid:02d}"
        subj_out.mkdir(parents=True, exist_ok=True)
        
        # Crop windows from raw EDF
        onset_raw = crop_window(raw, det["onset_tmin_sec"], det["onset_tmax_sec"])
        wake_raw = crop_window(raw, det["wake_tmin_sec"], det["wake_tmax_sec"])
        
        if onset_raw is not None:
            onset_fif_path = subj_out / "onset_transition_raw.fif"
            onset_raw.save(onset_fif_path, overwrite=True, verbose="ERROR")
            print(f"Subject {sid:02d} onset FIF saved: {onset_fif_path}")
            
        if wake_raw is not None:
            wake_fif_path = subj_out / "awakening_transition_raw.fif"
            wake_raw.save(wake_fif_path, overwrite=True, verbose="ERROR")
            print(f"Subject {sid:02d} wake FIF saved:  {wake_fif_path}")
            
        print(f"Subject {sid:02d} saved in {time.time()-t0:.1f}s")
        
    print("\nAll FIF files successfully generated and saved!")

if __name__ == "__main__":
    save_all_fif()
