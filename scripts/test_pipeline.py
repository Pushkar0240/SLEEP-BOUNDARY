import os
import sys

# Add the project root to the python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from configs.config import ProjectConfig
from src.preprocessing import preprocess_subject
from src.data_loader import load_boundary_data
from src.features import extract_all_features, extract_trajectory_features

def main():
    print("="*50)
    print("TESTING PIPELINE ON SUBJECT 2")
    print("="*50)

    # 1. Load Config
    config = ProjectConfig()
    
    # Update paths to point to the local data
    data_dir = os.path.join(project_root, "ANPHY DATA")
    edf_path = os.path.join(data_dir, "EPCTL02", "EPCTL02.edf")
    annotation_path = os.path.join(data_dir, "EPCTL02", "test2.txt")
    xlsx_path = os.path.join(project_root, "extraction of sleep wake transition window.xlsx")

    # 2. Load Boundary Data
    print("\n[1] Loading boundary data from Excel...")
    boundaries = load_boundary_data(xlsx_path)
    
    # Find Subject 2
    subj_boundary = next((b for b in boundaries if "02" in b['subject_id']), None)
    if not subj_boundary:
        print("Error: Could not find boundary data for Subject 2")
        return
    
    print(f"Found boundaries for {subj_boundary['subject_id']}:")
    print(f"  Sleep Onset Window: {subj_boundary['so_window_start']}s to {subj_boundary['so_window_end']}s")
    print(f"  Awakening Window: {subj_boundary['aw_window_start']}s to {subj_boundary['aw_window_end']}s")

    # 3. Preprocessing
    print("\n[2] Running preprocessing pipeline (Filter, Artifact Rejection, Epoching)...")
    try:
        # We need to install mne if it's not installed
        # preprocess_subject might need adjustment depending on how it was written
        windows = preprocess_subject(
            subject_id=subj_boundary['subject_id'],
            edf_path=edf_path,
            annotation_path=annotation_path,
            boundary_info=subj_boundary,
            config=config
        )
        print("Preprocessing complete!")
        print(f"Extracted {len(windows)} windows (SO/AW).")
        
        # 4. Feature Extraction
        print("\n[3] Extracting features...")
        for window_type, window_data in windows.items():
            print(f"\nProcessing {window_type} window...")
            epochs = window_data['epochs']  # shape: (n_epochs, n_channels, n_samples)
            fs = config.sampling_rate
            
            features, feature_names = extract_all_features(epochs, fs, config)
            features = extract_trajectory_features(features, config)
            
            print(f"  Extracted {features.shape[1]} features for {features.shape[0]} epochs.")
            
    except Exception as e:
        print(f"\nError during pipeline execution: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
