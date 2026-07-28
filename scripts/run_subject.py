import os
import sys
import numpy as np
import pandas as pd
import mne
import glob
import matplotlib.pyplot as plt

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)
from src.data_loader import load_boundary_data

# ==========================================
# CONFIGURATION
# ==========================================
# Paper specifies: 30s epochs, but we use 5s with 2.5s overlap for finer resolution
EPOCH_SEC = 5.0
OVERLAP_SEC = 2.5
BANDS = {
    'Delta': (0.5, 4.0),
    'Theta': (4.0, 8.0),
    'Alpha': (8.0, 13.0),
    'Beta': (13.0, 30.0),
    'Gamma': (30.0, 45.0),
    'Ripple': (80.0, 150.0)
}

def process_subject(subj, edf_path, annot_path, start_time, end_time, manual_marker):
    print(f"Loading EDF: {edf_path}")
    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
    
    print(f"Cropping data to Awakening Window: {start_time}s - {end_time}s")
    tmax_safe = min(end_time, raw.times[-1])
    raw.crop(tmin=start_time, tmax=tmax_safe)
    
    print("Loading data into RAM for filtering...")
    raw.load_data(verbose=False)
    
    print("Applying filters (0.3 - 150 Hz)...")
    raw.filter(l_freq=0.3, h_freq=150.0, fir_design='firwin', verbose=False)
    raw.notch_filter(freqs=[60, 120], verbose=False)
    
    print("Extracting features (Gamma & Ripple)...")
    channels_to_use = ['C3', 'C4', 'Cz']
    avail_chans = [ch for ch in channels_to_use if ch in raw.ch_names]
    if not avail_chans:
        avail_chans = raw.ch_names[:3] 
        
    # NOTE: pick_channels() is a legacy function in newer MNE, using raw.pick() if available
    try:
        raw.pick(avail_chans)
    except AttributeError:
        raw.pick_channels(avail_chans)
    
    data = raw.get_data()
    fs = raw.info['sfreq']
    
    from scipy.signal import welch
    
    epoch_samples = int(EPOCH_SEC * fs)
    step_samples = int((EPOCH_SEC - OVERLAP_SEC) * fs)
    
    n_epochs = (data.shape[1] - epoch_samples) // step_samples + 1
    
    gamma_power = []
    ripple_power = []
    
    for i in range(n_epochs):
        start_idx = i * step_samples
        epoch_data = data[:, start_idx:start_idx+epoch_samples]
        
        freqs, psd = welch(epoch_data, fs, nperseg=int(fs))
        
        gamma_idx = np.logical_and(freqs >= 30, freqs <= 45)
        gamma_power.append(np.mean(psd[:, gamma_idx]))
        
        ripple_idx = np.logical_and(freqs >= 80, freqs <= 150)
        ripple_power.append(np.mean(psd[:, ripple_idx]))
        
    gamma_smoothed = pd.Series(gamma_power).rolling(window=5, center=True).mean().bfill().ffill().values
    ripple_smoothed = pd.Series(ripple_power).rolling(window=5, center=True).mean().bfill().ffill().values
    
    print("Predicting Boundary (Change Point Detection)...")
    gamma_diff = np.abs(np.diff(gamma_smoothed, prepend=gamma_smoothed[0]))
    ripple_diff = np.abs(np.diff(ripple_smoothed, prepend=ripple_smoothed[0]))
    
    combined_signal = gamma_diff + ripple_diff
    boundary_idx = np.argmax(combined_signal)
    
    boundary_time = start_time + (boundary_idx * (EPOCH_SEC - OVERLAP_SEC))
    
    print("========================================")
    print(f"Subject: {subj}")
    print(f"Manual Boundary Marker: {manual_marker} s")
    print(f"Predicted ML Boundary:  {boundary_time} s")
    print(f"Absolute Error:         {abs(boundary_time - manual_marker):.2f} seconds")
    print("========================================")
    
    plt.figure(figsize=(12, 6))
    time_axis = np.linspace(start_time, tmax_safe, len(gamma_smoothed))
    
    plt.plot(time_axis, gamma_smoothed / np.max(gamma_smoothed), label='Gamma Trajectory (Normalized)')
    plt.plot(time_axis, ripple_smoothed / np.max(ripple_smoothed), label='Ripple Trajectory (Normalized)')
    
    plt.axvline(x=manual_marker, color='red', linestyle='--', label='Manual Boundary (Ground Truth)')
    plt.axvline(x=boundary_time, color='green', linestyle='-', linewidth=2, label='Predicted ML Boundary')
    
    plt.title(f"Sleep-Wake Boundary Detection ({subj} Awakening)")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Normalized Spectral Power")
    plt.legend()
    
    plot_dir = os.path.join(project_root, "boundary_plots")
    os.makedirs(plot_dir, exist_ok=True)
    plot_path = os.path.join(plot_dir, f"{subj}_boundary_plot.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"Plot saved to {plot_path}\n")

def main():
    excel_path = os.path.join(project_root, "extraction of sleep wake transition window.xlsx")
    boundary_info = load_boundary_data(excel_path)
    
    subjects = ['EPCTL01', 'EPCTL02', 'EPCTL04', 'EPCTL05', 'EPCTL10', 'EPCTL11', 'EPCTL17', 'EPCTL20', 'EPCTL22', 'EPCTL23', 'EPCTL24', 'EPCTL28', 'EPCTL29']
    
    for subj in subjects:
        print(f"Processing {subj}...")
        anphy_data_dir = os.path.join(project_root, "ANPHY DATA")
        
        edf_search = glob.glob(os.path.join(anphy_data_dir, subj, "**", "*.edf"), recursive=True)
        if edf_search:
            edf_path = edf_search[0]
        else:
            print(f"WARNING: Could not find EDF for {subj}. Skipping.\n")
            continue
            
        annot_path = "" # Not needed for inference since we use manual_marker directly
            
        subj_info = next((item for item in boundary_info if item["subject_id"] == subj), None)
        if subj_info is None:
            print(f"WARNING: No boundary info in Excel for {subj}. Skipping.\n")
            continue
            
        start_time = subj_info.get('aw_window_start')
        end_time = subj_info.get('aw_window_end')
        manual_marker = subj_info.get('aw_marker')
        
        if pd.isna(start_time) or pd.isna(end_time) or pd.isna(manual_marker):
            print(f"WARNING: Missing AW timestamps for {subj}. Skipping.\n")
            continue
            
        try:
            process_subject(subj, edf_path, annot_path, start_time, end_time, manual_marker)
        except Exception as e:
            print(f"Error processing {subj}: {e}\n")

if __name__ == "__main__":
    main()
