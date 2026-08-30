import os
import torch
import numpy as np
import pandas as pd
import mne
from torch.utils.data import DataLoader, Dataset
from scipy.signal import welch
from src.data_loader import load_boundary_data

class RealSleepDataset(Dataset):
    def __init__(self, data_list):
        self.data_list = data_list

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        item = self.data_list[idx]
        features = torch.tensor(item['features'], dtype=torch.float32)
        labels = torch.tensor(item['labels'], dtype=torch.long)
        return features, labels, item['subject_id'], item['transition_type'], item['start_time'], item['end_time'], item['manual_marker']

def process_subject_edf(subject_id, edf_path, start_time, end_time, manual_marker, transition_type='sleep_to_wake'):
    print(f"Loading EDF: {edf_path}")
    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
    
    # If the provided start/end times are beyond the recording, crop will fail. Safe crop:
    tmax = min(end_time, raw.times[-1])
    raw.crop(tmin=start_time, tmax=tmax)
    raw.load_data(verbose=False)
    raw.filter(l_freq=0.3, h_freq=150.0, fir_design='firwin', verbose=False)
    raw.notch_filter(freqs=[60, 120], verbose=False)
    
    channels_to_use = ['C3', 'C4', 'Cz']
    avail_chans = [ch for ch in channels_to_use if ch in raw.ch_names]
    if not avail_chans:
        avail_chans = raw.ch_names[:3]
        
    raw.pick_channels(avail_chans)
    
    data = raw.get_data()
    fs = raw.info['sfreq']
    
    epoch_sec = 5.0
    overlap_sec = 2.5
    epoch_samples = int(epoch_sec * fs)
    step_samples = int((epoch_sec - overlap_sec) * fs)
    
    n_epochs = (data.shape[1] - epoch_samples) // step_samples + 1
    
    gamma_power = []
    ripple_power = []
    labels = []
    
    for i in range(n_epochs):
        start_idx = i * step_samples
        epoch_data = data[:, start_idx:start_idx+epoch_samples]
        
        freqs, psd = welch(epoch_data, fs, nperseg=int(fs))
        
        gamma_idx = np.logical_and(freqs >= 30, freqs <= 45)
        gamma_power.append(np.mean(psd[:, gamma_idx]))
        
        ripple_idx = np.logical_and(freqs >= 80, freqs <= 150)
        ripple_power.append(np.mean(psd[:, ripple_idx]))
        
        # Determine label based on manual marker
        epoch_time = start_time + (i * (epoch_sec - overlap_sec))
        if epoch_time < manual_marker:
            labels.append(0) # Before transition
        else:
            labels.append(2) # After transition
            
    # Smooth the features
    gamma_smoothed = pd.Series(gamma_power).rolling(window=5, center=True).mean().bfill().ffill().values
    ripple_smoothed = pd.Series(ripple_power).rolling(window=5, center=True).mean().bfill().ffill().values
    
    # Feature matrix: shape (seq_len, num_features)
    features = np.column_stack((gamma_smoothed, ripple_smoothed))
    labels = np.array(labels)
    
    return {
        'features': features,
        'labels': labels,
        'subject_id': subject_id,
        'transition_type': transition_type,
        'start_time': start_time,
        'end_time': end_time,
        'manual_marker': manual_marker
    }

def get_real_data_loader(config, val_subject="EPCTL29"):
    print("Generating real multi-subject data loader...")
    
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    excel_path = getattr(getattr(config, 'paths', None), 'boundary_info_path', None)
    if not excel_path or not os.path.exists(excel_path):
        excel_path = os.path.join(project_root, "data", "ground_truth", "extraction of sleep wake transition window.xlsx")
    if not os.path.exists(excel_path):
        excel_path = os.path.join(project_root, "extraction of sleep wake transition window.xlsx")
        
    boundary_info = load_boundary_data(excel_path)
    
    train_data = []
    val_data = []
    num_features = 2
    
    subjects = ['EPCTL01', 'EPCTL02', 'EPCTL04', 'EPCTL05', 'EPCTL10', 'EPCTL11', 'EPCTL17', 'EPCTL20', 'EPCTL22', 'EPCTL23', 'EPCTL24', 'EPCTL28', 'EPCTL29']
    
    anphy_data_dir = getattr(getattr(config, 'paths', None), 'data_dir', None)
    if not anphy_data_dir or not os.path.exists(anphy_data_dir):
        anphy_data_dir = os.path.join(project_root, "data", "raw")
    if not os.path.exists(anphy_data_dir):
        anphy_data_dir = os.path.join(project_root, "ANPHY DATA")

    for subj in subjects:
        import glob
        edf_search = glob.glob(os.path.join(anphy_data_dir, subj, "**", "*.edf"), recursive=True)
        if edf_search:
            edf_path = edf_search[0]
        else:
            print(f"WARNING: Could not find EDF for {subj} in {anphy_data_dir}. Skipping.")
            continue
            
        subj_info = next((item for item in boundary_info if item["subject_id"] == subj), None)
        if subj_info is None:
            print(f"WARNING: No boundary info in Excel for {subj}. Skipping.")
            continue
            
        # Use Awakening Window for testing transition
        aw_start = subj_info.get('aw_window_start')
        aw_end = subj_info.get('aw_window_end')
        aw_marker = subj_info.get('aw_marker')
        
        if not (pd.isna(aw_start) or pd.isna(aw_end) or pd.isna(aw_marker)):
            try:
                extracted = process_subject_edf(subj, edf_path, aw_start, aw_end, aw_marker, transition_type='sleep_to_wake')
                if subj == val_subject:
                    val_data.append(extracted)
                else:
                    train_data.append(extracted)
            except Exception as e:
                print(f"Failed to process AW for {subj}: {e}")
        else:
            print(f"WARNING: Missing AW timestamps for {subj}. Skipping AW.")

        so_start = subj_info.get('so_window_start')
        so_end = subj_info.get('so_window_end')
        so_marker = subj_info.get('so_marker')
        
        if not (pd.isna(so_start) or pd.isna(so_end) or pd.isna(so_marker)):
            try:
                extracted = process_subject_edf(subj, edf_path, so_start, so_end, so_marker, transition_type='wake_to_sleep')
                if subj == val_subject:
                    val_data.append(extracted)
                else:
                    train_data.append(extracted)
            except Exception as e:
                print(f"Failed to process SO for {subj}: {e}")
        else:
            print(f"WARNING: Missing SO timestamps for {subj}. Skipping SO.")
            
    train_dataset = RealSleepDataset(train_data)
    val_dataset = RealSleepDataset(val_data)
    
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    
    return train_loader, val_loader, num_features
