"""
test_fast_psd.py

Ultra-fast and memory-efficient feature extraction for HD-EEG recordings.
Reads 30s epoch slices directly from raw (preload=False) on standard 10-20 channels.
"""

import time
from pathlib import Path
import numpy as np
import pandas as pd
import mne

from extract_transition_windows import load_boundaries, find_subject_edf
from ml_boundary_detection import BANDS, EPOCH_LEN_SEC

RAW_DIR = Path("ANPHY DATA")
EXCEL_PATH = "extraction of sleep wake transition window.xlsx"

STANDARD_1020_CANDIDATES = [
    'Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 
    'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'F7', 'F8', 'T7', 'T8',
    'P7', 'P8', 'Fz', 'Cz', 'Pz', 'Oz'
]

def get_selected_eeg_picks(raw):
    # Select available standard 10-20 EEG channels
    ch_names = raw.ch_names
    picks = [i for i, ch in enumerate(ch_names) if ch in STANDARD_1020_CANDIDATES]
    if len(picks) == 0:
        # Fallback to all EEG channels up to 16
        eeg_picks = mne.pick_types(raw.info, eeg=True, eog=False, ecg=False, emg=False)
        picks = eeg_picks[:16] if len(eeg_picks) > 0 else list(range(min(16, len(ch_names))))
    return picks

def fast_epoch_band_powers(raw: mne.io.BaseRaw, epoch_len=EPOCH_LEN_SEC) -> pd.DataFrame:
    sfreq = raw.info["sfreq"]
    n_samples = raw.n_times
    samples_per_epoch = int(epoch_len * sfreq)
    n_epochs = int(n_samples // samples_per_epoch)
    
    picks = get_selected_eeg_picks(raw)
    selected_chans = [raw.ch_names[p] for p in picks]
    
    # Decimate if sfreq is high (e.g. 1000 Hz -> 100 Hz is 10x speedup)
    decim = 1
    if sfreq > 200:
        decim = int(sfreq // 100) # e.g. 10
    effective_sfreq = sfreq / decim

    rows = []
    # Process in chunks of 50 epochs to balance memory and vectorized speed
    chunk_epochs = 50
    n_per_seg = min(int(samples_per_epoch / decim), int(effective_sfreq * 4))

    for start_ep in range(0, n_epochs, chunk_epochs):
        end_ep = min(start_ep + chunk_epochs, n_epochs)
        start_samp = start_ep * samples_per_epoch
        stop_samp = end_ep * samples_per_epoch
        
        # Load slice for selected channels: shape (n_channels, n_samples_chunk)
        chunk_data = raw.get_data(picks=picks, start=start_samp, stop=stop_samp)
        
        # Decimate if requested
        if decim > 1:
            chunk_data = chunk_data[:, ::decim]
            
        cur_n_epochs = end_ep - start_ep
        cur_samples_per_epoch = int(samples_per_epoch / decim)
        
        # Reshape to (cur_n_epochs, n_channels, cur_samples_per_epoch)
        chunk_3d = chunk_data.reshape(len(picks), cur_n_epochs, cur_samples_per_epoch).swapaxes(0, 1)
        
        # Compute PSD using SciPy / MNE vectorized Welch
        psds, freqs = mne.time_frequency.psd_array_welch(
            chunk_3d,
            sfreq=effective_sfreq,
            fmin=0.5,
            fmax=30.0,
            n_per_seg=n_per_seg,
            verbose="ERROR"
        )
        # Average across selected channels: shape (cur_n_epochs, n_freqs)
        mean_psds = psds.mean(axis=1)
        
        for ep_offset in range(cur_n_epochs):
            ep_idx = start_ep + ep_offset
            row = {"epoch": ep_idx, "t_start_sec": ep_idx * epoch_len}
            for band, (lo, hi) in BANDS.items():
                mask = (freqs >= lo) & (freqs < hi)
                power = mean_psds[ep_offset, mask].sum()
                row[band] = np.log(power + 1e-12)
            rows.append(row)
            
    df = pd.DataFrame(rows)
    return df

def test_subject(sid=1):
    t0 = time.time()
    edf_path = find_subject_edf(RAW_DIR, sid)
    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
    picks = get_selected_eeg_picks(raw)
    ch_names = [raw.ch_names[p] for p in picks]
    print(f"Subject {sid}: sfreq={raw.info['sfreq']} Hz, duration={raw.n_times/raw.info['sfreq']:.1f} s")
    print(f"Selected {len(picks)} standard EEG channels: {ch_names}")
    
    t_feat0 = time.time()
    df = fast_epoch_band_powers(raw)
    t_feat = time.time() - t_feat0
    print(f"Extracted features for {len(df)} epochs in {t_feat:.2f} seconds!")
    print(df.head())

if __name__ == "__main__":
    test_subject(1)
