"""
ml_boundary_detection.py

Automatically detects the sleep-onset and awakening transition boundaries
per subject from raw EEG, instead of marking them by hand. Your manual
Excel sheet (extraction_of_sleep_wake_transition_window) is used as the
ground truth to score how close the automatic detection gets.

Pipeline
--------
1. FEATURE EXTRACTION
   For each 30s epoch, compute band-power features (delta/theta/alpha/
   sigma/beta), averaged across channels. These are the classic wake-vs-
   sleep discriminators: alpha/beta dominate wake, delta/sigma dominate
   sleep (sigma ~ spindles, a strong N2 marker -- your onset window is
   anchored on "first stable N2").

2. SEARCH WINDOW RESTRICTION
   A full night has many stage transitions. We don't want the *nearest*
   changepoint globally -- we want the FIRST sleep-consolidation transition
   (onset) and the LAST wake-consolidation transition (awakening). So
   changepoint search is restricted to the first `onset_search_min` minutes
   for onset, and the last `wake_search_min` minutes for awakening. Widen
   these if a subject's true onset/awakening in your Excel sheet falls
   outside the default window.

3. CHANGEPOINT DETECTION
   Uses `ruptures` (PELT, rbf cost) on the multivariate band-power series
   within each search window to find the single sharpest transition point
   -- i.e. the "first stable N2" analogue and the "first stable W" analogue.

4. WINDOWING
   Once a boundary epoch is found, the same Pre-10/Post-10 epoch rule from
   your manual sheet is applied around it, so the output format matches
   what's already in extract_transition_windows.py and can be cropped the
   same way.

5. EVALUATION
   Compares detected boundaries against boundaries.xlsx (via
   extract_transition_windows.load_boundaries) and reports per-subject
   error in epochs -- not just an aggregate, so a bad subject can't hide
   in an average across your 29.

This script is tested below against SYNTHETIC EEG (no real EDFs were
available while building it) to confirm the mechanics work: a fake
2-channel recording with an injected wake->sleep power shift at a known
epoch, and a sleep->wake shift near the end. Point `run_pipeline()` at
your real EDFs once you're ready -- the epoch/feature/changepoint code
doesn't change, only the raw-loading step does.
"""

import numpy as np
import pandas as pd
import mne
import ruptures as rpt

import sys
from pathlib import Path
proj_root = Path(__file__).resolve().parent
if str(proj_root) not in sys.path:
    sys.path.insert(0, str(proj_root))

from scripts.extract_transition_windows import load_boundaries  # reuse your existing parser

EPOCH_LEN_SEC = 30
BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 12),
    "sigma": (12, 16),
    "beta": (16, 30),
}


# --------------------------------------------------------------------------
# 1. Feature extraction
# --------------------------------------------------------------------------

STANDARD_1020_CANDIDATES = [
    'Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 
    'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'F7', 'F8', 'T7', 'T8',
    'P7', 'P8', 'Fz', 'Cz', 'Pz', 'Oz'
]

def get_selected_eeg_picks(raw: mne.io.BaseRaw):
    ch_names = raw.ch_names
    picks = [i for i, ch in enumerate(ch_names) if ch in STANDARD_1020_CANDIDATES]
    if len(picks) == 0:
        eeg_picks = mne.pick_types(raw.info, eeg=True, eog=False, ecg=False, emg=False)
        picks = list(eeg_picks[:16]) if len(eeg_picks) > 0 else list(range(min(16, len(ch_names))))
    return picks

def epoch_band_powers(raw: "mne.io.BaseRaw", epoch_len=EPOCH_LEN_SEC) -> pd.DataFrame:
    """
    Returns a DataFrame, one row per epoch, columns = band powers averaged
    across standard EEG channels (log-power, so changepoint detection sees roughly
    Gaussian-scaled features instead of a heavy-tailed raw-power series).
    """
    sfreq = raw.info["sfreq"]
    n_samples = raw.n_times
    samples_per_epoch = int(epoch_len * sfreq)
    n_epochs = int(n_samples // samples_per_epoch)

    picks = get_selected_eeg_picks(raw)
    
    decim = 1
    if sfreq > 200:
        decim = int(sfreq // 100)
    effective_sfreq = sfreq / decim

    rows = []
    chunk_epochs = 50
    n_per_seg = min(int(samples_per_epoch / decim), int(effective_sfreq * 4))

    for start_ep in range(0, n_epochs, chunk_epochs):
        end_ep = min(start_ep + chunk_epochs, n_epochs)
        start_samp = start_ep * samples_per_epoch
        stop_samp = end_ep * samples_per_epoch

        chunk_data = raw.get_data(picks=picks, start=start_samp, stop=stop_samp)
        if decim > 1:
            chunk_data = chunk_data[:, ::decim]

        cur_n_epochs = end_ep - start_ep
        cur_samples_per_epoch = int(samples_per_epoch / decim)
        chunk_3d = chunk_data.reshape(len(picks), cur_n_epochs, cur_samples_per_epoch).swapaxes(0, 1)

        psds, freqs = mne.time_frequency.psd_array_welch(
            chunk_3d,
            sfreq=effective_sfreq,
            fmin=0.5,
            fmax=30.0,
            n_per_seg=n_per_seg,
            verbose="ERROR",
        )
        mean_psds = psds.mean(axis=1)

        for ep_offset in range(cur_n_epochs):
            ep_idx = start_ep + ep_offset
            row = {"epoch": ep_idx, "t_start_sec": ep_idx * epoch_len}
            for band, (lo, hi) in BANDS.items():
                mask = (freqs >= lo) & (freqs < hi)
                power = mean_psds[ep_offset, mask].sum()
                row[band] = np.log(power + 1e-12)
            rows.append(row)

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 2 & 3. Restricted-window changepoint detection
# --------------------------------------------------------------------------

def detect_boundary_epoch(
    features: pd.DataFrame,
    search_start_epoch: int,
    search_end_epoch: int,
    band_cols=("delta", "theta", "alpha", "sigma", "beta"),
) -> int:
    """
    Finds the single sharpest change in the multivariate band-power series
    within [search_start_epoch, search_end_epoch). Returns the absolute
    epoch index of the boundary.
    """
    window = features.iloc[search_start_epoch:search_end_epoch]
    signal = window[list(band_cols)].to_numpy()

    if len(signal) < 4:
        raise ValueError(
            f"Search window too short ({len(signal)} epochs) for changepoint "
            "detection -- widen onset_search_min / wake_search_min."
        )

    # Binseg (not Pelt) because we want exactly ONE split point -- Pelt
    # picks its own number of breakpoints based on a penalty, which isn't
    # what we want here (we know there's exactly one boundary in this
    # restricted window).
    algo = rpt.Binseg(model="rbf").fit(signal)
    bkps = algo.predict(n_bkps=1)  # returns [split_index, len(signal)]
    split_idx = bkps[0]
    return search_start_epoch + split_idx


def detect_subject_windows(
    features: pd.DataFrame,
    onset_search_min: float = 20.0,
    wake_search_min: float = 20.0,
    pre_epochs: int = 10,
    post_epochs: int = 10,
    epoch_len=EPOCH_LEN_SEC,
    band_cols=("delta", "theta", "alpha", "sigma", "beta"),
):
    """
    Detects onset and awakening boundary epochs, then applies the same
    Pre-10/Post-10 rule your manual sheet uses, and returns
    (onset_tmin_sec, onset_tmax_sec, wake_tmin_sec, wake_tmax_sec).
    """
    n_epochs = len(features)
    onset_search_epochs = int(onset_search_min * 60 / epoch_len)
    wake_search_epochs = int(wake_search_min * 60 / epoch_len)

    onset_boundary = detect_boundary_epoch(
        features, 0, min(onset_search_epochs, n_epochs), band_cols=band_cols
    )
    wake_boundary = detect_boundary_epoch(
        features, max(0, n_epochs - wake_search_epochs), n_epochs, band_cols=band_cols
    )

    onset_tmin = max(0, onset_boundary - pre_epochs) * epoch_len
    onset_tmax = min(n_epochs, onset_boundary + post_epochs) * epoch_len
    wake_tmin = max(0, wake_boundary - pre_epochs) * epoch_len
    wake_tmax = min(n_epochs, wake_boundary + post_epochs) * epoch_len

    return {
        "onset_boundary_epoch": onset_boundary,
        "onset_tmin_sec": onset_tmin,
        "onset_tmax_sec": onset_tmax,
        "wake_boundary_epoch": wake_boundary,
        "wake_tmin_sec": wake_tmin,
        "wake_tmax_sec": wake_tmax,
    }


# --------------------------------------------------------------------------
# 5. Evaluation against manual ground truth
# --------------------------------------------------------------------------

def evaluate_subject(detected: dict, manual_row: pd.Series, epoch_len=EPOCH_LEN_SEC) -> dict:
    def epoch_err(a_sec, b_sec):
        if a_sec is None or b_sec is None or pd.isna(a_sec) or pd.isna(b_sec):
            return None
        return abs(a_sec - b_sec) / epoch_len

    return {
        "subject_no": manual_row["subject_no"],
        "onset_tmin_err_epochs": epoch_err(detected["onset_tmin_sec"], manual_row["onset_tmin_sec"]),
        "onset_tmax_err_epochs": epoch_err(detected["onset_tmax_sec"], manual_row["onset_tmax_sec"]),
        "wake_tmin_err_epochs": epoch_err(detected["wake_tmin_sec"], manual_row["wake_tmin_sec"]),
        "wake_tmax_err_epochs": epoch_err(detected["wake_tmax_sec"], manual_row["wake_tmax_sec"]),
        "manually_flagged": manual_row["flag"],
    }


def run_pipeline(raw, subject_no: int, manual_boundaries: pd.DataFrame) -> dict:
    features = epoch_band_powers(raw)
    detected = detect_subject_windows(features)
    manual_row = manual_boundaries.loc[manual_boundaries["subject_no"] == subject_no].iloc[0]
    score = evaluate_subject(detected, manual_row)
    return {"detected": detected, "score": score}


# --------------------------------------------------------------------------
# Synthetic self-test (no real EDFs available yet)
# --------------------------------------------------------------------------

def _make_synthetic_night(
    sfreq=100, duration_min=90, onset_min=15, wake_min=75, n_channels=4, seed=0
):
    """
    Builds a fake overnight recording: alpha-dominant (wake) before
    onset_min, delta/sigma-dominant (sleep) between onset_min and wake_min,
    alpha-dominant (wake) again after wake_min. Used only to sanity-check
    that detect_subject_windows() recovers boundaries close to the known
    injected transition points.
    """
    rng = np.random.default_rng(seed)
    n_samples = int(duration_min * 60 * sfreq)
    t = np.arange(n_samples) / sfreq
    onset_sample = int(onset_min * 60 * sfreq)
    wake_sample = int(wake_min * 60 * sfreq)

    data = np.zeros((n_channels, n_samples))
    for ch in range(n_channels):
        wake_signal = np.sin(2 * np.pi * 10 * t) * 1.0  # ~10 Hz alpha
        sleep_signal = np.sin(2 * np.pi * 2 * t) * 2.0 + np.sin(2 * np.pi * 13 * t) * 0.8
        noise = rng.normal(0, 0.3, n_samples)

        sig = wake_signal.copy()
        sig[onset_sample:wake_sample] = sleep_signal[onset_sample:wake_sample]
        data[ch] = sig + noise

    info = mne.create_info([f"EEG{i}" for i in range(n_channels)], sfreq, "eeg")
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    return raw, onset_sample / sfreq, wake_sample / sfreq


def _self_test():
    raw, true_onset_sec, true_wake_sec = _make_synthetic_night()
    features = epoch_band_powers(raw)
    detected = detect_subject_windows(features, onset_search_min=30, wake_search_min=30)

    onset_boundary_sec = detected["onset_boundary_epoch"] * EPOCH_LEN_SEC
    wake_boundary_sec = detected["wake_boundary_epoch"] * EPOCH_LEN_SEC

    print(f"true onset transition:  {true_onset_sec:.0f} s")
    print(f"detected onset boundary:{onset_boundary_sec:.0f} s  "
          f"(off by {abs(onset_boundary_sec - true_onset_sec):.0f} s)")
    print(f"true wake transition:   {true_wake_sec:.0f} s")
    print(f"detected wake boundary: {wake_boundary_sec:.0f} s  "
          f"(off by {abs(wake_boundary_sec - true_wake_sec):.0f} s)")
    print()
    print("onset window (tmin, tmax):", detected["onset_tmin_sec"], detected["onset_tmax_sec"])
    print("wake window  (tmin, tmax):", detected["wake_tmin_sec"], detected["wake_tmax_sec"])


if __name__ == "__main__":
    _self_test()
