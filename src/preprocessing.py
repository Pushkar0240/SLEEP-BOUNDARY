import logging
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import mne
import pandas as pd

from configs.config import ProjectConfig

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_eeg(filepath: str) -> mne.io.Raw:
    """
    Load an EDF+ file using mne.io.read_raw_edf.
    
    Args:
        filepath (str): Path to the EDF file.
        
    Returns:
        mne.io.Raw: The loaded raw EEG data.
    """
    try:
        logger.info(f"Loading EEG data from {filepath}")
        raw = mne.io.read_raw_edf(filepath, preload=False, verbose=False)
        return raw
    except Exception as e:
        logger.error(f"Failed to load EEG data from {filepath}: {str(e)}")
        raise

def load_annotations(filepath: str) -> List[Tuple[float, float, str]]:
    """
    Load sleep stage annotation file and parse into a list of (start_time, duration, stage_label).
    Assumes a CSV/TXT format where columns could be Time, Duration, Stage.
    Modify parsing logic based on actual annotation file format.
    
    Args:
        filepath (str): Path to the annotation file.
        
    Returns:
        List[Tuple[float, float, str]]: List of annotations (start, duration, label).
    """
    try:
        logger.info(f"Loading annotations from {filepath}")
        # Placeholder parsing logic: assuming CSV with Start, Duration, Stage columns
        # In reality, sleep annotations could be in varied formats (e.g., txt, csv, edf annotations)
        annotations_list = []
        df = pd.read_csv(filepath)
        for _, row in df.iterrows():
            # Adjust column names as needed for actual data
            start_time = float(row.get('Start', 0.0))
            duration = float(row.get('Duration', 30.0))
            stage = str(row.get('Stage', 'Unknown'))
            annotations_list.append((start_time, duration, stage))
        return annotations_list
    except Exception as e:
        logger.error(f"Failed to load annotations from {filepath}: {str(e)}")
        raise

def apply_notch_filter(raw: mne.io.Raw, freqs: List[float]) -> mne.io.Raw:
    """
    Apply notch filter at specified frequencies (e.g., 60Hz and harmonics).
    
    Args:
        raw (mne.io.Raw): Raw EEG data.
        freqs (List[float]): Frequencies to notch filter.
        
    Returns:
        mne.io.Raw: Notch-filtered EEG data.
    """
    try:
        logger.info(f"Applying notch filter at {freqs} Hz")
        # Ensure freqs is an array-like of floats
        raw_filtered = raw.copy().notch_filter(freqs=freqs, filter_length='auto', phase='zero', verbose=False)
        return raw_filtered
    except Exception as e:
        logger.error(f"Failed to apply notch filter: {str(e)}")
        raise

def apply_bandpass(raw: mne.io.Raw, l_freq: float, h_freq: float) -> mne.io.Raw:
    """
    Apply bandpass filter to the EEG data.
    
    Args:
        raw (mne.io.Raw): Raw EEG data.
        l_freq (float): Lower pass-band edge.
        h_freq (float): Upper pass-band edge.
        
    Returns:
        mne.io.Raw: Bandpass-filtered EEG data.
    """
    try:
        logger.info(f"Applying bandpass filter: {l_freq} - {h_freq} Hz")
        raw_filtered = raw.copy().filter(l_freq=l_freq, h_freq=h_freq, fir_design='firwin', verbose=False)
        return raw_filtered
    except Exception as e:
        logger.error(f"Failed to apply bandpass filter: {str(e)}")
        raise

def reject_artifacts(raw: mne.io.Raw, threshold_uv: float = 500.0) -> mne.io.Raw:
    """
    Simple amplitude thresholding to reject artifacts.
    Replaces values exceeding the threshold with zeros (or removes them).
    For MNE, we typically create annotations for bad segments.
    
    Args:
        raw (mne.io.Raw): Raw EEG data.
        threshold_uv (float): Amplitude threshold in microvolts.
        
    Returns:
        mne.io.Raw: Processed EEG data with bad segments annotated.
    """
    try:
        logger.info(f"Rejecting artifacts exceeding {threshold_uv} uV")
        # Convert threshold from uV to Volts
        threshold_v = threshold_uv * 1e-6
        
        # Detect peaks above threshold
        data, times = raw.get_data(return_times=True)
        bad_mask = np.abs(data) > threshold_v
        
        # This is a simplified approach. Ideally, we mark these times as bad annotations.
        # Find time indices where any channel exceeds the threshold
        bad_times_idx = np.where(np.any(bad_mask, axis=0))[0]
        
        onsets = []
        durations = []
        descriptions = []
        
        if len(bad_times_idx) > 0:
            # Group consecutive indices to form durations
            diffs = np.diff(bad_times_idx)
            splits = np.where(diffs > 1)[0] + 1
            groups = np.split(bad_times_idx, splits)
            
            for group in groups:
                start_time = times[group[0]]
                duration = times[group[-1]] - times[group[0]] + (1.0 / raw.info['sfreq'])
                onsets.append(start_time)
                durations.append(duration)
                descriptions.append('BAD_amplitude')
                
            bad_annots = mne.Annotations(onset=onsets, duration=durations, description=descriptions)
            raw.set_annotations(raw.annotations + bad_annots if raw.annotations else bad_annots)
            
        return raw
    except Exception as e:
        logger.error(f"Failed to reject artifacts: {str(e)}")
        raise

def group_channels(raw: mne.io.Raw, channel_regions: Dict[str, List[str]]) -> mne.io.Raw:
    """
    Average channels into specified brain regions (e.g., frontal, central, parietal, occipital).
    
    Args:
        raw (mne.io.Raw): Raw EEG data.
        channel_regions (Dict[str, List[str]]): Dictionary mapping region names to lists of channel names.
        
    Returns:
        mne.io.Raw: New Raw object containing the averaged regional channels.
    """
    try:
        logger.info("Grouping channels into regions")
        region_data = []
        region_names = []
        
        for region, ch_list in channel_regions.items():
            # Find available channels that match the list
            avail_chs = [ch for ch in ch_list if ch in raw.ch_names]
            if not avail_chs:
                logger.warning(f"No channels found for region {region}")
                continue
                
            # Extract data, shape: (n_channels, n_times)
            data, _ = raw.copy().pick_channels(avail_chs).get_data(return_times=True)
            # Average across channels
            avg_data = np.mean(data, axis=0)
            region_data.append(avg_data)
            region_names.append(region)
            
        if not region_data:
            raise ValueError("No regions could be constructed from available channels.")
            
        region_data = np.array(region_data)
        info = mne.create_info(ch_names=region_names, sfreq=raw.info['sfreq'], ch_types='eeg')
        raw_regions = mne.io.RawArray(region_data, info, verbose=False)
        return raw_regions
    except Exception as e:
        logger.error(f"Failed to group channels: {str(e)}")
        raise

def create_epochs(raw: mne.io.Raw, epoch_length: float, overlap: float) -> mne.Epochs:
    """
    Create overlapping epochs from continuous data.
    
    Args:
        raw (mne.io.Raw): Raw EEG data.
        epoch_length (float): Length of each epoch in seconds.
        overlap (float): Overlap between consecutive epochs in seconds.
        
    Returns:
        mne.Epochs: Epoched EEG data.
    """
    try:
        logger.info(f"Creating epochs of {epoch_length}s with {overlap}s overlap")
        step = epoch_length - overlap
        if step <= 0:
            raise ValueError("Overlap must be strictly less than epoch_length.")
            
        events = mne.make_fixed_length_events(raw, id=1, start=0, stop=None, duration=step)
        # Add reject_by_annotation=True to automatically drop BAD segments
        epochs = mne.Epochs(
            raw, events, event_id=1, tmin=0, tmax=epoch_length,
            baseline=None, preload=True, reject_by_annotation=True, verbose=False
        )
        return epochs
    except Exception as e:
        logger.error(f"Failed to create epochs: {str(e)}")
        raise

def extract_transition_window(
    raw: mne.io.Raw, 
    annotations: List[Tuple[float, float, str]], 
    boundary_info: Dict[str, Any], 
    window_sec: float = 300.0
) -> Tuple[Optional[mne.io.Raw], Optional[mne.io.Raw]]:
    """
    Given a subject's boundary timestamps, extract the Sleep Onset (SO) 
    and Awakening (AW) transition windows.
    
    Args:
        raw (mne.io.Raw): Raw EEG data.
        annotations (List[Tuple[float, float, str]]): Loaded annotations.
        boundary_info (Dict[str, Any]): Dictionary containing 'sleep_onset' and 'awakening' timestamps.
        window_sec (float): Duration of the transition window in seconds (centered around boundary).
        
    Returns:
        Tuple[Optional[mne.io.Raw], Optional[mne.io.Raw]]: SO window and AW window as Raw objects.
    """
    try:
        logger.info("Extracting transition windows")
        so_time = boundary_info.get('sleep_onset')
        aw_time = boundary_info.get('awakening')
        
        half_win = window_sec / 2.0
        
        so_window = None
        aw_window = None
        
        if so_time is not None:
            tmin = max(0.0, so_time - half_win)
            tmax = min(raw.times[-1], so_time + half_win)
            so_window = raw.copy().crop(tmin=tmin, tmax=tmax)
            
        if aw_time is not None:
            tmin = max(0.0, aw_time - half_win)
            tmax = min(raw.times[-1], aw_time + half_win)
            aw_window = raw.copy().crop(tmin=tmin, tmax=tmax)
            
        return so_window, aw_window
    except Exception as e:
        logger.error(f"Failed to extract transition windows: {str(e)}")
        raise

def preprocess_subject(
    subject_id: str, 
    edf_path: str, 
    annotation_path: str, 
    boundary_info: Dict[str, Any], 
    config: ProjectConfig
) -> Dict[str, Any]:
    """
    Full preprocessing pipeline for a single subject.
    
    Args:
        subject_id (str): Identifier for the subject.
        edf_path (str): Path to the EDF file.
        annotation_path (str): Path to the annotation file.
        boundary_info (Dict[str, Any]): Dictionary containing boundary timestamps.
        config (ProjectConfig): Configuration object.
        
    Returns:
        Dict[str, Any]: Dictionary containing processed data (epochs, etc.).
    """
    logger.info(f"--- Starting preprocessing for subject {subject_id} ---")
    
    # 1. Load Data
    raw = load_eeg(edf_path)
    annots = load_annotations(annotation_path)
    
    # 2. Resample if necessary
    if raw.info['sfreq'] != config.preprocessing.sampling_rate:
        logger.info(f"Resampling from {raw.info['sfreq']} to {config.preprocessing.sampling_rate} Hz")
        raw.resample(config.preprocessing.sampling_rate)
        
    # 3. Filtering
    notch_freqs = [config.preprocessing.notch_freq] + config.preprocessing.notch_harmonics
    raw = apply_notch_filter(raw, notch_freqs)
    raw = apply_bandpass(raw, config.preprocessing.bandpass[0], config.preprocessing.bandpass[1])
    
    # 4. Artifact Rejection
    raw = reject_artifacts(raw, config.preprocessing.artifact_threshold_uv)
    
    # 5. Group Channels
    raw_regions = group_channels(raw, config.channels.regions)
    
    # 6. Extract Transition Windows
    so_window, aw_window = extract_transition_window(raw_regions, annots, boundary_info)
    
    # 7. Create Epochs for the whole recording or windows
    epochs_full = create_epochs(raw_regions, config.preprocessing.epoch_length, config.preprocessing.epoch_overlap)
    
    epochs_so = None
    if so_window is not None:
        epochs_so = create_epochs(so_window, config.preprocessing.epoch_length, config.preprocessing.epoch_overlap)
        
    epochs_aw = None
    if aw_window is not None:
        epochs_aw = create_epochs(aw_window, config.preprocessing.epoch_length, config.preprocessing.epoch_overlap)
    
    logger.info(f"--- Finished preprocessing for subject {subject_id} ---")
    
    return {
        'subject_id': subject_id,
        'raw_regions': raw_regions,
        'epochs_full': epochs_full,
        'epochs_so': epochs_so,
        'epochs_aw': epochs_aw,
        'annotations': annots
    }
