import numpy as np
import scipy.signal
import scipy.stats
import scipy.integrate
from typing import Dict, List, Tuple, Any, Optional

def compute_psd(epoch: np.ndarray, fs: float, method: str = 'welch') -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes the Power Spectral Density (PSD) of the epoch using the specified method.
    
    Args:
        epoch (np.ndarray): EEG epoch of shape [n_channels, n_samples] or [n_samples].
        fs (float): Sampling frequency in Hz.
        method (str): Method to compute PSD, default is 'welch'.
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: Frequencies and PSD arrays.
    """
    if method == 'welch':
        # nperseg should be less than or equal to the length of the epoch
        nperseg = min(int(fs * 2), epoch.shape[-1])
        freqs, psd = scipy.signal.welch(epoch, fs=fs, nperseg=nperseg, axis=-1)
    else:
        raise ValueError(f"Method '{method}' is not supported.")
    return freqs, psd

def compute_band_powers(psd: np.ndarray, freqs: np.ndarray, bands: Dict[str, Tuple[float, float]]) -> Dict[str, np.ndarray]:
    """
    Computes absolute power in specified frequency bands.
    
    Args:
        psd (np.ndarray): PSD array of shape [n_channels, n_freqs] or [n_freqs].
        freqs (np.ndarray): Frequency bins.
        bands (Dict[str, Tuple[float, float]]): Dictionary of frequency bands.
        
    Returns:
        Dict[str, np.ndarray]: Dictionary mapping band name to absolute power array.
    """
    band_powers = {}
    if len(freqs) < 2:
        freq_res = 1.0
    else:
        freq_res = freqs[1] - freqs[0]
        
    for band_name, (fmin, fmax) in bands.items():
        idx_band = np.logical_and(freqs >= fmin, freqs <= fmax)
        if psd.ndim > 1:
            if not np.any(idx_band):
                band_powers[band_name] = np.zeros(psd.shape[0])
            else:
                band_powers[band_name] = scipy.integrate.simpson(psd[:, idx_band], dx=freq_res, axis=-1)
        else:
            if not np.any(idx_band):
                band_powers[band_name] = np.array(0.0)
            else:
                band_powers[band_name] = scipy.integrate.simpson(psd[idx_band], dx=freq_res)
    return band_powers

def compute_relative_band_powers(band_powers: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """
    Computes relative band powers (percentage of total power).
    
    Args:
        band_powers (Dict[str, np.ndarray]): Dictionary of absolute band powers.
        
    Returns:
        Dict[str, np.ndarray]: Dictionary of relative band powers.
    """
    total_power = sum(band_powers.values())
    total_power_safe = np.where(total_power == 0, 1e-10, total_power)
    
    relative_powers = {}
    for band_name, power in band_powers.items():
        relative_powers[band_name] = power / total_power_safe
    return relative_powers

def compute_spectral_entropy(psd: np.ndarray) -> np.ndarray:
    """
    Computes Shannon entropy of the normalized PSD.
    
    Args:
        psd (np.ndarray): PSD array.
        
    Returns:
        np.ndarray: Spectral entropy per channel.
    """
    psd_sum = np.sum(psd, axis=-1, keepdims=True)
    psd_sum_safe = np.where(psd_sum == 0, 1e-10, psd_sum)
    psd_norm = psd / psd_sum_safe
    
    psd_norm_safe = np.clip(psd_norm, 1e-12, 1.0)
    entropy = -np.sum(psd_norm_safe * np.log2(psd_norm_safe), axis=-1)
    
    # Normalize entropy to [0, 1]
    n_bins = psd.shape[-1]
    if n_bins > 1:
        entropy = entropy / np.log2(n_bins)
    else:
        entropy = np.zeros_like(entropy)
        
    return entropy

def compute_spectral_edge_frequency(psd: np.ndarray, freqs: np.ndarray, percentile: float = 95) -> np.ndarray:
    """
    Computes the frequency below which `percentile`% of total power lies.
    
    Args:
        psd (np.ndarray): PSD array.
        freqs (np.ndarray): Frequency bins.
        percentile (float): Percentage of power.
        
    Returns:
        np.ndarray: Spectral edge frequency per channel.
    """
    cumulative_power = np.cumsum(psd, axis=-1)
    total_power = cumulative_power[..., -1:]
    target_power = (percentile / 100.0) * total_power
    
    # Find the index where cumulative power exceeds target power
    idx = np.argmax(cumulative_power >= target_power, axis=-1)
    return freqs[idx]

def compute_alpha_theta_ratio(band_powers: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Computes Alpha/Theta power ratio.
    
    Args:
        band_powers (Dict[str, np.ndarray]): Absolute band powers.
        
    Returns:
        np.ndarray: Alpha/Theta ratio per channel.
    """
    alpha = band_powers.get('alpha', band_powers.get('Alpha'))
    theta = band_powers.get('theta', band_powers.get('Theta'))
    
    if alpha is None or theta is None:
        raise ValueError("Band powers must contain 'alpha' and 'theta'.")
        
    theta_safe = np.where(theta == 0, 1e-10, theta)
    return alpha / theta_safe

def compute_band_power_slope(band_power_series: np.ndarray, window_size: int) -> np.ndarray:
    """
    Computes the linear slope of band power over a sliding window.
    
    Args:
        band_power_series (np.ndarray): Array of shape [n_epochs, n_channels].
        window_size (int): Size of the sliding window (number of epochs).
        
    Returns:
        np.ndarray: Slope series of same shape as input.
    """
    n_epochs = band_power_series.shape[0]
    slopes = np.zeros_like(band_power_series)
    
    if n_epochs < window_size:
        return slopes

    x = np.arange(window_size)
    x_mean = np.mean(x)
    x_var = np.sum((x - x_mean)**2)
    
    if x_var == 0:
        return slopes
        
    for i in range(window_size - 1, n_epochs):
        y = band_power_series[i - window_size + 1 : i + 1]
        y_mean = np.mean(y, axis=0)
        cov = np.sum((x[:, None] - x_mean) * (y - y_mean), axis=0)
        slopes[i] = cov / x_var
        
    return slopes

def compute_gamma_ripple_divergence(gamma_series: np.ndarray, ripple_series: np.ndarray) -> np.ndarray:
    """
    Computes the rate of change comparing gamma and ripple trajectories.
    
    Args:
        gamma_series (np.ndarray): Gamma power series [n_epochs, n_channels].
        ripple_series (np.ndarray): Ripple power series [n_epochs, n_channels].
        
    Returns:
        np.ndarray: Divergence metric per epoch and channel.
    """
    ripple_safe = np.where(ripple_series == 0, 1e-10, ripple_series)
    ratio = gamma_series / ripple_safe
    divergence = np.zeros_like(ratio)
    divergence[1:] = np.diff(ratio, axis=0)
    return divergence

def compute_delta_alpha_crossover(delta_series: np.ndarray, alpha_series: np.ndarray) -> np.ndarray:
    """
    Computes the speed at which delta surpasses alpha (derivative of delta - alpha).
    
    Args:
        delta_series (np.ndarray): Delta power series [n_epochs, n_channels].
        alpha_series (np.ndarray): Alpha power series [n_epochs, n_channels].
        
    Returns:
        np.ndarray: Crossover speed metric per epoch and channel.
    """
    diff_series = delta_series - alpha_series
    speed = np.zeros_like(diff_series)
    speed[1:] = np.diff(diff_series, axis=0)
    return speed

def compute_hjorth_parameters(epoch: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes Hjorth parameters: Activity, Mobility, Complexity.
    
    Args:
        epoch (np.ndarray): EEG epoch of shape [n_channels, n_samples].
        
    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: Activity, Mobility, Complexity.
    """
    # Activity: Variance of the signal
    activity = np.var(epoch, axis=-1)
    
    # First derivative
    diff1 = np.diff(epoch, axis=-1)
    var_diff1 = np.var(diff1, axis=-1)
    
    # Second derivative
    diff2 = np.diff(diff1, axis=-1)
    var_diff2 = np.var(diff2, axis=-1)
    
    # Mobility
    activity_safe = np.where(activity == 0, 1e-10, activity)
    mobility = np.sqrt(var_diff1 / activity_safe)
    
    # Complexity
    var_diff1_safe = np.where(var_diff1 == 0, 1e-10, var_diff1)
    mobility_d1 = np.sqrt(var_diff2 / var_diff1_safe)
    
    mobility_safe = np.where(mobility == 0, 1e-10, mobility)
    complexity = mobility_d1 / mobility_safe
    
    return activity, mobility, complexity

def compute_zero_crossing_rate(epoch: np.ndarray) -> np.ndarray:
    """
    Computes the zero crossing rate of the signal.
    
    Args:
        epoch (np.ndarray): EEG epoch of shape [n_channels, n_samples].
        
    Returns:
        np.ndarray: Zero crossing rate per channel.
    """
    zero_crossings = np.sum(np.abs(np.diff(np.sign(epoch), axis=-1)) > 0, axis=-1)
    rate = zero_crossings / max(1, (epoch.shape[-1] - 1))
    return rate

def compute_coherence(epoch_region1: np.ndarray, epoch_region2: np.ndarray, fs: float, bands: Dict[str, Tuple[float, float]]) -> Dict[str, np.ndarray]:
    """
    Computes coherence between two brain regions per frequency band.
    
    Args:
        epoch_region1 (np.ndarray): EEG epoch of region 1.
        epoch_region2 (np.ndarray): EEG epoch of region 2.
        fs (float): Sampling frequency.
        bands (Dict[str, Tuple[float, float]]): Frequency bands.
        
    Returns:
        Dict[str, np.ndarray]: Mean coherence per band.
    """
    if epoch_region1.ndim == 1:
        epoch_region1 = epoch_region1[np.newaxis, :]
    if epoch_region2.ndim == 1:
        epoch_region2 = epoch_region2[np.newaxis, :]
        
    n_ch1 = epoch_region1.shape[0]
    n_ch2 = epoch_region2.shape[0]
    
    coherences = {band: np.zeros((n_ch1, n_ch2)) for band in bands}
    nperseg = min(int(fs * 2), epoch_region1.shape[-1])
    
    for i in range(n_ch1):
        for j in range(n_ch2):
            freqs, coh = scipy.signal.coherence(epoch_region1[i], epoch_region2[j], fs=fs, nperseg=nperseg)
            for band_name, (fmin, fmax) in bands.items():
                idx_band = np.logical_and(freqs >= fmin, freqs <= fmax)
                if np.any(idx_band):
                    coherences[band_name][i, j] = np.mean(coh[idx_band])
                else:
                    coherences[band_name][i, j] = 0.0
                    
    return coherences

def extract_all_features(epochs: np.ndarray, fs: float, config: Any) -> Tuple[np.ndarray, List[str]]:
    """
    Extracts all epoch-level features for a transition window.
    
    Args:
        epochs (np.ndarray): Array of epochs [n_epochs, n_channels, n_samples].
        fs (float): Sampling frequency.
        config (Any): Configuration object (needs 'bands', optionally 'regions').
        
    Returns:
        Tuple[np.ndarray, List[str]]: Feature matrix [n_epochs, n_features] and list of feature names.
    """
    if epochs.ndim == 2:
        # Assuming [n_channels, n_samples], reshape to [1, n_channels, n_samples]
        epochs = epochs[np.newaxis, ...]
        
    n_epochs, n_channels, n_samples = epochs.shape
    
    # Get bands from config if available, else default
    bands = getattr(config, 'bands', {
        'delta': (0.5, 4),
        'theta': (4, 8),
        'alpha': (8, 12),
        'sigma': (12, 16),
        'beta': (16, 30),
        'gamma': (30, 60),
        'ripple': (80, 250)
    })
    
    feature_matrix = []
    feature_names = []
    
    for i in range(n_epochs):
        epoch = epochs[i]
        epoch_features = []
        
        # 1. Spectral Features
        freqs, psd = compute_psd(epoch, fs, method='welch')
        abs_powers = compute_band_powers(psd, freqs, bands)
        rel_powers = compute_relative_band_powers(abs_powers)
        spectral_entropy = compute_spectral_entropy(psd)
        se95 = compute_spectral_edge_frequency(psd, freqs, percentile=95)
        
        # Absolute powers
        for band, power in abs_powers.items():
            epoch_features.extend(power.tolist())
            if i == 0:
                feature_names.extend([f"{band}_abs_pow_ch{c}" for c in range(n_channels)])
                
        # Relative powers
        for band, power in rel_powers.items():
            epoch_features.extend(power.tolist())
            if i == 0:
                feature_names.extend([f"{band}_rel_pow_ch{c}" for c in range(n_channels)])
                
        # Alpha/Theta ratio
        if 'alpha' in bands and 'theta' in bands:
            alpha_theta = compute_alpha_theta_ratio(abs_powers)
            epoch_features.extend(alpha_theta.tolist())
            if i == 0:
                feature_names.extend([f"alpha_theta_ratio_ch{c}" for c in range(n_channels)])
                
        # Spectral entropy and edge frequency
        epoch_features.extend(spectral_entropy.tolist())
        epoch_features.extend(se95.tolist())
        if i == 0:
            feature_names.extend([f"spectral_entropy_ch{c}" for c in range(n_channels)])
            feature_names.extend([f"se95_ch{c}" for c in range(n_channels)])
            
        # 2. Time-Domain Features
        activity, mobility, complexity = compute_hjorth_parameters(epoch)
        zcr = compute_zero_crossing_rate(epoch)
        
        epoch_features.extend(activity.tolist())
        epoch_features.extend(mobility.tolist())
        epoch_features.extend(complexity.tolist())
        epoch_features.extend(zcr.tolist())
        if i == 0:
            feature_names.extend([f"hjorth_activity_ch{c}" for c in range(n_channels)])
            feature_names.extend([f"hjorth_mobility_ch{c}" for c in range(n_channels)])
            feature_names.extend([f"hjorth_complexity_ch{c}" for c in range(n_channels)])
            feature_names.extend([f"zcr_ch{c}" for c in range(n_channels)])
            
        # 3. Connectivity Features (if regions specified)
        regions = getattr(config, 'regions', None)
        if regions and isinstance(regions, dict) and len(regions) >= 2:
            region_names = list(regions.keys())
            for r1_idx in range(len(region_names)):
                for r2_idx in range(r1_idx + 1, len(region_names)):
                    r1 = region_names[r1_idx]
                    r2 = region_names[r2_idx]
                    ch_idx1 = regions[r1]
                    ch_idx2 = regions[r2]
                    if len(ch_idx1) > 0 and len(ch_idx2) > 0:
                        ep1 = epoch[ch_idx1]
                        ep2 = epoch[ch_idx2]
                        coh = compute_coherence(ep1, ep2, fs, bands)
                        for band, coh_matrix in coh.items():
                            mean_coh = np.mean(coh_matrix)
                            epoch_features.append(mean_coh)
                            if i == 0:
                                feature_names.append(f"coh_{r1}_{r2}_{band}")
                                
        feature_matrix.append(epoch_features)
        
    return np.array(feature_matrix), feature_names

def extract_trajectory_features(feature_matrix: np.ndarray, config: Any, feature_names: Optional[List[str]] = None) -> np.ndarray:
    """
    Computes trajectory features over the sequence of epochs and augments the feature matrix.
    
    Args:
        feature_matrix (np.ndarray): Epoch-level feature matrix [n_epochs, n_features].
        config (Any): Configuration object.
        feature_names (Optional[List[str]]): List of feature names, used to locate bands.
            If not provided, attempts to find it in config.feature_names.
        
    Returns:
        np.ndarray: Augmented feature matrix. (Note: if feature names are needed, 
        caller handles appending them. This function returns the matrix as requested).
    """
    if feature_names is None:
        feature_names = getattr(config, 'feature_names', None)
        
    if feature_names is None or len(feature_names) != feature_matrix.shape[1]:
        # Without feature names, we cannot reliably find alpha, gamma, etc.
        # Fallback: Just return the original feature matrix
        return feature_matrix

    window_size = getattr(config, 'trajectory_window_size', 5)
    
    new_features = []
    
    def find_indices(substring):
        return [i for i, name in enumerate(feature_names) if substring in name]
        
    # Band power slopes (e.g., for alpha)
    alpha_indices = find_indices("alpha_abs_pow_ch")
    if alpha_indices:
        alpha_series = feature_matrix[:, alpha_indices]
        slopes = compute_band_power_slope(alpha_series, window_size)
        new_features.append(slopes)
        
    # Gamma-Ripple Divergence
    gamma_indices = find_indices("gamma_abs_pow_ch")
    ripple_indices = find_indices("ripple_abs_pow_ch")
    if gamma_indices and ripple_indices and len(gamma_indices) == len(ripple_indices):
        gamma_series = feature_matrix[:, gamma_indices]
        ripple_series = feature_matrix[:, ripple_indices]
        divergence = compute_gamma_ripple_divergence(gamma_series, ripple_series)
        new_features.append(divergence)
        
    # Delta-Alpha Crossover
    delta_indices = find_indices("delta_abs_pow_ch")
    if delta_indices and alpha_indices and len(delta_indices) == len(alpha_indices):
        delta_series = feature_matrix[:, delta_indices]
        alpha_series = feature_matrix[:, alpha_indices]
        crossover = compute_delta_alpha_crossover(delta_series, alpha_series)
        new_features.append(crossover)
        
    if new_features:
        new_features_matrix = np.concatenate(new_features, axis=1)
        augmented_matrix = np.concatenate((feature_matrix, new_features_matrix), axis=1)
        return augmented_matrix
    
    return feature_matrix
