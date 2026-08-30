import numpy as np
import scipy.stats as stats
from typing import Tuple, Dict, Any

class BayesianChangePointDetector:
    """
    Bayesian Online Change Point Detection (BOCPD) for finding exact boundaries.
    """
    def __init__(self, hazard_rate: float = 1/100, observation_model: str = 'gaussian'):
        self.hazard_rate = hazard_rate
        self.observation_model = observation_model
        
    def detect(self, signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Implements BOCPD algorithm.
        
        Args:
            signal: 1D numpy array of observations
            
        Returns:
            run_length_posterior: 2D array [t, run_length]
            change_point_probabilities: 1D array of probability of change point at each t
        """
        T = len(signal)
        # R[t, l] is the probability of run length l at time t
        R = np.zeros((T + 1, T + 1))
        R[0, 0] = 1.0
        
        # For Gaussian observation model, initialize priors (Normal-Inverse-Gamma)
        mu_0 = 0.0
        kappa_0 = 1.0
        alpha_0 = 1.0
        beta_0 = 1.0
        
        mu_t = np.array([mu_0])
        kappa_t = np.array([kappa_0])
        alpha_t = np.array([alpha_0])
        beta_t = np.array([beta_0])
        
        change_point_probs = np.zeros(T)
        
        for t in range(1, T + 1):
            x = signal[t-1]
            
            # 1. Evaluate predictive probabilities (Student-t distribution)
            df = 2 * alpha_t
            loc = mu_t
            scale = np.sqrt(beta_t * (kappa_t + 1) / (alpha_t * kappa_t))
            
            # Add small epsilon to scale to prevent division by zero
            scale = np.maximum(scale, 1e-8)
            pred_probs = stats.t.pdf(x, df=df, loc=loc, scale=scale)
            
            # 2. Calculate growth probabilities
            R[t, 1:t+1] = R[t-1, 0:t] * pred_probs * (1 - self.hazard_rate)
            
            # 3. Calculate changepoint probability
            R[t, 0] = np.sum(R[t-1, 0:t] * pred_probs * self.hazard_rate)
            
            # 4. Normalize
            norm_factor = np.sum(R[t, :t+1])
            if norm_factor > 0:
                R[t, :t+1] /= norm_factor
            
            change_point_probs[t-1] = R[t, 0]
            
            # 5. Update sufficient statistics
            mu_t_new = (kappa_t * mu_t + x) / (kappa_t + 1)
            kappa_t_new = kappa_t + 1
            alpha_t_new = alpha_t + 0.5
            beta_t_new = beta_t + (kappa_t * (x - mu_t)**2) / (2 * (kappa_t + 1))
            
            mu_t = np.append([mu_0], mu_t_new)
            kappa_t = np.append([kappa_0], kappa_t_new)
            alpha_t = np.append([alpha_0], alpha_t_new)
            beta_t = np.append([beta_0], beta_t_new)
            
        return R[1:, :], change_point_probs

    def find_boundary(self, change_point_probs: np.ndarray, threshold: float = 0.5, 
                      coarse_idx: int = -1, subject_id: str = "Unknown", transition_type: str = "Unknown") -> int:
        """
        Find the most likely boundary time point based on change point probabilities,
        using peak finding and fallback rules for competing peaks.
        """
        import scipy.signal
        import logging
        
        # Exclude very early or very late change points to avoid edge artifacts
        margin = int(len(change_point_probs) * 0.1)
        
        if len(change_point_probs) <= 2 * margin:
            valid_probs = change_point_probs
            margin = 0
        else:
            valid_probs = change_point_probs[margin:-margin]
        
        if len(valid_probs) == 0:
            return -1
            
        # Find peaks with minimum prominence
        peaks, properties = scipy.signal.find_peaks(valid_probs, prominence=0.05)
        
        if len(peaks) == 0:
            # Fallback to naive argmax if no peaks found
            max_prob_idx = np.argmax(valid_probs)
            if valid_probs[max_prob_idx] >= threshold:
                return int(max_prob_idx + margin)
            return -1
            
        # Filter peaks by threshold
        valid_peaks = [p for p in peaks if valid_probs[p] >= threshold]
        if not valid_peaks:
            return -1
            
        if len(valid_peaks) == 1:
            return int(valid_peaks[0] + margin)
            
        # Multiple competing peaks
        max_prob = max(valid_probs[p] for p in valid_peaks)
        competing_peaks = [p for p in valid_peaks if valid_probs[p] >= max_prob * 0.8]
        
        if len(competing_peaks) > 1:
            print(f"WARNING: Fallback triggered for {subject_id} ({transition_type}): {len(competing_peaks)} competing peaks.")
            
        if coarse_idx != -1:
            adj_coarse_idx = coarse_idx - margin
            best_peak = min(competing_peaks, key=lambda p: abs(p - adj_coarse_idx))
        else:
            best_peak = max(competing_peaks, key=lambda p: valid_probs[p])
            
        return int(best_peak + margin)

class BoundaryRefiner:
    """
    Refines coarse boundaries from Stage 1 using BOCPD on specific spectral trajectory features.
    """
    def __init__(self, detector: BayesianChangePointDetector, config: Dict[str, Any]):
        self.detector = detector
        # Default window size for refinement (e.g. 300 epochs/seconds around coarse boundary)
        self.window_size = config.get('window_size', 300)
        
    def refine_boundary(self, feature_sequence: np.ndarray, coarse_boundary_epoch: int,
                        subject_id: str = "Unknown", transition_type: str = "Unknown") -> int:
        """
        Given the coarse boundary from Stage 1 and the feature sequence, apply BOCPD 
        to find the exact boundary within a window around the coarse boundary.
        
        Args:
            feature_sequence: 1D array of a specific spectral feature (e.g. gamma slopes)
            coarse_boundary_epoch: integer index of the coarse boundary
            subject_id: string identifier for the subject
            transition_type: string type of transition
            
        Returns:
            Refined boundary index in the original sequence
        """
        seq_len = len(feature_sequence)
        
        if coarse_boundary_epoch < 0 or coarse_boundary_epoch >= seq_len:
            return -1
            
        start_idx = max(0, coarse_boundary_epoch - self.window_size // 2)
        end_idx = min(seq_len, coarse_boundary_epoch + self.window_size // 2)
        
        windowed_signal = feature_sequence[start_idx:end_idx]
        
        if len(windowed_signal) < 10:
            # Window too small for reliable detection
            return coarse_boundary_epoch
            
        _, cp_probs = self.detector.detect(windowed_signal)
        # Use a slightly lower threshold for refinement as we know a boundary exists here
        relative_coarse_idx = coarse_boundary_epoch - start_idx
        local_boundary = self.detector.find_boundary(
            cp_probs, threshold=0.1, coarse_idx=relative_coarse_idx,
            subject_id=subject_id, transition_type=transition_type
        )
        
        if local_boundary != -1:
            return start_idx + local_boundary
        else:
            return coarse_boundary_epoch
