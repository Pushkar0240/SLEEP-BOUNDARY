import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import cohen_kappa_score
from typing import List, Dict, Any, Union

def compute_mabe(predicted_boundaries: List[float], true_boundaries: List[float]) -> float:
    """
    Compute Mean Absolute Boundary Error (MABE) in seconds or epochs.
    """
    preds = np.array(predicted_boundaries)
    trues = np.array(true_boundaries)
    
    # Filter out invalid or missing boundaries (-1)
    valid_idx = (preds != -1) & (trues != -1)
    if not np.any(valid_idx):
        return float('nan')
        
    return float(np.mean(np.abs(preds[valid_idx] - trues[valid_idx])))

def compute_bdr(predicted_boundaries: List[float], true_boundaries: List[float], tolerance_sec: float = 30.0) -> float:
    """
    Compute Boundary Detection Rate (BDR): percentage of boundaries detected within a tolerance.
    """
    preds = np.array(predicted_boundaries)
    trues = np.array(true_boundaries)
    
    valid_idx = (preds != -1) & (trues != -1)
    if not np.any(valid_idx):
        return 0.0
        
    errors = np.abs(preds[valid_idx] - trues[valid_idx])
    within_tolerance = np.sum(errors <= tolerance_sec)
    
    return float(within_tolerance / len(trues))

def compute_cohens_kappa(predicted_labels: List[int], true_labels: List[int]) -> float:
    """
    Compute Cohen's kappa for agreement between predicted and true staging labels.
    """
    return float(cohen_kappa_score(true_labels, predicted_labels))

def bland_altman_plot(predicted: List[float], true: List[float], save_path: str):
    """
    Generate and save a Bland-Altman plot to assess agreement between predicted and true boundaries.
    """
    preds = np.array(predicted)
    trues = np.array(true)
    
    valid_idx = (preds != -1) & (trues != -1)
    preds = preds[valid_idx]
    trues = trues[valid_idx]
    
    if len(preds) == 0:
        return
        
    means = np.mean([preds, trues], axis=0)
    diffs = preds - trues
    
    mean_diff = np.mean(diffs)
    std_diff = np.std(diffs)
    
    plt.figure(figsize=(8, 6))
    plt.scatter(means, diffs, alpha=0.6, color='steelblue')
    plt.axhline(mean_diff, color='red', linestyle='--', label=f'Mean Diff ({mean_diff:.2f})')
    plt.axhline(mean_diff + 1.96 * std_diff, color='black', linestyle=':', label=f'+1.96 SD ({mean_diff + 1.96 * std_diff:.2f})')
    plt.axhline(mean_diff - 1.96 * std_diff, color='black', linestyle=':', label=f'-1.96 SD ({mean_diff - 1.96 * std_diff:.2f})')
    
    plt.xlabel('Mean of Predicted and True Boundary Time')
    plt.ylabel('Difference (Predicted - True)')
    plt.title('Bland-Altman Plot for Boundary Detection')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_boundary_overlay(feature_sequence: np.ndarray, predicted_boundary: float, true_boundary: float, save_path: str):
    """
    Plot spectral trajectories with predicted vs true boundary overlaid.
    """
    plt.figure(figsize=(12, 4))
    plt.plot(feature_sequence, label='Spectral Trajectory Feature', color='gray', alpha=0.8, linewidth=1.5)
    
    if true_boundary != -1:
        plt.axvline(x=true_boundary, color='green', linestyle='-', linewidth=2.5, label='True Boundary')
        
    if predicted_boundary != -1:
        plt.axvline(x=predicted_boundary, color='red', linestyle='--', linewidth=2.5, label='Predicted Boundary')
        
    plt.xlabel('Time (epochs)')
    plt.ylabel('Feature Amplitude')
    plt.title('Boundary Detection on Feature Trajectory')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_probability_timeline(probabilities: np.ndarray, true_boundary: float, save_path: str):
    """
    Plot wake/sleep probability over time.
    """
    plt.figure(figsize=(12, 4))
    plt.plot(probabilities, label='Transition Probability (BOCPD)', color='purple', linewidth=1.5)
    
    if true_boundary != -1:
        plt.axvline(x=true_boundary, color='green', linestyle='-', linewidth=2.5, label='True Boundary')
        
    plt.xlabel('Time (epochs)')
    plt.ylabel('Probability')
    plt.title('Boundary Transition Probability Timeline')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def generate_evaluation_report(results_dict: Dict[str, Any], save_path: str):
    """
    Generate a comprehensive markdown report with all metrics, handling grouped awakening quality.
    """
    report = [
        "# Sleep-Wake Boundary Detection Evaluation Report\n",
        "## Overall Metrics",
        f"- **Mean Absolute Boundary Error (MABE):** {results_dict.get('mabe', 'N/A'):.2f} seconds",
        f"- **Boundary Detection Rate (BDR):** {results_dict.get('bdr', 0) * 100:.2f}% (Tolerance: 30s)",
        f"- **Cohen's Kappa (Staging Agreement):** {results_dict.get('kappa', 'N/A'):.4f}\n",
        "## Awakening Quality (Grouped Performance)",
        "- **Group A (Clear Awakenings):**",
        f"  - MABE: {results_dict.get('mabe_group_a', 'N/A')} s",
        f"  - BDR:  {results_dict.get('bdr_group_a', 0) * 100:.2f} %",
        "- **Group B (Ambiguous Awakenings):**",
        f"  - MABE: {results_dict.get('mabe_group_b', 'N/A')} s",
        f"  - BDR:  {results_dict.get('bdr_group_b', 0) * 100:.2f} %",
        "- **Group C (Missed Awakenings):**",
        f"  - MABE: {results_dict.get('mabe_group_c', 'N/A')} s",
        f"  - BDR:  {results_dict.get('bdr_group_c', 0) * 100:.2f} %\n",
        "## Visualizations",
        "*(Note: Ensure paths to images are correct relative to this document)*",
        "- [Bland-Altman Plot](./bland_altman.png)",
        "- [Boundary Overlay](./boundary_overlay.png)",
        "- [Probability Timeline](./probability_timeline.png)"
    ]
    
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))
