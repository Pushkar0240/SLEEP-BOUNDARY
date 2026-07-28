import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from configs.config import ProjectConfig as Config
from src.model import SleepBoundaryDetector
from src.real_data_loader import get_real_data_loader

def plot_model_boundary():
    config = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    train_loader, val_loader, num_features = get_real_data_loader(config, val_subject="EPCTL04")
    
    model_config_dict = {
        'cnn_filters': config.model.cnn_filters,
        'hidden_size': config.model.lstm_hidden_size,
        'num_layers': config.model.lstm_num_layers,
        'num_tags': 5
    }
    
    model = SleepBoundaryDetector(input_dim=num_features, config=model_config_dict).to(device)
    model_path = os.path.join(project_root, 'models', 'cnn_bilstm_crf_latest.pth')
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    
    plots_dir = os.path.join(project_root, 'boundary_plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    loaders_to_plot = [("Training", train_loader), ("Validation", val_loader)]
    
    with torch.no_grad():
        for split_name, loader in loaders_to_plot:
            for batch in loader:
                batch_features = batch[0].to(device)
            subject_id = batch[2][0]
            start_time = batch[4][0].item()
            end_time = batch[5][0].item()
            manual_marker = batch[6][0].item()
            
            features_np = batch_features[0].cpu().numpy()
            gamma_smoothed = features_np[:, 0]
            ripple_smoothed = features_np[:, 1]
            
            boundary_idx = model.predict_boundary(batch_features)
            idx_val = boundary_idx[0].item() if hasattr(boundary_idx[0], 'item') else boundary_idx[0]
            
            epoch_sec = 5.0
            overlap_sec = 2.5
            
            if idx_val == -1:
                print(f"[{subject_id}] Model failed to find a valid state transition.")
                boundary_time = start_time
            else:
                boundary_time = start_time + (idx_val * (epoch_sec - overlap_sec))
            
            print("========================================")
            print(f"Subject:                {subject_id}")
            print(f"Manual Boundary Marker: {manual_marker} s")
            print(f"Predicted ML Boundary:  {boundary_time} s")
            print(f"Absolute Error:         {abs(boundary_time - manual_marker):.2f} seconds")
            print("========================================")
            
            plt.figure(figsize=(12, 6))
            time_axis = np.linspace(start_time, end_time, len(gamma_smoothed))
            
            plt.plot(time_axis, gamma_smoothed / np.max(gamma_smoothed), label='Gamma Trajectory (Normalized)')
            plt.plot(time_axis, ripple_smoothed / np.max(ripple_smoothed), label='Ripple Trajectory (Normalized)')
            
            plt.axvline(x=manual_marker, color='red', linestyle='--', label='Manual Boundary (Ground Truth)')
            plt.axvline(x=boundary_time, color='green', linestyle='-', linewidth=2, label='Predicted ML Boundary (CNN-BiLSTM-CRF)')
            
            plt.title(f"Sleep-Wake Boundary Detection ({subject_id} - {split_name} Set) using Generalized Model")
            plt.xlabel("Time (seconds)")
            plt.ylabel("Normalized Spectral Power")
            plt.legend()
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"boundary_{subject_id}_{timestamp}.png"
            plot_path = os.path.join(plots_dir, filename)
            plt.savefig(plot_path)
            print(f"Plot saved to {plot_path}")

if __name__ == "__main__":
    plot_model_boundary()
