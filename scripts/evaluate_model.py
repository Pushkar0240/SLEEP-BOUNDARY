import os
import sys
import torch
import numpy as np

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from configs.config import ProjectConfig as Config
from src.model import SleepBoundaryDetector
from src.real_data_loader import get_real_data_loader

def evaluate_all():
    print("Evaluating ML Model across all datasets...")
    config = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load data
    train_loader, val_loader, num_features = get_real_data_loader(config, val_subject="EPCTL29")
    
    model_config_dict = {
        'cnn_filters': config.model.cnn_filters,
        'hidden_size': config.model.lstm_hidden_size,
        'num_layers': config.model.lstm_num_layers,
        'num_tags': 5
    }
    model = SleepBoundaryDetector(input_dim=num_features, config=model_config_dict).to(device)
    
    weights_path = os.path.join(project_root, 'models', 'cnn_bilstm_crf_latest.pth')
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    else:
        print(f"Error: Weights not found at {weights_path}")
        return
        
    model.eval()
    
    all_loaders = [("Train Set", train_loader), ("Validation Set", val_loader)]
    
    errors = []
    
    print("\n" + "="*50)
    print("ML MODEL EVALUATION RESULTS")
    print("="*50)
    
    with torch.no_grad():
        for split_name, loader in all_loaders:
            for batch in loader:
                # Unpack batch (bs=1 usually)
                features = batch[0].to(device)
                labels = batch[1]
                subj_ids = batch[2]
                trans_types = batch[3]
                start_times = batch[4]
                end_times = batch[5]
                manual_markers = batch[6]
                
                # Predict boundary epoch index
                boundary_idx_list = model.predict_boundary(features)
                
                for i in range(len(subj_ids)):
                    subj = subj_ids[i]
                    start_t = start_times[i].item()
                    manual_m = manual_markers[i].item()
                    idx_val = boundary_idx_list[i]
                    
                    if idx_val == -1:
                        # Model couldn't find a boundary
                        print(f"{subj} ({split_name}): Model predicted no boundary")
                        continue
                        
                    # Calculate time: step size was 2.5s (5s epoch - 2.5s overlap)
                    predicted_time = start_t + (idx_val * 2.5)
                    error = abs(predicted_time - manual_m)
                    errors.append(error)
                    
                    print(f"{subj:10s} | Actual: {manual_m:.1f}s | Predicted: {predicted_time:.1f}s | Error: {error:.1f}s")
                    
    if errors:
        mean_error = sum(errors) / len(errors)
        print("="*50)
        print(f"Mean Absolute Error (ML Model): {mean_error:.2f} seconds")
        print("="*50)
    else:
        print("No valid predictions to calculate error.")

if __name__ == "__main__":
    evaluate_all()
