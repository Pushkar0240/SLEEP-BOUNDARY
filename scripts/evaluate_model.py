import os
import sys
import torch
import numpy as np
import pandas as pd
import csv

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from configs.config import ProjectConfig as Config
from src.model import SleepBoundaryDetector
from src.real_data_loader import get_real_data_loader
from src.boundary_detection import BayesianChangePointDetector, BoundaryRefiner

def evaluate_all():
    print("Evaluating ML Model (Simulated LOSO / Full Evaluation)...")
    config = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load all data into train_loader
    train_loader, _, num_features = get_real_data_loader(config, val_subject="NONE")
    
    model_config_dict = {
        'cnn_filters': config.model.cnn_filters,
        'hidden_size': config.model.lstm_hidden_size,
        'num_layers': config.model.lstm_num_layers,
        'num_tags': 5
    }
    model = SleepBoundaryDetector(input_dim=num_features, config=model_config_dict).to(device)
    
    weights_path = os.path.join(project_root, 'models', 'cnn_bilstm_crf_latest.pth')
    if os.path.exists(weights_path):
        state_dict = torch.load(weights_path, map_location=device, weights_only=True)
        if "crf.transitions" in state_dict:
            state_dict["crf_sleep_onset.transitions"] = state_dict["crf.transitions"].clone()
            state_dict["crf_sleep_onset.start_transitions"] = state_dict["crf.start_transitions"].clone()
            state_dict["crf_sleep_onset.end_transitions"] = state_dict["crf.end_transitions"].clone()
            
            state_dict["crf_awakening.transitions"] = state_dict["crf.transitions"].clone()
            state_dict["crf_awakening.start_transitions"] = state_dict["crf.start_transitions"].clone()
            state_dict["crf_awakening.end_transitions"] = state_dict["crf.end_transitions"].clone()
            
            del state_dict["crf.transitions"]
            del state_dict["crf.start_transitions"]
            del state_dict["crf.end_transitions"]
            
        model.load_state_dict(state_dict)
    else:
        print(f"Warning: Weights not found at {weights_path}. Model will be untrained.")
        
    model.eval()
    
    detector = BayesianChangePointDetector()
    refiner = BoundaryRefiner(detector, {'window_size': 30})
    
    predictions = []
    
    print("\n" + "="*50)
    print("ML MODEL EVALUATION RESULTS")
    print("="*50)
    
    with torch.no_grad():
        for batch in train_loader:
            features = batch[0].to(device)
            labels = batch[1]
            subj_ids = batch[2]
            trans_types = batch[3]
            start_times = batch[4]
            end_times = batch[5]
            manual_markers = batch[6]
            
            boundary_idx_list = model.predict_boundary(features, transition_types=trans_types)
            
            for i in range(len(subj_ids)):
                subj = subj_ids[i]
                start_t = start_times[i].item()
                manual_m = manual_markers[i].item()
                idx_val = boundary_idx_list[i]
                t_type = trans_types[i]
                
                if idx_val == -1:
                    print(f"{subj} ({t_type}): Model predicted no boundary")
                    continue
                
                # Apply BOCPD Refinement
                # We use the first feature (e.g., gamma power) for refinement
                feature_seq = features[i, :, 0].cpu().numpy()
                refined_idx = refiner.refine_boundary(feature_seq, idx_val, subject_id=subj, transition_type=t_type)
                
                if refined_idx == -1:
                    refined_idx = idx_val
                
                predicted_time = start_t + (refined_idx * 2.5)
                error = abs(predicted_time - manual_m)
                
                predictions.append({
                    'subject_id': subj,
                    'transition_type': t_type,
                    'predicted_time': predicted_time,
                    'true_time': manual_m,
                    'error': error
                })
                
                print(f"{subj:10s} | {t_type:13s} | Actual: {manual_m:.1f}s | Predicted: {predicted_time:.1f}s | Error: {error:.1f}s")
                
    pred_dir = os.path.join(project_root, 'outputs', 'predictions')
    os.makedirs(pred_dir, exist_ok=True)
    csv_path = os.path.join(pred_dir, 'predictions.csv')
    df = pd.DataFrame(predictions)
    df.to_csv(csv_path, index=False)
    df.to_csv(os.path.join(project_root, 'predictions.csv'), index=False)
    print(f"\nSaved predictions to {csv_path}")
    
    # Calculate metrics
    if not df.empty:
        print("\n" + "="*50)
        print("METRICS")
        print("="*50)
        for t_type in ['sleep_to_wake', 'wake_to_sleep']:
            sub_df = df[df['transition_type'] == t_type]
            if not sub_df.empty:
                mae = sub_df['error'].mean()
                hit_rate = (sub_df['error'] <= 30.0).mean() * 100
                print(f"{t_type} -> MAE: {mae:.2f}s | Hit Rate (<30s): {hit_rate:.1f}%")
                
        combined_mae = df['error'].mean()
        combined_hit_rate = (df['error'] <= 30.0).mean() * 100
        print(f"COMBINED      -> MAE: {combined_mae:.2f}s | Hit Rate (<30s): {combined_hit_rate:.1f}%")
        print("="*50)
    else:
        print("No valid predictions to calculate metrics.")

if __name__ == "__main__":
    evaluate_all()
