import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Add project root to python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from configs.config import ProjectConfig as Config
from src.model import SleepBoundaryDetector
from src.data_loader import SleepTransitionDataset, load_boundary_data
from src.evaluation import compute_mabe, compute_bdr

def dummy_data_loader(config, seq_len=160, num_features=34):
    """
    Creates dummy data representing feature sequences for training
    since we only have 1 subject downloaded currently.
    This ensures the pipeline architecture works end-to-end.
    """
    print("Generating synthetic data for architecture testing...")
    
    # Simulate 5 subjects for training, 1 for validation
    train_data = []
    for i in range(5):
        features = torch.randn(seq_len, num_features)
        # Dummy labels: 0=Wake, 1=N1, 2=N2, 3=N3
        labels = torch.zeros(seq_len, dtype=torch.long)
        labels[seq_len//2:] = 2 # Transition to sleep
        
        train_data.append({
            'features': features.numpy(),
            'labels': labels.numpy(),
            'subject_id': f'Subj_train_{i}',
            'transition_type': 'SO'
        })
        
    val_data = [{
        'features': torch.randn(seq_len, num_features).numpy(),
        'labels': (torch.arange(seq_len) > seq_len//2).long().numpy() * 2,
        'subject_id': 'Subj_val_0',
        'transition_type': 'SO'
    }]
    
    train_dataset = SleepTransitionDataset(train_data, config)
    val_dataset = SleepTransitionDataset(val_data, config)
    
    train_loader = DataLoader(train_dataset, batch_size=config.model.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.model.batch_size, shuffle=False)
    
    return train_loader, val_loader

def train_model():
    print("="*50)
    print("PHASE 5: TRAINING CNN-BiLSTM-CRF MODEL")
    print("="*50)
    
    config = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    from src.real_data_loader import get_real_data_loader
    train_loader, val_loader, num_features = get_real_data_loader(config)
    
    model_config_dict = {
        'cnn_filters': config.model.cnn_filters,
        'hidden_size': config.model.lstm_hidden_size,
        'num_layers': config.model.lstm_num_layers,
        'num_tags': 5
    }
    model = SleepBoundaryDetector(input_dim=num_features, config=model_config_dict).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.model.learning_rate)
    
    print("\nStarting Training Loop...")
    epoch_losses = []
    import matplotlib.pyplot as plt

    for epoch in range(1, config.model.epochs + 1 if hasattr(config.model, 'epochs') else 6):
        model.train()
        total_loss = 0
        
        for batch_features, batch_labels, *rest in train_loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass: model returns CRF loss when labels are provided
            loss = model(batch_features, tags=batch_labels)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss/len(train_loader)
        epoch_losses.append(avg_loss)
        print(f"Epoch {epoch} | Train Loss (Negative Log Likelihood): {avg_loss:.4f}")
        
    # Plot the loss curve
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(epoch_losses) + 1), epoch_losses, marker='o', linestyle='-', color='b')
    plt.title('Training Loss (Negative Log Likelihood) Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    loss_plot_path = os.path.join(project_root, 'loss_plot.png')
    plt.savefig(loss_plot_path)
    print(f"Loss plot saved to {loss_plot_path}")

    print("\nTraining Complete! Saving weights...")
    os.makedirs(os.path.join(project_root, 'models'), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(project_root, 'models', 'cnn_bilstm_crf_latest.pth'))
    
    print("Evaluating on Validation Set...")
    model.eval()
    with torch.no_grad():
        for batch_features, batch_labels, *rest in val_loader:
            batch_features = batch_features.to(device)
            
            # Predict the state sequence
            predicted_sequence = model(batch_features)
            
            # Predict the exact boundary (epoch index)
            # The SleepBoundaryDetector predicts the boundary by finding the state shift
            if hasattr(model, 'predict_boundary'):
                boundary_idx = model.predict_boundary(batch_features)
                idx_val = boundary_idx[0].item() if hasattr(boundary_idx[0], 'item') else boundary_idx[0]
                print(f"Predicted Boundary Epoch Index: {idx_val}")
            
    print("\nPhase 5 architecture test successful. Ready for full dataset!")

if __name__ == "__main__":
    train_model()
