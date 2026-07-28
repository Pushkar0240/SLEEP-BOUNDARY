import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import re
from typing import Dict, List, Tuple, Any

class SleepTransitionDataset(Dataset):
    """
    Custom PyTorch Dataset for sleep-wake transition sequences.
    Returns (feature_sequence, labels, subject_id, transition_type).
    """
    def __init__(self, data: List[Dict[str, Any]], config: Any):
        """
        Args:
            data: List of dictionaries containing preprocessed feature sequences and labels
            config: Configuration object
        """
        self.data = data
        self.config = config

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, str]:
        item = self.data[idx]
        
        # feature_sequence shape: (seq_len, num_features)
        feature_sequence = torch.tensor(item['features'], dtype=torch.float32)
        
        # labels shape: (seq_len,)
        labels = torch.tensor(item['labels'], dtype=torch.long)
        
        subject_id = item['subject_id']
        transition_type = item['transition_type']  # 'SO' or 'AW'
        
        return feature_sequence, labels, subject_id, transition_type


def parse_timestamp(ts_str: str) -> float:
    """Parse string timestamps like '3840 s', '30960  s', '26880s', '90s ' to float."""
    if pd.isna(ts_str) or not str(ts_str).strip():
        return np.nan
    # Remove 's' and whitespace, then convert to float
    clean_str = re.sub(r'[^0-9.]', '', str(ts_str))
    if clean_str:
        return float(clean_str)
    return np.nan


def load_boundary_data(xlsx_path: str) -> List[Dict[str, Any]]:
    """
    Parse the xlsx file into a structured list of dictionaries containing boundary information.
    """
    try:
        df = pd.read_excel(xlsx_path, sheet_name='Sheet1')
        
        col_subject = df.columns[0]
        col_so_marker = df.columns[1]
        col_so_start = df.columns[2]
        col_so_end = df.columns[3]
        col_aw_marker = df.columns[6]
        col_aw_start = df.columns[7]
        col_aw_end = df.columns[8]
        col_aw_type = df.columns[12]
        col_group = df.columns[11]

        extracted_data = []

        for _, row in df.iterrows():
            subject_no = str(row[col_subject]).replace('*', '').strip()
            
            if not subject_no or subject_no.lower() == 'nan' or 'group' in subject_no.lower() or not subject_no.isdigit():
                continue

            record = {
                'subject_id': f"EPCTL{int(subject_no):02d}",
                'group': str(row[col_group]).strip(),
                'aw_type': str(row[col_aw_type]).strip(),
                
                # Sleep Onset (SO)
                'so_marker': parse_timestamp(row[col_so_marker]),
                'so_window_start': parse_timestamp(row[col_so_start]),
                'so_window_end': parse_timestamp(row[col_so_end]),
                
                # Awakening (AW)
                'aw_marker': parse_timestamp(row[col_aw_marker]),
                'aw_window_start': parse_timestamp(row[col_aw_start]),
                'aw_window_end': parse_timestamp(row[col_aw_end]),
            }
            extracted_data.append(record)

        return extracted_data

    except Exception as e:
        print(f"Error loading boundary data from {xlsx_path}: {e}")
        return []


def create_dataset(preprocessed_data: List[Dict[str, Any]], config: Any) -> SleepTransitionDataset:
    return SleepTransitionDataset(preprocessed_data, config)


def create_dataloaders(dataset: SleepTransitionDataset, losocv_fold: str, batch_size: int = 1) -> Tuple[DataLoader, DataLoader]:
    train_data = []
    val_data = []
    
    for item in dataset.data:
        if item['subject_id'] == losocv_fold:
            val_data.append(item)
        else:
            train_data.append(item)
            
    train_dataset = SleepTransitionDataset(train_data, dataset.config)
    val_dataset = SleepTransitionDataset(val_data, dataset.config)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader
