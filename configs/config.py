import os
from dataclasses import dataclass, field
from typing import List, Dict, Tuple

@dataclass
class PathConfig:
    project_root: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir: str = os.path.join(project_root, "data", "raw")
    processed_dir: str = os.path.join(project_root, "data", "processed")
    boundary_info_path: str = os.path.join(project_root, "data", "ground_truth", "extraction of sleep wake transition window.xlsx")
    output_dir: str = os.path.join(project_root, "outputs")
    predictions_dir: str = os.path.join(output_dir, "predictions")
    model_save_dir: str = os.path.join(project_root, "models")
    results_dir: str = os.path.join(output_dir, "figures")

@dataclass
class PreprocessingConfig:
    sampling_rate: int = 1000
    notch_freq: int = 60
    notch_harmonics: List[int] = field(default_factory=lambda: [120, 180, 240])
    bandpass: Tuple[float, float] = (0.3, 45.0)
    ripple_bandpass: Tuple[float, float] = (80.0, 150.0)
    epoch_length: float = 5.0
    epoch_overlap: float = 2.5
    artifact_threshold_uv: float = 500.0

@dataclass
class ChannelConfig:
    # Based on 10-10 system standard channels, grouped into regions
    frontal: List[str] = field(default_factory=lambda: [
        'Fp1', 'Fp2', 'AF3', 'AF4', 'AF7', 'AF8', 'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'Fz'
    ])
    central: List[str] = field(default_factory=lambda: [
        'FC1', 'FC2', 'FC3', 'FC4', 'FC5', 'FC6', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'Cz'
    ])
    parietal: List[str] = field(default_factory=lambda: [
        'CP1', 'CP2', 'CP3', 'CP4', 'CP5', 'CP6', 'P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8', 'Pz'
    ])
    occipital: List[str] = field(default_factory=lambda: [
        'PO3', 'PO4', 'PO7', 'PO8', 'O1', 'O2', 'Oz'
    ])
    
    @property
    def regions(self) -> Dict[str, List[str]]:
        return {
            'frontal': self.frontal,
            'central': self.central,
            'parietal': self.parietal,
            'occipital': self.occipital
        }

@dataclass
class FeatureConfig:
    freq_bands: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        'delta': (0.5, 4.0),
        'theta': (4.0, 8.0),
        'alpha': (8.0, 13.0),
        'beta': (13.0, 30.0),
        'gamma': (30.0, 45.0),
        'ripple': (80.0, 150.0)
    })
    trajectory_window_sizes: List[int] = field(default_factory=lambda: [5, 10, 20])  # in epochs

@dataclass
class ModelConfig:
    cnn_filters: List[int] = field(default_factory=lambda: [32, 64, 128])
    lstm_hidden_size: int = 128
    lstm_num_layers: int = 2
    dropout: float = 0.5
    learning_rate: float = 1e-4
    batch_size: int = 32
    focal_loss_gamma: float = 2.0
    epochs: int = 100

@dataclass
class EvaluationConfig:
    boundary_tolerance_sec: float = 30.0

@dataclass
class SubjectGroupConfig:
    group_A: List[str] = field(default_factory=lambda: ['S01', 'S02', 'S03'])
    group_B: List[str] = field(default_factory=lambda: ['S04', 'S05'])
    group_C: List[str] = field(default_factory=lambda: ['S06', 'S07'])

@dataclass
class ProjectConfig:
    paths: PathConfig = field(default_factory=PathConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    channels: ChannelConfig = field(default_factory=ChannelConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    subject_groups: SubjectGroupConfig = field(default_factory=SubjectGroupConfig)

# Provide a default global config instance
config = ProjectConfig()
