# Automated Sleep-Wake Boundary Detection and EEG Spectral Trajectory Framework

An end-to-end Python framework for automated sleep-wake transition boundary detection, spectral feature extraction, and high-density EEG segmentation. This repository provides algorithmic implementations for change-point detection on EEG spectral band dynamics, deep sequence modeling using a CNN-BiLSTM-CRF architecture, and automated dataset benchmarking against ground-truth sleep annotations.

---

## Technical Overview

### 1. Preprocessing and Channel Topography
The preprocessing pipeline ([src/preprocessing.py](file:///c:/Users/pushk/OneDrive/Desktop/SLEEP%20boundary/src/preprocessing.py)) processes continuous raw EEG recordings in European Data Format (EDF/EDF+):
- **Filtering**: Applies zero-phase notch filtering at 60 Hz (along with 120 Hz, 180 Hz, and 240 Hz harmonics) and FIR bandpass filtering across a target passband of 0.3–45.0 Hz (with a dedicated 80–150 Hz passband for high-frequency ripple analysis).
- **Artifact Detection**: Identifies peak amplitudes exceeding a configurable microvolt threshold (default 500 µV) and generates MNE annotation masks (`BAD_amplitude`) to exclude contaminated segments.
- **Topographical Channel Grouping**: Aggregates individual electrodes from standard 10-20/10-10 systems into four primary anatomical regions: Frontal, Central, Parietal, and Occipital.

### 2. Spectral Feature Extraction
The feature extraction engine ([src/features.py](file:///c:/Users/pushk/OneDrive/Desktop/SLEEP%20boundary/src/features.py), [ml_boundary_detection.py](file:///c:/Users/pushk/OneDrive/Desktop/SLEEP%20boundary/ml_boundary_detection.py)) computes multivariate spectral descriptors across 30-second epoch windows:
- **Welch Power Spectral Density (PSD)**: Log-transformed power across standard EEG frequency bands:
  - Delta ($\delta$): 0.5 – 4.0 Hz
  - Theta ($\theta$): 4.0 – 8.0 Hz
  - Alpha ($\alpha$): 8.0 – 12.0/13.0 Hz
  - Sigma ($\sigma$ / Spindles): 12.0 – 16.0 Hz
  - Beta ($\beta$): 13.0/16.0 – 30.0 Hz
  - Gamma ($\gamma$): 30.0 – 45.0 Hz
  - Ripple: 80.0 – 150.0 Hz
- **Derived Spectral Metrics**: Relative band powers, Spectral Entropy (normalized Shannon entropy of the PSD), Spectral Edge Frequency ($SEF_{95}$), $\alpha/\theta$ power ratios, and sliding-window band power linear slopes.

### 3. Automated Change-Point Detection Algorithm
The change-point boundary detection algorithm ([ml_boundary_detection.py](file:///c:/Users/pushk/OneDrive/Desktop/SLEEP%20boundary/ml_boundary_detection.py)) isolates transition points without manual stage scoring:
- **Search Space Restriction**: Restricts changepoint search to early recording hours for sleep-onset boundaries (Wake to N2 transition) and late recording hours for awakening boundaries (N2/REM to Wake transition).
- **Pruned Exact Linear Time (PELT)**: Employs the `ruptures` library using a Radial Basis Function (RBF) cost function on log-spectral power vectors to detect statistical shifts corresponding to stable N2 sleep onset and stable wakefulness awakening.
- **Window Extraction**: Formulates a Pre-10 / Post-10 epoch extraction window (10 epochs prior and 10 epochs following the detected boundary point).

### 4. Deep Sequence Architecture (CNN-BiLSTM-CRF)
For full-sequence sleep stage prediction, the framework includes a deep neural network architecture ([src/model.py](file:///c:/Users/pushk/OneDrive/Desktop/SLEEP%20boundary/src/model.py)):
- **1D CNN Feature Extractor**: Multi-layer 1D Convolutional blocks with Batch Normalization, ReLU activations, and Dropout.
- **Bidirectional LSTM (BiLSTM)**: Recurrent sequence modeling layer capturing temporal dependencies across consecutive epochs.
- **Conditional Random Field (CRF) Layer**: Enforces state transition constraints (e.g., prohibiting direct transitions from Wake to N3 or REM) and computes global sequence log-likelihoods via the forward algorithm and Viterbi decoding.
- **Focal Loss Objective**: Utilizes class-weighted Focal Loss ($\gamma = 2.0$) to mitigate severe class imbalance between dominant sleep stages and rare transition epochs.

---

## Directory Structure

```
SLEEP boundary/
├── ANPHY DATA/                       # Place raw EDF files and annotation files here
│   └── .gitkeep
├── boundary_plots/                   # Output directory for generated boundary visualization plots
│   └── .gitkeep
├── configs/                          # Configuration schemas and parameters
│   ├── __init__.py
│   └── config.py                     # Centralized dataclass configurations
├── models/                           # Saved model weight checkpoints (*.pth)
│   └── .gitkeep
├── output_fif/                       # Exported cropped transition window FIF files
│   └── .gitkeep
├── scripts/                          # Execution scripts for model training and evaluation
│   ├── evaluate_model.py             # Model checkpoint evaluation script
│   ├── extract_docs.py               # Documentation generator script
│   ├── plot_model_boundary.py        # Model prediction boundary plotter
│   ├── run_subject.py                # Single-subject analysis pipeline
│   ├── test_pipeline.py              # Synthetic pipeline test script
│   └── train_model.py                # Model training execution script
├── src/                              # Core Python source library
│   ├── __init__.py
│   ├── boundary_detection.py         # Boundary detection statistical routines
│   ├── data_loader.py                # PyTorch Dataset and DataLoader classes
│   ├── evaluation.py                 # Metric computation routines (MAE, RMSE, F1, Kappa)
│   ├── features.py                   # Feature extraction algorithms
│   ├── model.py                      # PyTorch CNN-BiLSTM-CRF & FocalLoss implementation
│   ├── preprocessing.py              # EEG loading, filtering, and channel grouping
│   └── real_data_loader.py           # Data loader interface for real EDF recordings
├── extract_transition_windows.py     # Crops raw EDF files into transition FIF windows
├── extraction of sleep wake transition window.xlsx # Ground-truth boundary annotation metadata
├── generate_final_report.py          # Generates final evaluation reports and CSV summary
├── ml_boundary_detection.py          # Change-point boundary detection pipeline script
├── run_full_benchmark.py             # Full dataset benchmarking execution script
├── save_cropped_fif.py               # Batch processor for cropping and saving FIF files
├── test_fast_psd.py                  # PSD calculation benchmark script
├── test_smoke.py                     # Pipeline integration smoke test
├── test_task1.py                     # Unit test for boundary detection logic
├── tune_pipeline.py                  # Hyperparameter tuning script
├── .gitignore                        # Git exclusion rules
├── requirements.txt                  # Python dependencies list
└── README.md                         # Project documentation
```

---

## Configuration Settings

Global parameters are defined in [configs/config.py](file:///c:/Users/pushk/OneDrive/Desktop/SLEEP%20boundary/configs/config.py) using structured dataclasses:

- **PathConfig**: Defines paths for raw EDF files, annotations, boundary metadata spreadsheet, and output directories.
- **PreprocessingConfig**: Sampling rate ($1000\text{ Hz}$ default), notch filter frequencies ($60\text{ Hz}$ plus harmonics), bandpass edges ($0.3 - 45.0\text{ Hz}$), epoch length ($30.0\text{ s}$ default), epoch overlap ($2.5\text{ s}$), and artifact threshold ($500.0\text{ }\mu\text{V}$).
- **ChannelConfig**: Standardized channel mappings for Frontal, Central, Parietal, and Occipital regions based on the international 10-20 system.
- **FeatureConfig**: Frequency band boundaries and trajectory sliding-window sizes.
- **ModelConfig**: CNN filter dimensions ($[32, 64, 128]$), LSTM hidden state size ($128$), dropout ($0.5$), learning rate ($10^{-4}$), batch size ($32$), and Focal Loss $\gamma$ ($2.0$).
- **EvaluationConfig**: Boundary tolerance window ($\pm 30.0\text{ s}$).

---

## Environment Setup and Installation

### Prerequisites
- Python 3.9 or higher
- Git

### Installation Steps

1. Clone the repository:
   ```bash
   git clone https://github.com/Pushkar0240/SLEEP-BOUNDARY.git
   cd SLEEP-BOUNDARY
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   
   # Windows (PowerShell)
   .\venv\Scripts\Activate.ps1

   # Linux / macOS
   source venv/bin/activate
   ```

3. Install required Python packages:
   ```bash
   pip install -r requirements.txt
   ```

---

## Data Setup Instructions

The raw EEG recordings and exported artifacts are excluded from version control via [.gitignore](file:///c:/Users/pushk/OneDrive/Desktop/SLEEP%20boundary/.gitignore). To set up the workspace for processing:

1. **Raw EEG Files**: Place raw EDF/EDF+ subject files in the `ANPHY DATA/` directory (e.g., `ANPHY DATA/EPCTL01/`, `ANPHY DATA/EPCTL02/`, etc.).
2. **Boundary Spreadsheet**: Verify that `extraction of sleep wake transition window.xlsx` is located in the root project directory. This spreadsheet contains ground-truth onset and awakening timestamp markers for validation.

---

## Pipeline Execution Guide

### 1. Run Pipeline Integration Smoke Test
Executes synthetic data generation, preprocessing, feature extraction, and model forward passes to verify environment sanity:
```bash
python test_smoke.py
```

### 2. Execute Automated Boundary Detection Benchmark
Runs multivariate change-point detection across subjects and computes prediction errors against ground-truth boundary annotations:
```bash
python run_full_benchmark.py
```

### 3. Export Cropped Transition Windows to FIF Format
Crops continuous raw EDF files into Pre-10 / Post-10 epoch transition segments around detected boundaries and saves them to `output_fif/`:
```bash
python save_cropped_fif.py
```

### 4. Generate Final Error and Performance Reports
Generates detailed CSV summaries and statistical error distributions:
```bash
python generate_final_report.py
```

### 5. Train and Evaluate Neural Models
To train the CNN-BiLSTM-CRF sequence model on extracted features:
```bash
python scripts/train_model.py
```

To evaluate a trained model checkpoint against test data:
```bash
python scripts/evaluate_model.py
```

---

## Evaluation Metrics

Model performance and change-point accuracy are evaluated using metrics implemented in [src/evaluation.py](file:///c:/Users/pushk/OneDrive/Desktop/SLEEP%20boundary/src/evaluation.py):

- **Mean Absolute Error (MAE)**: Average temporal distance between predicted boundary $t_{\text{pred}}$ and ground-truth boundary $t_{\text{true}}$:
  $$\text{MAE} = \frac{1}{N} \sum_{i=1}^{N} |t_{\text{pred}, i} - t_{\text{true}, i}|$$
- **Root Mean Square Error (RMSE)**: Penalizes large boundary estimation errors:
  $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (t_{\text{pred}, i} - t_{\text{true}, i})^2}$$
- **Tolerance Accuracy ($\text{Acc}_{\tau}$)**: Percentage of subjects whose predicted boundary falls within a specified time window $\tau$ (e.g., $\tau = \pm 30\text{ s}$ or $\pm 60\text{ s}$):
  $$\text{Acc}_{\tau} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}(|t_{\text{pred}, i} - t_{\text{true}, i}| \le \tau)$$
- **Sequence Metrics**: Macro-averaged F1-score, Cohen's Kappa coefficient ($\kappa$), and per-class confusion matrices for multi-stage sleep classification.

---

## License

This software codebase is maintained for academic and clinical research on sleep-wake boundary dynamics. Raw EEG data files and subject annotations are subject to organizational data governance and privacy agreements.
