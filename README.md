# Automated Sleep-Wake Boundary Detection and High-Density EEG Spectral Trajectory Framework

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![MNE-Python](https://img.shields.io/badge/MNE--Python-1.0%2B-green.svg)](https://mne.tools/)
[![Dash](https://img.shields.io/badge/Dash-Plotly-008080.svg)](https://dash.plotly.com/)
[![License](https://img.shields.io/badge/License-Academic-lightgrey.svg)]()

An end-to-end Python framework for automated sleep-wake transition boundary detection, high-density EEG spectral trajectory modeling, and real-time interactive EEG visualization. This repository provides state-of-the-art statistical change-point detection algorithms (Pruned Exact Linear Time - PELT, Bayesian Online Change-Point Detection - BOCPD), deep neural sequence models (CNN-BiLSTM-CRF with Focal Loss), an interactive Plotly Dash web application for clinical EEG inspection, and comprehensive dataset benchmarking against ground-truth sleep annotations.

---

## Key Features

- **Automated Change-Point Boundary Detection**: High-precision statistical detection of sleep-onset (Wake $\to$ N2 transition) and awakening (N2/N3/REM $\to$ Wake transition) boundaries using band-power spectral dynamics ($\delta+\sigma$ vs $\alpha+\beta$) and PELT change-point segmentation.
- **Deep Sequence Architecture (CNN-BiLSTM-CRF)**: Deep neural network for joint temporal feature extraction and sequence labeling, incorporating transition topology constraints via Viterbi decoding and handling class imbalance via Focal Loss ($\gamma = 2.0$).
- **Interactive Research EEG Viewer (`app/eeg_viewer.py`)**: A modern, interactive Plotly Dash web application featuring multi-channel waveform trace visualization, dynamic gain/offset adjustments, zero-phase digital filtering, anatomical montage selection (10-20/10-10 systems), real-time Welch PSD & spectrogram views, synchronized hypnogram timeline overlays, and interactive boundary annotation tools.
- **Topographical Channel Grouping**: Automated mapping and aggregation of high-density EEG channels into Frontal, Central, Parietal, and Occipital anatomical regions.
- **Export & Benchmarking Tools**: Standardized FIF format exporter for cropped Pre-10 / Post-10 epoch transition windows and automated benchmark report generation yielding CSV data and executive Markdown summaries.

---

## Technical Overview

### 1. Preprocessing & Topographical Signal Processing
The preprocessing pipeline ([src/preprocessing.py](file:///c:/Users/pushk/OneDrive/Desktop/SLEEP%20boundary/src/preprocessing.py)) handles raw continuous European Data Format (EDF/EDF+) recordings:
- **Filtering**: Applies zero-phase notch filtering at 60 Hz (plus 120 Hz, 180 Hz, and 240 Hz harmonics) and FIR bandpass filtering across a primary 0.3–45.0 Hz passband (with a secondary 80–150 Hz passband for high-frequency ripple analysis).
- **Artifact Rejection**: Microvolt thresholding ($500\,\mu\text{V}$ default) generates MNE annotation masks (`BAD_amplitude`) to exclude contaminated segments.
- **Channel Topography**: Groups standard 10-20/10-10 system electrodes into anatomical regions:
  - **Frontal**: Fp1, Fp2, AF3, AF4, AF7, AF8, F1, F2, F3, F4, F5, F6, F7, F8, Fz
  - **Central**: FC1, FC2, FC3, FC4, FC5, FC6, C1, C2, C3, C4, C5, C6, Cz
  - **Parietal**: CP1, CP2, CP3, CP4, CP5, CP6, P1, P2, P3, P4, P5, P6, P7, P8, Pz
  - **Occipital**: PO3, PO4, PO7, PO8, O1, O2, Oz

### 2. Spectral Feature Extraction
The feature engine ([src/features.py](file:///c:/Users/pushk/OneDrive/Desktop/SLEEP%20boundary/src/features.py), [ml_boundary_detection.py](file:///c:/Users/pushk/OneDrive/Desktop/SLEEP%20boundary/ml_boundary_detection.py)) computes multivariate spectral descriptors across 30-second epoch windows:
- **Welch Power Spectral Density (PSD)**:
  - Delta ($\delta$): 0.5 – 4.0 Hz
  - Theta ($\theta$): 4.0 – 8.0 Hz
  - Alpha ($\alpha$): 8.0 – 13.0 Hz
  - Sigma ($\sigma$ / Spindles): 12.0 – 16.0 Hz
  - Beta ($\beta$): 13.0 – 30.0 Hz
  - Gamma ($\gamma$): 30.0 – 45.0 Hz
  - Ripple: 80.0 – 150.0 Hz
- **Derived Metrics**: Relative band powers, Spectral Entropy (normalized Shannon entropy of PSD), Spectral Edge Frequency ($SEF_{95}$), $\alpha/\theta$ power ratios, sliding-window band power linear slopes, and composite Sleep Ratio $[(\delta + \sigma) - (\alpha + \beta)]$.

### 3. Change-Point Boundary Detection Algorithm
The change-point boundary detection algorithm ([ml_boundary_detection.py](file:///c:/Users/pushk/OneDrive/Desktop/SLEEP%20boundary/ml_boundary_detection.py)) isolates transition points without manual stage scoring:
- **Search Window Restriction**: Restricts search to early recording hours (default 90 min) for sleep-onset boundaries (Wake to N2) and late recording hours (default 90 min) for awakening boundaries (N2/N3/REM to Wake).
- **Pruned Exact Linear Time (PELT)**: Uses `ruptures` with Radial Basis Function (RBF) cost model ($\text{pen} = 2.5$) on log-spectral power vectors ($(\delta+\sigma)$ vs $(\alpha+\beta)$) to detect statistical shifts.
- **Window Extraction**: Formulates a Pre-10 / Post-10 epoch extraction window (10 epochs prior and 10 epochs following the detected boundary point).

### 4. Deep Sequence Architecture (CNN-BiLSTM-CRF)
For sequence modeling and state labeling, the framework incorporates a PyTorch neural network ([src/model.py](file:///c:/Users/pushk/OneDrive/Desktop/SLEEP%20boundary/src/model.py)):
- **1D CNN Feature Extractor**: Multi-layer 1D Convolutional blocks (64 $\to$ 128 $\to$ 256 channels) with Batch Normalization, ReLU activations, and Dropout.
- **Bidirectional LSTM (BiLSTM)**: 2-layer BiLSTM capturing bidirectional temporal context across consecutive epochs.
- **Dual CRF Layers**: Dedicated Conditional Random Field layers (`crf_sleep_onset` and `crf_awakening`) enforcing transition topological constraints (preventing direct Wake $\to$ N3/REM jumps) and decoding globally optimal stage paths via Viterbi decoding.
- **Focal Loss Objective**: Class-weighted Focal Loss ($\gamma = 2.0$) addressing class imbalance between dominant sleep stages and rare transition epochs.

---

## Directory Structure

```
SLEEP boundary/
├── app/                              # Plotly Dash Interactive Web Application
│   ├── components/                   # UI Components (Trace, Spectral, Filter, Hypnogram, Montage, Annotation, Export)
│   │   ├── annotation_panel.py       # Boundary annotation editor
│   │   ├── export_panel.py           # FIF & report export controls
│   │   ├── file_upload.py            # EDF file upload header
│   │   ├── filter_panel.py           # Digital filter control panel
│   │   ├── hypnogram.py              # Hypnogram overlay viewer
│   │   ├── montage_controls.py       # 10-20/10-10 topographical montage panel
│   │   ├── spectral_view.py          # Real-time PSD & spectrogram panel
│   │   └── trace_view.py             # Multi-channel EEG trace display
│   └── eeg_viewer.py                 # Modular Dash web app entry point
├── configs/                          # Dataclass configuration schemas
│   ├── __init__.py
│   └── config.py                     # Centralized project configuration settings
├── data/                             # Data directory structure
│   ├── ground_truth/                 # Boundary ground-truth annotation spreadsheet
│   ├── processed/                    # Processed feature matrices and intermediate outputs
│   └── raw/                          # Raw EDF/EDF+ subject recordings
├── models/                           # PyTorch saved model weight checkpoints (*.pth)
├── output_fif/                       # Exported cropped transition window FIF files
├── outputs/                          # Generated predictions, figures, and error reports
│   ├── figures/                      # Per-subject boundary plot visualizations
│   └── predictions/                  # Model prediction outputs
├── scripts/                          # Pipeline execution & benchmark scripts
│   ├── evaluate_model.py             # Model checkpoint evaluation script
│   ├── extract_docs.py               # Documentation generator script
│   ├── extract_transition_windows.py # Crops EDF recordings around boundaries
│   ├── generate_final_report.py      # Automated benchmark error report generator
│   ├── plot_model_boundary.py        # Boundary plot visualization generator
│   ├── run_subject.py                # Single-subject analysis script
│   ├── save_cropped_fif.py           # Batch exporter for transition FIF files
│   ├── test_pipeline.py              # Synthetic pipeline test script
│   ├── train_model.py                # CNN-BiLSTM-CRF training script
│   └── tune_pipeline.py              # Systematic hyperparameter tuning sweep
├── src/                              # Core Python library
│   ├── __init__.py
│   ├── boundary_detection.py         # Statistical change-point & BOCPD routines
│   ├── data_loader.py                # PyTorch Dataset and DataLoader classes
│   ├── evaluation.py                 # Performance evaluation metrics (MAE, RMSE, Acc_tau, F1, Kappa)
│   ├── features.py                   # PSD, band power, and spectral feature extraction
│   ├── model.py                      # CNN-BiLSTM-CRF & Focal Loss PyTorch module
│   ├── preprocessing.py              # Filtering, artifact masking, channel grouping
│   └── real_data_loader.py           # EDF dataset loader interface
├── tests/                            # Integration test suite
│   └── test_smoke.py                 # Environment and feature smoke test
├── eeg_viewer.py                     # Root Dash application runner
├── ml_boundary_detection.py          # Standalone change-point detection pipeline script
├── per_subject_error_report.csv      # Detailed CSV error benchmark report
├── requirements.txt                  # Python dependencies
├── run_full_benchmark.py             # Root full-dataset benchmarking execution script
├── test_fast_psd.py                  # PSD calculation benchmark script
├── test_smoke.py                     # Model and boundary detection smoke test
├── test_task1.py                     # Real-subject boundary verification test
├── FINAL_REPORT.md                   # Comprehensive executive evaluation report
└── README.md                         # Project documentation
```

---

## Configuration Settings

Project settings are centrally defined in [configs/config.py](file:///c:/Users/pushk/OneDrive/Desktop/SLEEP%20boundary/configs/config.py) using typed dataclasses:

- **PathConfig**: Root paths for raw EDF files, ground truth spreadsheets, processed features, models, figures, and predictions.
- **PreprocessingConfig**: Sampling rate ($1000\text{ Hz}$), notch frequencies ($60\text{ Hz}$ + harmonics), bandpass passbands ($0.3–45.0\text{ Hz}$ main, $80.0–150.0\text{ Hz}$ ripple), epoch length ($30.0\text{ s}$), epoch overlap ($2.5\text{ s}$), artifact threshold ($500.0\,\mu\text{V}$).
- **ChannelConfig**: 10-20/10-10 topographical region mapping (Frontal, Central, Parietal, Occipital).
- **FeatureConfig**: Frequency band boundaries and sliding trajectory window sizes ($[5, 10, 20]$ epochs).
- **ModelConfig**: CNN filters ($[32, 64, 128]$), LSTM hidden size ($128$), dropout ($0.5$), learning rate ($10^{-4}$), batch size ($32$), Focal Loss $\gamma$ ($2.0$).
- **EvaluationConfig**: Boundary tolerance window ($\tau = \pm 30.0\text{ s}$).

---

## Environment Setup & Installation

### Prerequisites
- Python 3.9 or higher
- Git

### Installation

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

1. **Raw EDF Files**: Place subject raw EDF/EDF+ files in `data/raw/` or `ANPHY DATA/` (e.g., `ANPHY DATA/EPCTL01/`, `ANPHY DATA/EPCTL02/`, etc.).
2. **Ground Truth Spreadsheet**: Verify `extraction of sleep wake transition window.xlsx` is present in `data/ground_truth/` or the project root.

---

## User Guide & Pipeline Execution

### 1. Launch Interactive EEG Viewer Web App
Launch the Plotly Dash web application for interactive multi-channel signal inspection, spectral power analysis, and boundary editing:
```bash
python app/eeg_viewer.py
```
Open `http://127.0.0.1:8050` in your web browser.

### 2. Run Test Suite & Sanity Checks
Verify environment sanity and model component functionality:
```bash
# Model & boundary detection smoke test
python test_smoke.py

# Configuration & data loading test
python tests/test_smoke.py

# Real-subject boundary detection verification
python test_task1.py
```

### 3. Execute Full Dataset Benchmark
Execute change-point detection across all subject recordings and generate performance evaluations:
```bash
python run_full_benchmark.py
```
Or generate the detailed CSV error report and Markdown summary:
```bash
python scripts/generate_final_report.py
```

### 4. Hyperparameter Tuning Sweep
Run systematic parameter grid search over search window lengths and spectral feature combinations:
```bash
python scripts/tune_pipeline.py
```

### 5. Export Cropped Transition Windows (FIF Format)
Crop raw EDF files into Pre-10 / Post-10 epoch transition segments around detected boundaries:
```bash
python scripts/save_cropped_fif.py
```

### 6. Train & Evaluate Deep Sequence Models
To train the CNN-BiLSTM-CRF sequence model:
```bash
python scripts/train_model.py
```
To evaluate a trained checkpoint:
```bash
python scripts/evaluate_model.py
```

---

## Evaluation Metrics & Benchmark Summary

### Metric Definitions
- **Mean Absolute Error (MAE)**: Average temporal distance (in epochs and minutes) between predicted boundary $t_{\text{pred}}$ and ground-truth boundary $t_{\text{true}}$:
  $$\text{MAE} = \frac{1}{N} \sum_{i=1}^{N} |t_{\text{pred}, i} - t_{\text{true}, i}|$$
- **Root Mean Square Error (RMSE)**: Penalizes large temporal estimation discrepancies:
  $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (t_{\text{pred}, i} - t_{\text{true}, i})^2}$$
- **Tolerance Accuracy ($\text{Acc}_{\tau}$)**: Proportion of boundaries predicted within tolerance $\tau$ (e.g., $\pm 30\text{ s}$, $\pm 60\text{ s}$, or $\le 5\text{ min}$).

### Benchmark Summary (13 Subjects Dataset)

| Metric Category | Overall (13 Subjects) | Clean / Unflagged (12 Subjects) |
| :--- | :---: | :---: |
| **Total Evaluated Subjects** | 13 | 12 |
| **Mean Sleep Onset Error** | 33.2 epochs (~16.6 min) | **29.25 epochs (~14.6 min)** |
| **Median Sleep Onset Error** | 20.0 epochs (~10.0 min) | **19.50 epochs (~9.8 min)** |
| **Mean Awakening Error** | 28.8 epochs (~14.4 min) | **23.67 epochs (~11.8 min)** |
| **Median Awakening Error** | 22.0 epochs (~11.0 min) | **16.50 epochs (~8.3 min)** |
| **Exact Onset Matches (0 Epoch Error)** | 2 subjects (Subj 24, 29) | 2 subjects (Subj 24, 29) |
| **Exact Awakening Matches (0 Epoch Error)** | 4 subjects (Subj 2, 11, 22, 24) | 4 subjects (Subj 2, 11, 22, 24) |

*For complete per-subject breakdown tables and statistical distributions, see [FINAL_REPORT.md](file:///c:/Users/pushk/OneDrive/Desktop/SLEEP%20boundary/FINAL_REPORT.md) and [per_subject_error_report.csv](file:///c:/Users/pushk/OneDrive/Desktop/SLEEP%20boundary/per_subject_error_report.csv).*

---

## License

This codebase is provided for academic and clinical sleep research. Subject EEG recordings and annotation files are governed by organizational data sharing agreements.
