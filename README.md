# Sleep-Wake Boundary Detection & Signal Analysis Framework

A comprehensive machine learning and signal processing pipeline for automated sleep-wake transition boundary detection, spectral feature extraction, and high-density EEG segmentation.

---

## 📁 Repository Structure

```
SLEEP boundary/
├── ANPHY DATA/                       # [Git Ignored] Place raw dataset files here
│   ├── raw_edf/                      # Raw .edf EEG files (sub-XX.edf or sub-XX/*.edf)
│   ├── annotations/                  # Staging and annotation files
│   └── .gitkeep
├── boundary_plots/                   # [Git Ignored] Output directory for generated boundary plots
│   └── .gitkeep
├── configs/                          # Configuration parameters (channels, epoch length, models)
│   ├── __init__.py
│   └── config.py
├── models/                           # [Git Ignored] Saved model checkpoints (*.pth, *.pkl)
│   └── .gitkeep
├── output_fif/                       # [Git Ignored] Exported cropped transition window FIF files
│   └── .gitkeep
├── scripts/                          # Execution scripts for training & evaluation
│   ├── evaluate_model.py
│   ├── extract_docs.py
│   ├── plot_model_boundary.py
│   ├── run_subject.py
│   ├── test_pipeline.py
│   └── train_model.py
├── src/                              # Core library source code
│   ├── __init__.py
│   ├── boundary_detection.py
│   ├── data_loader.py
│   ├── evaluation.py
│   ├── features.py
│   ├── model.py
│   ├── preprocessing.py
│   └── real_data_loader.py
├── extract_transition_windows.py     # Crops raw EDF into onset/awakening transition FIFs
├── extraction of sleep wake transition window.xlsx # Metadata boundary definitions spreadsheet
├── generate_final_report.py          # Generates final evaluation report & subject summary
├── ml_boundary_detection.py          # Change-point detection & ML spectral boundary algorithm
├── run_full_benchmark.py             # Full dataset benchmarking execution script
├── save_cropped_fif.py               # Batch processor to crop and save transition windows
├── test_fast_psd.py                  # Optimized Welch PSD benchmark test
├── test_smoke.py                     # Pipeline smoke testing
├── test_task1.py                     # Boundary detection accuracy unit test
├── tune_pipeline.py                  # Parameter tuning script
├── .gitignore                        # Git exclusion rules for raw data & outputs
├── requirements.txt                  # Python dependencies
└── README.md                         # Project documentation
```

---

## ⚙️ Data Setup Instructions

> **Note**: Heavy data files and generated outputs (`ANPHY DATA/`, `output_fif/`, `.fif`, `.edf`, trained models) are excluded from Git version control via `.gitignore`.

To set up the workspace on a new machine or for a new collaborator:

1. **Place Raw Data**:
   - Create or use the `ANPHY DATA/` directory.
   - Place raw EDF files inside `ANPHY DATA/` (e.g. `ANPHY DATA/EPCTL01/`, `ANPHY DATA/EPCTL02/`, etc., or `ANPHY DATA/raw_edf/`).

2. **Verify Spreadsheet Metadata**:
   - Ensure `extraction of sleep wake transition window.xlsx` is present in the root directory. It contains the marked seconds/epoch boundaries for onset and awakening windows per subject.

---

## 🚀 Installation & Setup

1. **Clone the Repository**:
   ```bash
   git clone <repository-url>
   cd "SLEEP boundary"
   ```

2. **Create a Virtual Environment**:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 💻 Usage

### 1. Run Pipeline Smoke Test
Verify that preprocessing and feature extraction modules work properly:
```bash
python test_smoke.py
```

### 2. Crop & Export Transition Windows (FIF format)
Crop raw sleep EEG into 10-epoch sleep-onset and awakening transition windows:
```bash
python save_cropped_fif.py
```

### 3. Run Automated Boundary Detection Benchmark
Execute change-point detection and spectral analysis across subjects:
```bash
python run_full_benchmark.py
```

### 4. Generate Final Error & Performance Report
Generate CSV reports and plot accuracy summaries:
```bash
python generate_final_report.py
```

### 5. Train & Evaluate Models
Train CNN-BiLSTM-CRF / change-point detection models using scripts in `scripts/`:
```bash
python scripts/train_model.py
python scripts/evaluate_model.py
```

---

## 📄 License & Attribution
This repository contains the software codebase for Sleep-Wake Boundary Detection. Data rights and raw EEG files remain subject to ethical and organizational compliance protocols.
