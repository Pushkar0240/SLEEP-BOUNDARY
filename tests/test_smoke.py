import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from configs.config import ProjectConfig, PathConfig
from src.data_loader import load_boundary_data
from src.features import compute_psd, compute_band_powers
import numpy as np

def test_config_paths():
    cfg = PathConfig()
    assert os.path.exists(cfg.data_dir) or os.path.exists(os.path.join(cfg.project_root, "ANPHY DATA"))
    print("[PASS] test_config_paths passed")

def test_load_boundary_excel():
    cfg = PathConfig()
    data = load_boundary_data(cfg.boundary_info_path)
    assert len(data) > 0
    assert 'subject_id' in data[0]
    print(f"[PASS] test_load_boundary_excel passed ({len(data)} records)")

def test_feature_extraction():
    sig = np.random.randn(5000)
    freqs, psd = compute_psd(sig, fs=1000.0)
    bands = {'delta': (0.5, 4.0), 'gamma': (30.0, 45.0)}
    bp = compute_band_powers(psd, freqs, bands)
    assert 'delta' in bp
    assert 'gamma' in bp
    print("[PASS] test_feature_extraction passed")

if __name__ == '__main__':
    test_config_paths()
    test_load_boundary_excel()
    test_feature_extraction()
    print("\nALL SMOKE TESTS PASSED SUCCESSFULLY!")
