"""
Shared fixtures.

``synthetic_data_dir`` writes a small dataset in the real on-disk layout
(Data/<Condition>/<Condition>_<Axis>/M(k).csv, same header format as the
sensor export), so tests never depend on the real, git-ignored Data/.
Each class gets a distinct dominant frequency, so it is easy to classify.
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CONDITIONS = ["Ideal", "Cracking", "Offset_Pulley", "Wear"]
AXES = ["X", "Y", "Z"]
CHANNEL = {"X": 3, "Y": 2, "Z": 1}
FS = 679.0
CLASS_FREQ = {"Ideal": 25.0, "Cracking": 60.0, "Offset_Pulley": 110.0, "Wear": 170.0}


def write_sensor_csv(path: Path, signal, timestamp: datetime, channel: int = 3,
                     trailing_commas: bool = False) -> Path:
    """Write a CSV in the sensor export format used by the dataset."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pad = ",,," if trailing_commas else ""
    header = [
        f"Com, 5{pad}",
        f"Node, 264{pad}",
        f"SN, 2419-0264{pad}",
        f"Firmware, 7.29{pad}",
        f"Time, {timestamp:%m/%d/%Y %H:%M:%S}{pad}",
        f"Actual Active Channels, 4{pad}",
        pad,
        pad,
        f"Applied Filters{pad}",
        f",Channel,{channel},Units,m/s\xb2,Slope,0.128192,Offset,-259.011",
        f"Sweeps,Channel {channel}{pad}",
    ]
    rows = [f"{i},{v:.6f}" for i, v in enumerate(signal)]
    path.write_bytes(("\r\n".join(header + rows) + "\r\n").encode("latin-1"))
    return path


def synth_signal(condition: str, n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n) / FS
    f = CLASS_FREQ[condition]
    return 5.0 + 3.0 * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) + rng.normal(0, 0.5, n)


@pytest.fixture(scope="session")
def synthetic_data_dir(tmp_path_factory) -> Path:
    """4 classes x 3 axes x 8 recordings, 1500-3000 samples each, timestamps in class blocks."""
    root = tmp_path_factory.mktemp("synthetic") / "Data"
    rng = np.random.default_rng(0)
    t0 = datetime(2017, 4, 24, 1, 0, 0)
    for ci, cond in enumerate(CONDITIONS):
        for k in range(1, 9):
            for ai, ax in enumerate(AXES):
                ts = t0 + timedelta(hours=ci, minutes=3 * k + ai)
                n = int(rng.integers(1500, 3000))
                write_sensor_csv(root / cond / f"{cond}_{ax}" / f"M({k}).csv",
                                 synth_signal(cond, n, rng), ts, CHANNEL[ax])
    return root


@pytest.fixture(scope="session")
def synthetic_samples(synthetic_data_dir):
    from src.data import VibrationDataLoader

    return VibrationDataLoader(synthetic_data_dir).load_all()


@pytest.fixture(scope="session")
def synthetic_bundle(synthetic_samples):
    """A ModelBundle (RF) trained on the synthetic dataset, plus its window table."""
    from src.config import load_feature_config, load_model_config
    from src.features import FeatureExtractor, build_window_table, feature_columns
    from src.models.bundle import ModelBundle
    from src.models.estimators import build_estimator
    from src.pipeline.monitoring import DriftMonitor

    ex = FeatureExtractor.from_config(load_feature_config())
    w = build_window_table(synthetic_samples, ex)
    feats = feature_columns(w)
    X, y = w[feats].to_numpy(), w["condition"].to_numpy()
    est = build_estimator("random_forest", load_model_config()).fit(X, y)
    bundle = ModelBundle(estimator=est, model_name="rf_synthetic", extractor_config=ex.config,
                         feature_names=feats, classes=[str(c) for c in est.classes_],
                         axes=["X", "Y", "Z"], drift_monitor=DriftMonitor(X, feature_names=feats),
                         metadata={"k": 1})
    return bundle, w
