"""Feature extraction: known values, windowing, config, aggregation."""

import numpy as np
import pandas as pd
import pytest

from src.config import load_feature_config
from src.features import FeatureExtractor, aggregate_windows, build_window_table, feature_columns, fuse_axes

FS = 679.0


@pytest.fixture(scope="module")
def ex():
    return FeatureExtractor.from_config(load_feature_config())


def test_sine_rms_and_peak(ex):
    t = np.arange(4096) / FS
    x = np.sin(2 * np.pi * 50 * t)
    f = ex.extract_from_signal(x).features
    assert np.allclose(f["rms"], 1 / np.sqrt(2), atol=1e-2)
    assert np.allclose(f["crest_factor"], np.sqrt(2), atol=2e-2)
    assert np.allclose(f["dominant_frequency"], 50, atol=FS / 1024)


def test_gaussian_kurtosis_near_zero(ex):
    x = np.random.default_rng(0).normal(size=20000)
    k = ex.extract_from_signal(x).features["kurtosis"].mean()
    # Excess kurtosis of Gaussian noise is ~0 (allow either convention's tolerance)
    assert abs(k) < 0.3 or abs(k - 3) < 0.3


def test_dc_removed_by_default(ex):
    t = np.arange(2048) / FS
    a = ex.extract_from_signal(np.sin(2 * np.pi * 40 * t)).features
    b = ex.extract_from_signal(np.sin(2 * np.pi * 40 * t) + 100.0).features
    pd.testing.assert_frame_equal(a, b, atol=1e-6)
    assert "mean" not in a.columns  # raw DC is excluded by config


def test_windowing(ex):
    assert ex.window_size == 1024 and ex.step_size == 512
    n = lambda length: len(ex.extract_from_signal(np.random.default_rng(1).normal(size=length)).features)
    assert n(1024) == 1
    assert n(3000) == 1 + (3000 - 1024) // 512
    assert n(600) == 1  # shorter than a window but >= min_length: one whole-signal window


@pytest.mark.parametrize("bad", [np.ones(100), np.array([1.0, np.nan] * 400), np.ones((2, 600))])
def test_invalid_signals_raise(ex, bad):
    with pytest.raises(ValueError):
        ex.extract_from_signal(bad)


def test_constant_signal_rejected(ex):
    with pytest.raises(ValueError, match="constant"):
        ex.extract_from_signal(np.full(2048, 3.0))


def test_locally_flat_window_is_finite(ex):
    x = np.random.default_rng(3).normal(size=3072)
    x[:1100] = 2.0  # first window entirely flat
    f = ex.extract_from_signal(x).features
    assert np.isfinite(f.to_numpy()).all()


def test_deterministic(ex):
    x = np.random.default_rng(2).normal(size=3000)
    pd.testing.assert_frame_equal(ex.extract_from_signal(x).features, ex.extract_from_signal(x).features)


def test_config_roundtrip(ex):
    again = FeatureExtractor(**ex.config)
    assert again.config == ex.config


def test_unknown_feature_name_raises():
    cfg = load_feature_config()
    cfg["time_domain"]["features"] = ["rms", "not_a_feature"]
    with pytest.raises(KeyError):
        FeatureExtractor.from_config(cfg).extract_from_signal(np.random.default_rng(0).normal(size=2048))


def test_aggregation_and_fusion(synthetic_samples, ex):
    w = build_window_table(synthetic_samples, ex)
    f = aggregate_windows(w)
    fu = fuse_axes(f)
    assert len(f) == len(synthetic_samples)
    assert (f["n_windows"] == w.groupby("file_id").size().reindex(f["file_id"]).to_numpy()).all()
    assert {"rms__mean", "rms__std"} <= set(f.columns)
    assert len(fu) == len(synthetic_samples) // 3
    assert {"x_rms__mean", "y_rms__mean", "z_rms__mean"} <= set(fu.columns)
    assert np.isfinite(fu[feature_columns(fu)].to_numpy()).all()
    # group_id ties all axes of one recording together
    assert (w.groupby("group_id")["axis"].nunique() == 3).all()
