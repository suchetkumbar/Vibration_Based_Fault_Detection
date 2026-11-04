"""Model wrappers, sklearn adapters, calibration, bundle round trip."""

import dataclasses

import numpy as np
import pytest
from sklearn.base import clone

from src.config import load_feature_config, load_model_config
from src.evaluation import grouped_cv
from src.features import FeatureExtractor
from src.models import ModelBundle, ModelRegistry
from src.models.estimators import (
    SUPPORTED_MODELS,
    _softmax,
    aggregate_proba,
    build_estimator,
    fit_kwargs,
    fit_temperature,
)


def _toy(seed=0, n_groups=24, per_group=6):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.array(list("abcd"))[np.arange(n_groups) % 4], per_group)
    X = rng.normal(size=(len(y), 4))
    X[:, 0] += np.searchsorted(list("abcd"), y) * 3.0
    return X, y, np.repeat(np.arange(n_groups), per_group)


@pytest.mark.parametrize("name", SUPPORTED_MODELS)
def test_registry_wrappers_fit_predict_save_load(name, tmp_path):
    X, y, _ = _toy()
    m = ModelRegistry.create(name, random_state=0)
    m.fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (len(y), 4) and np.allclose(p.sum(1), 1)
    assert set(m.predict(X)) <= set("abcd")
    m.save(tmp_path / "m.joblib")
    m2 = type(m).load(tmp_path / "m.joblib")
    np.testing.assert_allclose(m2.predict_proba(X), p)


def test_gradient_boosting_fallback_is_balanced():
    m = ModelRegistry.create("gradient_boosting")
    if not m._use_xgboost:
        m.fit(*_toy()[:2])
        assert type(m._model).__name__ == "HistGradientBoostingClassifier"
        assert m._model.class_weight == "balanced"


@pytest.mark.parametrize("tune,calibrate", [(False, False), (True, False), (False, True), (True, True)])
def test_build_estimator_clone_and_grouped_cv(tune, calibrate):
    cfg = load_model_config()
    est = build_estimator("logistic_regression", cfg, tune=tune, calibrate=calibrate)
    clone(est)
    X, y, groups = _toy()
    res = grouped_cv(est, X, y, groups, n_splits=4, n_repeats=1,
                     fit_params_fn=lambda tr: fit_kwargs(est, groups[tr], groups[tr]))
    assert res.balanced_accuracy()[0] > 0.6


def test_unsupported_model_rejected():
    with pytest.raises(ValueError):
        build_estimator("hmm", load_model_config())


def test_geomean_commutes_with_temperature():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(4), size=30)
    keys = np.repeat(np.arange(6), 5)
    T = 1.7
    lhs = aggregate_proba(_softmax(np.log(p) / T), keys)[1]
    rhs = _softmax(np.log(aggregate_proba(p, keys)[1]) / T)
    np.testing.assert_allclose(lhs, rhs, atol=1e-9)


def test_fit_temperature_recovers_overconfidence():
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(4000, 4)) * 2
    y = np.array([rng.choice(4, p=q) for q in _softmax(logits)])  # labels drawn from calibrated probs
    overconfident = _softmax(logits * 3)                             # temperature 1/3 applied
    assert fit_temperature(overconfident, y) == pytest.approx(3.0, rel=0.15)


def test_calibrated_estimator_preserves_argmax():
    X, y, groups = _toy()
    cfg = load_model_config()
    raw = build_estimator("random_forest", cfg).fit(X, y)
    cal = build_estimator("random_forest", cfg, calibrate=True).fit(X, y, groups=groups)
    np.testing.assert_array_equal(raw.predict(X), cal.predict(X))
    assert cal.temperature_ > 0


def test_bundle_roundtrip_and_predict(tmp_path, synthetic_samples, synthetic_bundle):
    bundle, w = synthetic_bundle
    ex = FeatureExtractor.from_config(load_feature_config())
    feats = bundle.feature_names
    path = bundle.save(tmp_path / "b.joblib")
    b2 = ModelBundle.load(path)

    s = synthetic_samples[0]
    out = b2.predict_signal(s.signal, axis=s.axis.lower())
    assert out["predicted_class"] == s.condition
    assert sum(out["probabilities"].values()) == pytest.approx(1.0)
    assert 0.0 <= out["uncertainty"] <= 1.0
    assert out["n_windows"] == len(ex.extract_from_signal(s.signal).features)
    # bundle feature path == training feature path
    np.testing.assert_allclose(b2.window_features(s.signal), w[w["file_id"] == s.file_id][feats].to_numpy())

    with pytest.raises(ValueError, match="axes"):
        dataclasses.replace(b2, axes=["Z"]).predict_signal(s.signal, axis="X")
    with pytest.raises(ValueError):
        b2.predict_signal(np.ones(50))
    with pytest.raises(TypeError):
        import joblib
        joblib.dump({"not": "a bundle"}, tmp_path / "x.joblib")
        ModelBundle.load(tmp_path / "x.joblib")


def test_bundle_predict_recording_pools_windows(synthetic_samples, synthetic_bundle):
    bundle, _ = synthetic_bundle
    s0 = synthetic_samples[0]
    rec = [s for s in synthetic_samples if s.condition == s0.condition and s.file_path.stem == s0.file_path.stem]
    assert len(rec) == 3
    out = bundle.predict_recording([s.signal for s in rec], [s.axis for s in rec])
    pw = np.vstack([bundle.window_proba(s.signal)[1] for s in rec])
    _, expected = aggregate_proba(pw, np.zeros(len(pw)))
    np.testing.assert_allclose(list(out["probabilities"].values()), expected[0])
    assert out["n_windows"] == len(pw)
    assert out["predicted_class"] == s0.condition
    with pytest.raises(ValueError, match="Duplicate"):
        bundle.predict_recording([s0.signal, s0.signal], ["X", "x"])
    with pytest.raises(ValueError, match="same length"):
        bundle.predict_recording([s0.signal], ["X", "Y"])
