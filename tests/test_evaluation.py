"""Splitting, holdout, CV protocol and metrics."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from src.data import TemporalSplitter
from src.evaluation import FaultDiagnosisMetrics, evaluate_cv, grouped_cv
from src.evaluation.holdout import (
    load_holdout,
    missing_holdout_ids,
    save_holdout,
    select_holdout,
    split_dev_holdout,
)


def gid(s):
    return f"{s.condition}_{s.file_path.stem}"


# --- TemporalSplitter ------------------------------------------------------

@pytest.mark.parametrize("temporal", [True, False])
def test_splitter_keeps_recordings_together(synthetic_samples, temporal):
    sp = TemporalSplitter(0.6, 0.2, 0.2).split(synthetic_samples, seed=0, respect_timestamp=temporal)
    sets = [set(sp.train_file_ids), set(sp.val_file_ids), set(sp.test_file_ids)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    for part in (sp.train, sp.val, sp.test):
        ids = pd.Series([gid(s) for s in part])
        assert (ids.value_counts() == 3).all()  # all three axes of each recording
    assert len(sp.train) + len(sp.val) + len(sp.test) == len(synthetic_samples)
    assert sp.split_method == ("temporal_within_class" if temporal else "stratified_random_file_level")


def test_splitter_temporal_order(synthetic_samples):
    sp = TemporalSplitter(0.6, 0.2, 0.2).split(synthetic_samples, respect_timestamp=True)
    t = lambda part: pd.DataFrame({"c": [s.condition for s in part],
                                   "t": [s.metadata.timestamp for s in part]}).groupby("c")["t"]
    assert (t(sp.train).max() < t(sp.test).min()).all()


def test_cv_splits_group_integrity(synthetic_samples):
    for tr, va in TemporalSplitter().cross_validation_splits(synthetic_samples, n_folds=4):
        assert not {gid(s) for s in tr} & {gid(s) for s in va}


# --- Holdout ---------------------------------------------------------------

def _groups_df(samples):
    return pd.DataFrame({"group_id": [gid(s) for s in samples], "condition": [s.condition for s in samples],
                         "timestamp": [s.metadata.timestamp for s in samples]})


def test_select_holdout_latest(synthetic_samples):
    df = _groups_df(synthetic_samples)
    ids = select_holdout(df, frac=0.2, min_per_class=2, method="latest")
    assert len(ids) == 8  # 2 of 8 per class (never leaves fewer than 5 for CV)
    # latest = highest M(k) in the synthetic timestamps
    assert all(i.endswith(("M(7)", "M(8)")) for i in ids)
    assert select_holdout(df, method="random", seed=1) == select_holdout(df, method="random", seed=1)


def test_holdout_roundtrip_and_split(tmp_path, synthetic_samples):
    df = _groups_df(synthetic_samples)
    ids = select_holdout(df)
    path = save_holdout(ids, {"frac": 0.2}, tmp_path / "holdout.yaml")
    with pytest.raises(FileExistsError):
        save_holdout(ids, {}, path)
    assert load_holdout(path) == sorted(ids)
    dev, hold = split_dev_holdout(df, ids)
    assert set(hold["group_id"]) == set(ids) and not set(dev["group_id"]) & set(ids)
    assert missing_holdout_ids(df, ids + ["Ghost_M(99)"]) == ["Ghost_M(99)"]


def test_repo_holdout_is_frozen():
    ids = load_holdout()
    assert len(ids) == 10 and "Wear_M(1)" in ids


# --- Protocol --------------------------------------------------------------

def _toy(n_groups=20, per_group=5, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.array(list("abcd"))[np.arange(n_groups) % 4], per_group)
    X = rng.normal(size=(len(y), 3)) + (np.searchsorted(list("abcd"), y) * 1.5)[:, None]
    groups = np.repeat(np.arange(n_groups), per_group)
    return X, y, groups


def test_grouped_cv_no_leakage_and_oof():
    X, y, groups = _toy()
    res = grouped_cv(LogisticRegression(max_iter=500), X, y, groups, n_splits=4, n_repeats=2)
    assert len(res.oof_proba) == 2
    for proba, folds in zip(res.oof_proba, res.fold_of):
        assert np.isfinite(proba).all() and (folds >= 0).all()
        np.testing.assert_allclose(proba.sum(1), 1)
        assert (pd.Series(folds).groupby(groups).nunique() == 1).all()
    assert res.balanced_accuracy().mean() > 0.8


def test_aggregate_requires_nested_keys():
    X, y, groups = _toy()
    res = grouped_cv(DummyClassifier(), X, y, groups, n_splits=4, n_repeats=1)
    assert len(res.aggregate(groups).y) == 20
    with pytest.raises(AssertionError):
        res.aggregate(y)  # class label spans many groups


def test_evaluate_cv_report():
    X, y, groups = _toy()
    res = grouped_cv(DummyClassifier(strategy="constant", constant="a"), X, y, groups, n_splits=4, n_repeats=2)
    rep = evaluate_cv(res, "toy")
    assert rep.summary().loc["balanced_accuracy", "mean"] == pytest.approx(0.25)
    assert rep.summary().loc["recall_a", "mean"] == 1.0
    assert len(rep.errors) == 75  # every non-"a" row (100 rows, 4 balanced classes)
    assert rep.confusion.sum() == 2 * len(y)
    assert "| true / pred |" in rep.to_markdown()


# --- Metrics ---------------------------------------------------------------

def test_brier_and_fault_metrics():
    m = FaultDiagnosisMetrics(["Cracking", "Ideal", "Wear"], healthy_class="Ideal")
    y = np.array(["Cracking", "Ideal", "Wear", "Wear"])
    pred = np.array(["Wear", "Ideal", "Wear", "Ideal"])
    assert m._compute_brier_score(y, np.full((4, 3), 1 / 3)) == pytest.approx(2 / 3)
    onehot = (y[:, None] == np.array(m.class_names)).astype(float)
    assert m._compute_brier_score(y, onehot) == 0
    r = m.evaluate(y, pred)
    assert r.fault_detection_rate == pytest.approx(2 / 3)  # Cracking->Wear still counts as detected
    assert r.healthy_specificity == 1.0
    assert r.false_negative_rate["Wear"] == pytest.approx(0.5)
