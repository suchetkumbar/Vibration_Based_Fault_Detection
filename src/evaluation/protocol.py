"""
File-grouped cross-validation protocol.

Every row (window, file or fused group) carries a ``group_id`` =
condition + file stem. Folds are built with StratifiedGroupKFold on that
id, so no recording (and no X/Y/Z sibling of it) is ever split between
train and test. Repeats re-shuffle the group-to-fold assignment.

Out-of-fold probabilities are returned so that any metric, including
file-level aggregation of window predictions, can be computed afterwards.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin, clone
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold


@dataclass
class CVResult:
    """Out-of-fold predictions for each repeat."""

    classes: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    oof_proba: List[np.ndarray] = field(default_factory=list)  # one (n, k) array per repeat
    fold_of: List[np.ndarray] = field(default_factory=list)     # fold index per row, per repeat

    def predictions(self, repeat: int) -> np.ndarray:
        return self.classes[np.argmax(self.oof_proba[repeat], axis=1)]

    def balanced_accuracy(self) -> np.ndarray:
        """Balanced accuracy per repeat (row level)."""
        return np.array([
            balanced_accuracy_score(self.y, self.predictions(r))
            for r in range(len(self.oof_proba))
        ])

    def aggregate(self, keys: Sequence, how: str = "geomean") -> "CVResult":
        """
        Combine OOF probabilities over rows that share a key (e.g. file_id
        to go from window level to file level). Rows sharing a key are
        always in the same fold because keys are nested in groups.

        Args:
            how: "geomean" (default; softmax of mean log-probability, which
                commutes with temperature scaling) or "mean".
        """
        from ..models.estimators import aggregate_proba

        keys = np.asarray(keys)
        uniq, first_idx = np.unique(keys, return_index=True)
        nested = pd.DataFrame({"k": keys, "g": self.groups}).groupby("k")["g"].nunique()
        assert (nested == 1).all(), "aggregation keys must be nested in CV groups"
        out = CVResult(classes=self.classes, y=self.y[first_idx], groups=self.groups[first_idx])
        for proba, folds in zip(self.oof_proba, self.fold_of):
            _, p = aggregate_proba(proba, keys, how=how)
            out.oof_proba.append(p)
            out.fold_of.append(folds[first_idx])
        return out


def grouped_cv(
    estimator: ClassifierMixin,
    X: np.ndarray,
    y: Sequence,
    groups: Sequence,
    n_splits: int = 5,
    n_repeats: int = 3,
    seed: int = 0,
    fit_params_fn: Optional[Callable[[np.ndarray], Dict]] = None,
) -> CVResult:
    """
    Repeated StratifiedGroupKFold producing out-of-fold probabilities.

    Args:
        estimator: Unfitted sklearn-compatible classifier (cloned per fold).
            Put any scaling / selection inside a Pipeline so it is fit on
            the training fold only.
        groups: group_id per row (condition + file stem).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    groups = np.asarray(groups)
    classes = np.unique(y)
    result = CVResult(classes=classes, y=y, groups=groups)

    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        proba = np.full((len(y), len(classes)), np.nan)
        fold_of = np.full(len(y), -1)
        for k, (tr, te) in enumerate(cv.split(X, y, groups)):
            assert not set(groups[tr]) & set(groups[te]), "group leakage"
            model = clone(estimator)
            model.fit(X[tr], y[tr], **(fit_params_fn(tr) if fit_params_fn else {}))
            p = model.predict_proba(X[te])
            # align model.classes_ (fold may miss a class) to global classes
            col = {c: i for i, c in enumerate(model.classes_)}
            for j, c in enumerate(classes):
                proba[te, j] = p[:, col[c]] if c in col else 0.0
            fold_of[te] = k
        result.oof_proba.append(proba)
        result.fold_of.append(fold_of)
    return result


def summarize(result: CVResult) -> str:
    ba = result.balanced_accuracy()
    return f"{ba.mean():.3f} +/- {ba.std():.3f}"


# ---------------------------------------------------------------------------
# Reporting: FaultDiagnosisMetrics + CalibrationAnalyzer over repeats
# ---------------------------------------------------------------------------

SCALAR_METRICS = [
    "balanced_accuracy", "accuracy", "macro_f1", "fault_detection_rate",
    "healthy_specificity", "log_loss", "brier_score", "ece", "mce",
    "mean_confidence", "overconfidence_rate",
]


@dataclass
class ProtocolReport:
    """Metrics per repeat plus a confusion matrix pooled over repeats."""

    level: str
    classes: List[str]
    n_rows: int
    n_groups: int
    per_repeat: pd.DataFrame          # one row per repeat, SCALAR_METRICS + recall_<cls>
    confusion: np.ndarray             # summed over repeats (rows = true)
    errors: pd.DataFrame              # rows misclassified by the repeat-averaged OOF probabilities

    def summary(self) -> pd.DataFrame:
        """mean / std over repeats for every metric column."""
        return self.per_repeat.agg(["mean", "std"]).T

    def headline(self) -> str:
        m = self.summary()
        return (f"{self.level}: balanced acc {m.loc['balanced_accuracy', 'mean']:.3f} "
                f"+/- {m.loc['balanced_accuracy', 'std']:.3f} (n={self.n_rows}, groups={self.n_groups})")

    def to_markdown(self) -> str:
        m = self.summary()
        lines = [
            f"### {self.level}",
            "",
            f"{self.n_rows} rows, {self.n_groups} groups, {len(self.per_repeat)} repeats.",
            "",
            "| metric | mean | std |",
            "|---|---|---|",
            *[f"| {k} | {r['mean']:.3f} | {r['std']:.3f} |" for k, r in m.iterrows()],
            "",
            "Confusion matrix, summed over repeats (rows = true, columns = predicted):",
            "",
            "| true / pred | " + " | ".join(self.classes) + " |",
            "|---|" + "---|" * len(self.classes),
            *[f"| {c} | " + " | ".join(str(int(v)) for v in row) + " |"
              for c, row in zip(self.classes, self.confusion)],
        ]
        return "\n".join(lines)


def evaluate_cv(
    result: CVResult,
    level: str,
    healthy_class: str = "Ideal",
    n_bins: int = 10,
    ids: Optional[Sequence] = None,
) -> ProtocolReport:
    """
    Score every repeat of ``result`` with FaultDiagnosisMetrics and
    CalibrationAnalyzer.

    Args:
        level: label for the report (e.g. "window->file").
        ids: optional row identifiers (e.g. file_id) for the error table;
            defaults to the group ids.
    """
    # local import keeps protocol importable without the heavier modules
    from .calibration import CalibrationAnalyzer
    from .metrics import FaultDiagnosisMetrics

    classes = [str(c) for c in result.classes]
    metrics = FaultDiagnosisMetrics(class_names=classes, healthy_class=healthy_class)
    calib = CalibrationAnalyzer(n_bins=n_bins)
    y = result.y.astype(str)

    rows = []
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for r, proba in enumerate(result.oof_proba):
        pred = result.predictions(r).astype(str)
        ev = metrics.evaluate(y, pred, proba)
        ca = calib.analyze(y, pred, proba, class_names=classes)
        cm += ev.confusion_matrix
        row = {
            "balanced_accuracy": ev.balanced_accuracy,
            "accuracy": ev.accuracy,
            "macro_f1": float(np.mean(list(ev.per_class_f1.values()))),
            "fault_detection_rate": ev.fault_detection_rate,
            "healthy_specificity": ev.healthy_specificity,
            "log_loss": ev.log_loss,
            "brier_score": ev.brier_score,
            "ece": ca.expected_calibration_error,
            "mce": ca.maximum_calibration_error,
            "mean_confidence": ca.mean_confidence,
            "overconfidence_rate": ca.overconfidence_rate,
        }
        row.update({f"recall_{c}": ev.per_class_recall[c] for c in classes})
        rows.append(row)

    mean_proba = np.mean(result.oof_proba, axis=0)
    conf = mean_proba.max(axis=1)
    ids = np.asarray(result.groups if ids is None else ids)
    table = pd.DataFrame({
        "id": ids,
        "true": y,
        "pred": np.asarray(classes)[mean_proba.argmax(axis=1)],
        "confidence": conf,
    })
    # Confident errors first: those are the ones a threshold would not catch
    errors = (table[table["true"] != table["pred"]]
              .sort_values("confidence", ascending=False).reset_index(drop=True))

    return ProtocolReport(
        level=level,
        classes=classes,
        n_rows=len(y),
        n_groups=len(np.unique(result.groups)),
        per_repeat=pd.DataFrame(rows),
        confusion=cm,
        errors=errors,
    )
