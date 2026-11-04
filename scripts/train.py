"""
Train, cross-validate and bundle fault-diagnosis models.

For each requested model:
  1. load the cached window features (scripts/build_features.py) and drop
     the frozen holdout groups (configs/holdout.yaml);
  2. score it with repeated file-grouped CV (docs/EVALUATION.md). Tuning
     and calibration run inside every outer training fold;
  3. refit on the whole development set and save a ModelBundle
     (estimator + feature config + classes + drift monitor + provenance)
     to models/artifacts/;
  4. log the run with ExperimentTracker (outputs/runs/<run_id>.json).

The holdout is never touched here; score it with scripts/evaluate.py.

Usage:
    python scripts/train.py --model random_forest
    python scripts/train.py --model all --calibrate --report docs/experiments/model_comparison.md
    python scripts/train.py --model gradient_boosting --axes X --tune
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.build_features import build  # noqa: E402
from src.config import load_model_config  # noqa: E402
from src.evaluation.holdout import load_holdout, split_dev_holdout  # noqa: E402
from src.evaluation.protocol import evaluate_cv, grouped_cv  # noqa: E402
from src.features import feature_columns  # noqa: E402
from src.models.bundle import ModelBundle, library_versions  # noqa: E402
from src.models.estimators import SUPPORTED_MODELS, build_estimator, fit_kwargs  # noqa: E402
from src.pipeline.experiment import ExperimentConfig, ExperimentTracker  # noqa: E402
from src.pipeline.monitoring import DriftMonitor  # noqa: E402

LEVELS = ("window", "window->file", "recording (axes fused)")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="random_forest",
                    help=f"Comma list of {SUPPORTED_MODELS} or 'all'")
    ap.add_argument("--axes", default="X,Y,Z", help="Axes to train on, e.g. 'X' or 'X,Y,Z' (pooled)")
    ap.add_argument("--tune", action="store_true", help="Inner grouped grid search (models.yaml search_spaces)")
    ap.add_argument("--calibrate", action="store_true", help="File-level temperature scaling (inner grouped CV)")
    ap.add_argument("--repeats", type=int, default=None, help="Outer CV repeats (default models.yaml)")
    ap.add_argument("--feature-config", default=None)
    ap.add_argument("--model-config", default=None)
    ap.add_argument("--out", default=str(ROOT / "models" / "artifacts"))
    ap.add_argument("--no-save", action="store_true", help="CV only, do not fit/save a bundle")
    ap.add_argument("--report", default=None, help="Write a markdown comparison table here")
    return ap.parse_args()


def load_dev_windows(feature_config):
    cache = build(feature_config)
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    windows = pd.read_parquet(cache / "windows.parquet")
    holdout = load_holdout()
    if not holdout:
        raise SystemExit("No configs/holdout.yaml: run scripts/make_holdout.py first")
    dev, _ = split_dev_holdout(windows, holdout)
    return cache, manifest, dev, holdout


def run_cv(est, X, y, groups, files, repeats, splits, seed):
    t0 = time.time()
    res = grouped_cv(est, X, y, groups, n_splits=splits, n_repeats=repeats, seed=seed,
                     fit_params_fn=lambda tr: fit_kwargs(est, groups[tr], files[tr]))
    reports = {
        "window": evaluate_cv(res, "window", ids=files),
        "window->file": evaluate_cv(res.aggregate(files), "window->file", ids=np.unique(files)),
        # Late fusion of predictions: all windows of all axes of one M(k)
        "recording (axes fused)": evaluate_cv(res.aggregate(groups), "recording (axes fused)",
                                              ids=np.unique(groups)),
    }
    return reports, time.time() - t0


def describe(name, args):
    tag = name + ("_tuned" if args.tune else "") + ("_cal" if args.calibrate else "")
    return tag, "".join(a.strip().upper() for a in args.axes.split(","))


def main() -> None:
    args = parse_args()
    warnings.filterwarnings("ignore")
    model_cfg = load_model_config(args.model_config)
    tcfg = model_cfg.get("training", {}) or {}
    repeats = args.repeats or tcfg.get("cv_repeats", 3)
    splits, inner, seed = tcfg.get("cv_splits", 5), tcfg.get("inner_splits", 3), tcfg.get("seed", 0)
    names = list(SUPPORTED_MODELS) if args.model == "all" else [m.strip() for m in args.model.split(",")]
    axes = [a.strip().upper() for a in args.axes.split(",")]

    cache, manifest, dev, holdout = load_dev_windows(args.feature_config)
    dev = dev[dev["axis"].isin(axes)].reset_index(drop=True)
    feats = feature_columns(dev)
    X = dev[feats].to_numpy(dtype=float)
    y = dev["condition"].to_numpy()
    groups = dev["group_id"].to_numpy()
    files = dev["file_id"].to_numpy()
    print(f"Dev set: {len(dev)} windows, {dev['file_id'].nunique()} files, {len(np.unique(groups))} groups, "
          f"axes={axes}, {len(feats)} features; holdout {len(holdout)} groups excluded. Cache {cache.name}")

    tracker = ExperimentTracker(log_dir=str(ROOT / "outputs" / "runs"))
    summary_rows = []
    for name in names:
        tag, axes_tag = describe(name, args)
        est = build_estimator(name, model_cfg, tune=args.tune, calibrate=args.calibrate,
                              inner_splits=inner, random_state=seed)
        reports, cv_secs = run_cv(est, X, y, groups, files, repeats, splits, seed)
        for lvl in LEVELS:
            print(f"  [{tag}] {reports[lvl].headline()}")
        print(f"  [{tag}] CV {cv_secs:.0f}s", flush=True)

        metrics = {}
        for lvl, rep in reports.items():
            s = rep.summary()
            for metric in ("balanced_accuracy", "macro_f1", "log_loss", "brier_score", "ece",
                           "fault_detection_rate", "healthy_specificity"):
                metrics[f"{lvl}/{metric}/mean"] = float(s.loc[metric, "mean"])
                metrics[f"{lvl}/{metric}/std"] = float(s.loc[metric, "std"])
        row = {"model": tag, "axes": axes_tag, "cv_seconds": round(cv_secs)}
        for lvl in LEVELS:
            s = reports[lvl].summary()
            row[f"{lvl} bal.acc"] = f"{s.loc['balanced_accuracy', 'mean']:.3f} +/- {s.loc['balanced_accuracy', 'std']:.3f}"
        s = reports["window->file"].summary()
        row["file log_loss"] = f"{s.loc['log_loss', 'mean']:.3f}"
        row["file ECE"] = f"{s.loc['ece', 'mean']:.3f}"

        run_cfg = ExperimentConfig(
            experiment_name="fault_diagnosis", run_name=f"{tag}_{axes_tag}",
            data_version=str(manifest["hash"]), train_files=sorted(set(files)), val_files=[],
            test_files=[], feature_config=dict(manifest["extractor"]),
            model_name=name, model_params=dict(model_cfg.get(name) or {}), random_seed=seed,
        )
        tracker.start_run(run_cfg)
        tracker.log_params({"tune": args.tune, "calibrate": args.calibrate, "axes": axes,
                            "cv_repeats": repeats, "cv_splits": splits, "aggregation": "geomean"})
        tracker.log_metrics(metrics)

        if not args.no_save:
            t0 = time.time()
            final = build_estimator(name, model_cfg, tune=args.tune, calibrate=args.calibrate,
                                    inner_splits=inner, random_state=seed)
            final.fit(X, y, **fit_kwargs(final, groups, files))
            fitted = {"fit_seconds": round(time.time() - t0, 1)}
            if hasattr(final, "temperature_"):
                fitted["temperature"] = final.temperature_
            inner_est = getattr(final, "estimator_", final)
            if hasattr(inner_est, "best_params_"):
                fitted["best_params"] = inner_est.best_params_
            bundle = ModelBundle(
                estimator=final,
                model_name=tag,
                extractor_config=dict(manifest["extractor"]),
                feature_names=feats,
                classes=[str(c) for c in final.classes_],
                axes=axes,
                aggregation="geomean",
                drift_monitor=DriftMonitor(reference_data=X, feature_names=feats),
                metadata={
                    "created": pd.Timestamp.now().isoformat(timespec="seconds"),
                    "feature_cache": str(manifest["hash"]),
                    "model_params": dict(model_cfg.get(name) or {}),
                    "fitted": fitted,
                    "tune": args.tune, "calibrate": args.calibrate,
                    "cv": {"repeats": repeats, "splits": splits, "seed": seed, "metrics": metrics},
                    "train_rows": int(len(X)), "train_files": int(len(set(files))),
                    "train_groups": sorted(set(groups)),
                    "holdout_groups": holdout,
                    "versions": library_versions(),
                },
            )
            path = bundle.save(Path(args.out) / f"{tag}_{axes_tag}_{manifest['hash']}.joblib")
            tracker.log_artifact(str(path))
            tracker.log_params({"fitted": fitted})
            row["bundle"] = path.name
            print(f"  [{tag}] saved {path} ({fitted})")
        tracker.end_run()
        summary_rows.append(row)

    table = pd.DataFrame(summary_rows)
    print("\n" + table.to_string(index=False))
    if args.report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        cols = [c for c in table.columns if c != "bundle"]
        md = [
            "# Model comparison (development CV)",
            "",
            f"_Generated by `python scripts/train.py {' '.join(sys.argv[1:])}`. Feature cache "
            f"`{manifest['hash']}`; {repeats}x repeated {splits}-fold StratifiedGroupKFold on group_id; "
            f"holdout ({len(holdout)} groups) excluded; window->file and recording levels use "
            "geometric-mean aggregation of window probabilities._",
            "",
            "| " + " | ".join(cols) + " |",
            "|" + "---|" * len(cols),
            *["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in table.iterrows()],
            "",
            "Balanced accuracy, chance = 0.25. `recording (axes fused)` pools all windows of all "
            "axes of one M(k). It is only available when every axis of a recording is supplied.",
        ]
        out.write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
