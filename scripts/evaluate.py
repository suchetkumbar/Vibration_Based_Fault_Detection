"""
Score a trained ModelBundle on the frozen holdout, end to end.

Unlike CV (cached features), this goes through the deployment path:
raw CSV -> bundle.window_features -> estimator -> geometric-mean aggregation.
That also verifies the bundle is self-contained.

Reports:
  * file level and recording level (all axes of one M(k) fused) metrics via
    FaultDiagnosisMetrics + CalibrationAnalyzer, next to the bundle's dev-CV numbers;
  * feature drift of holdout windows vs. training windows (bundle DriftMonitor);
  * robustness: white noise added to the *raw signal* at given SNRs, then
    features re-extracted (physically meaningful, unlike feature-space noise);
  * inference latency per signal.

Every run is appended to outputs/holdout_log.jsonl, so repeated looks at the
holdout are visible. The holdout is for final confirmation, not for tuning.

Usage:
    python scripts/evaluate.py --bundle models/artifacts/<name>.joblib
                               [--snr 30,20,10,5,0] [--trials 3] [--out docs/experiments]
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
from sklearn.metrics import balanced_accuracy_score  # noqa: E402

from src.data import VibrationDataLoader, load_exclusions  # noqa: E402
from src.evaluation.holdout import load_holdout  # noqa: E402
from src.evaluation.protocol import CVResult, evaluate_cv  # noqa: E402
from src.models.bundle import ModelBundle, file_sha1  # noqa: E402
from src.models.estimators import aggregate_proba  # noqa: E402

LOG_PATH = ROOT / "outputs" / "holdout_log.jsonl"


def window_proba(bundle: ModelBundle, signal: np.ndarray) -> np.ndarray:
    return bundle.estimator.predict_proba(bundle.window_features(signal))


def score_level(bundle, proba, y, groups, ids, level):
    res = CVResult(classes=np.asarray(bundle.classes), y=np.asarray(y), groups=np.asarray(groups),
                   oof_proba=[proba], fold_of=[np.zeros(len(y), dtype=int)])
    return evaluate_cv(res, level=level, ids=ids)


def predict_tables(bundle, samples, noise=None, rng=None):
    """Window probabilities per file; optionally with additive white noise at SNR ``noise`` dB."""
    rows = []
    for s in samples:
        x = s.signal.astype(float)
        if noise is not None:
            p_sig = np.var(x - x.mean())
            x = x + rng.normal(0.0, np.sqrt(p_sig / 10 ** (noise / 10)), size=x.shape)
        rows.append((s, window_proba(bundle, x)))
    return rows


def aggregate_levels(bundle, rows):
    """(file table, recording table): ids, y, groups, proba."""
    file_ids = [s.file_id for s, _ in rows]
    file_p = np.vstack([aggregate_proba(p, np.zeros(len(p)), bundle.aggregation)[1] for _, p in rows])
    file_y = [s.condition for s, _ in rows]
    file_g = [f"{s.condition}_{s.file_path.stem}" for s, _ in rows]
    allp = np.vstack([p for _, p in rows])
    keys = np.concatenate([[f"{s.condition}_{s.file_path.stem}"] * len(p) for s, p in rows])
    rec_ids, rec_p = aggregate_proba(allp, keys, bundle.aggregation)
    cond = dict(zip(file_g, file_y))
    rec_y = [cond[g] for g in rec_ids]
    return (file_ids, file_y, file_g, file_p), (list(rec_ids), rec_y, list(rec_ids), rec_p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--data", default=str(ROOT / "Data"))
    ap.add_argument("--snr", default="30,20,10,5,0")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "docs" / "experiments"))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    bundle_path = Path(args.bundle)
    bundle = ModelBundle.load(bundle_path)
    holdout = load_holdout()
    if sorted(holdout) != sorted(bundle.metadata.get("holdout_groups", [])):
        raise SystemExit("configs/holdout.yaml differs from the holdout recorded in the bundle")
    leaked = set(holdout) & set(bundle.metadata.get("train_groups", []))
    if leaked:
        raise SystemExit(f"Bundle was trained on holdout groups: {sorted(leaked)}")

    samples = [
        s for s in VibrationDataLoader(args.data, exclude_file_ids=load_exclusions()).load_all()
        if f"{s.condition}_{s.file_path.stem}" in set(holdout) and s.axis in bundle.axes
    ]
    print(f"Holdout: {len(samples)} files from {len(holdout)} groups, axes {bundle.axes}; bundle {bundle_path.name}")

    # Clean predictions + latency
    t0 = time.perf_counter()
    for s in samples:
        bundle.predict_signal(s.signal)
    latency_ms = 1000 * (time.perf_counter() - t0) / len(samples)
    rows = predict_tables(bundle, samples)
    (fi, fy, fg, fp), (ri, ry, rg, rp) = aggregate_levels(bundle, rows)
    reports = [score_level(bundle, fp, fy, fg, fi, "window->file"),
               score_level(bundle, rp, ry, rg, ri, "recording (axes fused)")]
    for r in reports:
        print(" ", r.headline())

    # Drift: holdout windows vs. training windows
    Xh = np.vstack([bundle.window_features(s.signal) for s in samples])
    drift = pd.DataFrame(bundle.drift_monitor.get_drift_summary(Xh)).T
    drift = drift.sort_values("psi", ascending=False)
    n_psi = int((drift["psi"] >= bundle.drift_monitor.psi_threshold).sum())

    # Robustness to raw-signal noise
    rng = np.random.default_rng(args.seed)
    rob = [{"snr_db": "clean", "file bal.acc": balanced_accuracy_score(fy, np.asarray(bundle.classes)[fp.argmax(1)]),
            "recording bal.acc": balanced_accuracy_score(ry, np.asarray(bundle.classes)[rp.argmax(1)]),
            "mean confidence": float(fp.max(1).mean())}]
    for snr in [float(v) for v in args.snr.split(",") if v.strip()]:
        accs, raccs, confs = [], [], []
        for _ in range(args.trials):
            (_, _, _, nfp), (_, _, _, nrp) = aggregate_levels(bundle, predict_tables(bundle, samples, snr, rng))
            accs.append(balanced_accuracy_score(fy, np.asarray(bundle.classes)[nfp.argmax(1)]))
            raccs.append(balanced_accuracy_score(ry, np.asarray(bundle.classes)[nrp.argmax(1)]))
            confs.append(float(nfp.max(1).mean()))
        rob.append({"snr_db": snr, "file bal.acc": np.mean(accs), "recording bal.acc": np.mean(raccs),
                    "mean confidence": np.mean(confs)})
    rob = pd.DataFrame(rob)

    # Holdout access log
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    prior = 0
    if LOG_PATH.exists():
        prior = sum(1 for line in LOG_PATH.read_text(encoding="utf-8").splitlines() if line.strip())
    entry = {
        "time": pd.Timestamp.now().isoformat(timespec="seconds"),
        "bundle": bundle_path.name, "sha1": file_sha1(bundle_path),
        "file_bal_acc": float(reports[0].summary().loc["balanced_accuracy", "mean"]),
        "recording_bal_acc": float(reports[1].summary().loc["balanced_accuracy", "mean"]),
    }
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

    # Report
    cv = bundle.metadata.get("cv", {}).get("metrics", {})
    metrics = ["balanced_accuracy", "macro_f1", "fault_detection_rate", "healthy_specificity",
               "log_loss", "brier_score", "ece"]
    comp = ["| metric | dev CV window->file | holdout file | dev CV recording | holdout recording |",
            "|---|---|---|---|---|"]
    for m in metrics:
        def cvs(level, m=m):
            k = f"{level}/{m}/mean"
            return f"{cv[k]:.3f} +/- {cv[f'{level}/{m}/std']:.3f}" if k in cv else "n/a"
        comp.append(f"| {m} | {cvs('window->file')} | {reports[0].summary().loc[m, 'mean']:.3f} | "
                    f"{cvs('recording (axes fused)')} | {reports[1].summary().loc[m, 'mean']:.3f} |")
    for c in bundle.classes:
        comp.append(f"| recall_{c} | | {reports[0].summary().loc[f'recall_{c}', 'mean']:.3f} | | "
                    f"{reports[1].summary().loc[f'recall_{c}', 'mean']:.3f} |")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    md = [
        f"# Holdout evaluation: `{bundle.model_name}`",
        "",
        f"_Generated by `scripts/evaluate.py --bundle {bundle_path.name}` (sha1 {entry['sha1']}) on "
        f"{entry['time']}. Holdout look #{prior + 1} in outputs/holdout_log.jsonl._",
        "",
        f"Holdout: {len(holdout)} recordings (latest 20% per class, configs/holdout.yaml), "
        f"{len(samples)} files. The model was trained on {bundle.metadata.get('train_files')} dev files. "
        "Path: raw CSV -> bundle feature extraction -> model -> geometric-mean aggregation.",
        "",
        "## Holdout vs. development CV",
        "",
        *comp,
        "",
        "Holdout numbers come from a single model on 30 files / 10 recordings: one recording moves "
        "recording-level balanced accuracy by about 0.05-0.12.",
        "",
        "Confusion matrices (rows = true, columns = predicted):",
        "",
        *[line for r in reports for line in r.to_markdown().split("\n")[-(len(bundle.classes) + 2):] + [""]],
        "## Misclassified holdout files",
        "",
        "| file_id | true | pred | confidence |",
        "|---|---|---|---|",
        *[f"| {x.id} | {x.true} | {x.pred} | {x.confidence:.2f} |" for x in reports[0].errors.itertuples()],
        "",
        "## Feature drift (holdout windows vs. training windows)",
        "",
        f"{n_psi} of {len(drift)} features have PSI >= {bundle.drift_monitor.psi_threshold}. Top 10:",
        "",
        "| feature | PSI | KS p | mean shift | std ratio |",
        "|---|---|---|---|---|",
        *[f"| {k} | {r.psi:.3f} | {r.ks_pvalue:.2g} | {r.mean_shift:.3g} | {r.std_ratio:.2f} |"
          for k, r in drift.head(10).iterrows()],
        "",
        "## Robustness: white noise added to the raw signal",
        "",
        f"Noise variance = signal variance / 10^(SNR/10); {args.trials} trials per SNR, mean shown.",
        "",
        "| SNR (dB) | file bal.acc | recording bal.acc | mean confidence |",
        "|---|---|---|---|",
        *[f"| {r['snr_db']} | {r['file bal.acc']:.3f} | {r['recording bal.acc']:.3f} | {r['mean confidence']:.3f} |"
          for _, r in rob.iterrows()],
        "",
        f"Inference latency: {latency_ms:.1f} ms per signal (feature extraction + model, single process).",
    ]
    stem = bundle_path.stem
    (out / f"holdout_{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(rob.to_string(index=False))
    print(f"Drift: {n_psi}/{len(drift)} features PSI >= {bundle.drift_monitor.psi_threshold}; "
          f"latency {latency_ms:.1f} ms/signal")
    print(f"Wrote {out / f'holdout_{stem}.md'} (holdout look #{prior + 1})")


if __name__ == "__main__":
    main()
