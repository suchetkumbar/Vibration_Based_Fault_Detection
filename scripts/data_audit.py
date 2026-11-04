"""
Phase 1 data audit: answers the structural questions about the dataset
before any modelling, and writes figures + tables + a markdown report.

Usage:
    python scripts/data_audit.py [--data Data] [--out docs/eda] [--fs 679]

Outputs (in --out):
    catalog.csv, mat_fs.csv, axis_synchrony.csv, sessions.csv,
    class_overlap.csv, drift.csv, separability.csv, stationarity.csv,
    psd_peaks.csv, fig_*.png, REPORT.md
"""

import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data import audit  # noqa: E402


def _md(df: pd.DataFrame, floatfmt: str = ".3g") -> str:
    """Minimal markdown table (avoids the optional `tabulate` dependency)."""
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else format(v, floatfmt)
        if isinstance(v, pd.Timestamp):
            return v.strftime("%H:%M:%S")
        return str(v)

    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "Data"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "eda"))
    ap.add_argument("--fs", type=float, default=None,
                    help="Sampling frequency override (Hz). Default: value found in .mat files.")
    args = ap.parse_args()

    warnings.filterwarnings("ignore")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # --- Sampling frequency -------------------------------------------------
    mat_fs = audit.find_mat_sampling_frequencies(args.data)
    mat_fs.to_csv(out / "mat_fs.csv", index=False)
    fs_values = sorted(set(mat_fs["fs"].dropna()))
    if args.fs is not None:
        fs, fs_source = args.fs, "command-line override"
    elif len(fs_values) == 1:
        fs, fs_source = fs_values[0], f"`fs` variable in {mat_fs['fs'].notna().sum()}/{len(mat_fs)} .mat workspaces"
    else:
        fs, fs_source = 1.0, f"unresolved (found {fs_values}); using normalized frequency"
    print(f"fs = {fs:g} Hz ({fs_source})")

    # --- Data quality (on ALL files, before exclusions) ---------------------
    from src.data import load_exclusions

    raw_samples = audit.load_samples(args.data, apply_exclusions=False)
    raw_catalog = audit.build_catalog(raw_samples)
    raw_catalog.to_csv(out / "catalog_raw.csv", index=False)
    dups = audit.find_duplicate_signals(raw_samples)
    dups.to_csv(out / "duplicates.csv", index=False)
    anomalies = audit.header_anomalies(raw_catalog)
    anomalies.to_csv(out / "header_anomalies.csv", index=False)
    excluded = load_exclusions()
    unresolved = sorted(set(dups["file_id"]) - set(excluded)) if len(dups) else []
    # each duplicate group needs all-but-one member excluded
    unresolved_groups = [
        gid for gid, g in dups.groupby("duplicate_group")
        if (~g["file_id"].isin(excluded)).sum() > 1
    ]

    # --- Load + catalog (clean) ---------------------------------------------
    samples = audit.load_samples(args.data)
    catalog = audit.build_catalog(samples)
    catalog.to_csv(out / "catalog.csv", index=False)
    print(f"Loaded {len(raw_samples)} files; {len(samples)} after exclusions {excluded}")
    if unresolved_groups:
        print(f"WARNING: unresolved duplicate groups {unresolved_groups}: {unresolved}")

    counts = catalog.pivot_table(index="condition", columns="axis", values="file_id",
                                 aggfunc="count", observed=True)
    lengths = catalog.groupby("condition", observed=True)["n_samples"].agg(["min", "median", "max"]).astype(int)
    lengths["median_s"] = lengths["median"] / fs if fs > 1 else np.nan

    # --- Structural checks --------------------------------------------------
    sync = audit.axis_synchrony(catalog)
    sync.to_csv(out / "axis_synchrony.csv", index=False)
    sessions = audit.recording_sessions(catalog)
    sessions.to_csv(out / "sessions.csv", index=False)
    overlap = audit.class_time_overlap(catalog)
    overlap.to_csv(out / "class_overlap.csv")
    drift = audit.drift_within_class(catalog)
    drift.to_csv(out / "drift.csv", index=False)

    header_cols = ["axis", "channel", "slope", "offset", "serial_number"]
    header = (raw_catalog.groupby(header_cols, dropna=False).size()
              .rename("n_files").reset_index().sort_values(header_cols[:2]))
    n_serials = raw_catalog["serial_number"].nunique()

    # --- Separability, stationarity, spectra --------------------------------
    sep = audit.univariate_separability(catalog)
    sep.to_csv(out / "separability.csv", index=False)
    stat = audit.stationarity_table(samples)
    stat.to_csv(out / "stationarity.csv", index=False)
    stat_summary = (stat.groupby(["condition", "axis"])["likely_stationary"].mean()
                    .unstack().reindex(audit.CLASS_ORDER))
    psd = audit.mean_psd(samples, fs=fs)
    peaks = audit.dominant_peaks(psd)
    peaks.to_csv(out / "psd_peaks.csv", index=False)

    # --- Figures ------------------------------------------------------------
    figs = {
        "fig_timeline.png": audit.plot_timeline(catalog),
        "fig_waveforms.png": audit.plot_waveforms(samples, fs=fs),
        "fig_psd.png": audit.plot_psd(psd),
        "fig_stats.png": audit.plot_stat_distributions(catalog),
    }
    for name, fig in figs.items():
        fig.savefig(out / name, dpi=110)

    # --- Report -------------------------------------------------------------
    off_diag = overlap.values[~np.eye(len(overlap), dtype=bool)]
    session_span = (catalog.groupby("condition", observed=True)["timestamp"]
                    .agg(["min", "max"]).reset_index())
    strong_drift = drift[(drift[["p_rms", "p_mean", "p_kurtosis"]] < 0.05).any(axis=1)]

    report = f"""# Data Audit Report

_Generated by `scripts/data_audit.py`. Re-run to refresh; do not hand-edit numbers._

## 1. Inventory
- Files on disk: **{len(raw_catalog)}**, all parsed. After the exclusions in
  `configs/data_quality.yaml` ({', '.join(excluded) or 'none'}): **{len(catalog)}**.
- Files per class/axis (after exclusions):

{_md(counts.reset_index())}

- Signal length (samples) per class:

{_md(lengths.reset_index())}

## 2. Sampling frequency
- **fs = {fs:g} Hz**, source: {fs_source}.
- The CSV headers carry no sampling rate. The value comes from the dataset author's saved MATLAB
  workspaces, so it is **unverified** against the hardware.
  At this fs a median file is about {lengths['median'].median() / fs:.1f} s long, and the Nyquist frequency is {fs / 2:g} Hz.
- Impact: tree models are unaffected (frequency features are just rescaled). Physical claims in Hz
  (for example 1X/2X shaft harmonics) depend on this value being correct.

## 3. Header metadata and data quality
Header combinations (all files on disk):

{_md(header)}

- Serial numbers seen: {n_serials}. Expected channel per axis: X=3, Y=2, Z=1.
- Files whose header disagrees with their folder or with the majority:

{_md(anomalies) if len(anomalies) else '_None._'}

- Exact duplicate signals:

{_md(dups) if len(dups) else '_None._'}

- Duplicate groups not resolved by `configs/data_quality.yaml`: **{len(unresolved_groups)}**.

## 4. Axis synchrony
- For the same file stem `M(k)`, the X/Y/Z header timestamps differ by a median of
  **{sync['spread_s'].median():.0f} s** (max {sync['spread_s'].max():.0f} s), and the signal lengths differ too.
- **Conclusion:** the axes are separate recordings, not one triaxial capture. Per-window cross-axis
  features such as `vm_rms` in `FeatureExtractor.extract_triaxial` are not physically meaningful.
  Fuse axes only at the file-aggregate level, or model each axis separately.

## 5. Session confound
{_md(session_span)}

- Off-diagonal overlap between class recording windows: **{off_diag.max():.1f} min** (max).
- **Conclusion:** each class was recorded in its own contiguous session. Any slow drift (temperature,
  mounting, warm-up) is perfectly confounded with the label. Cross-validation by file cannot remove
  this, so reported accuracy is an upper bound on the accuracy on a new session.
- Within-class drift (Spearman of recording time vs. statistic, p<0.05 in {len(strong_drift)} of {len(drift)} class/axis cells):

{_md(drift.round(3))}

## 6. Univariate separability (file-level Kruskal–Wallis)
Effect size ε² is about 0 when there is no class effect and 1 for perfect ranking separation.

{_md(sep.groupby('axis').head(6).round(4))}

![stats](fig_stats.png)

## 7. Spectra
Dominant peaks in the mean Welch PSD:

{_md(peaks)}

![psd](fig_psd.png)

## 8. Stationarity
Fraction of files judged "likely stationary" by the `StationarityAnalyzer` vote
(note: statsmodels is not installed, so ADF/KPSS use the simplified fallbacks):

{_md(stat_summary.reset_index().round(2))}

## 9. Waveforms and timeline
![waveforms](fig_waveforms.png)

![timeline](fig_timeline.png)

## 10. Decisions carried into Phase 2
1. Use fs = {fs:g} Hz in `configs/features.yaml`, flagged as unverified.
2. Window 1024 / step 512 (about {int(np.floor((lengths['median'].median() - 1024) / 512) + 1)} windows for a median file). Short files fall back to one window.
3. Do not align axes per window. Build per-axis features, then fuse at file level.
4. Evaluate with file-grouped CV, and state the session confound in every results table.
5. The DC level (`mean`) varies by class (for example Y-axis Cracking vs. the rest in the figure above). A
   static accelerometer offset like this is most plausibly a session/mounting artifact, not fault physics.
   Remove the DC per window before feature extraction, and run an ablation with and without the
   `mean` feature to measure how much accuracy depends on it.
6. Within-class sub-sessions (for example the bimodal Ideal-Z RMS, recorded around 01:05 and around 01:55) show that
   session-to-session variation is as large as class-to-class variation. Treat amplitude-only features
   with caution.
7. The stationarity votes are uninformative: every file passes, but the fallback tests are weak without
   statsmodels. Windows of about 1.5 s are short enough that quasi-stationarity is a reasonable assumption.
"""
    (out / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"Wrote report and {len(figs)} figures to {out}")


if __name__ == "__main__":
    main()
