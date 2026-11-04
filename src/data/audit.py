"""
Data audit and exploratory analysis utilities.

Reusable functions behind ``scripts/data_audit.py`` and
``notebooks/01_eda.ipynb``. Each function returns plain data
(DataFrames / dicts) or a matplotlib Figure so results can be inspected
interactively or written to disk by the script.

Key questions this module answers:
- Is the sampling frequency recoverable? (MATLAB workspaces in ``Data/``)
- Are X/Y/Z recordings synchronous? (header timestamps per file stem)
- Is fault class confounded with recording session? (timeline per class)
- How do amplitude / impulsiveness / spectra differ between classes?
- Are individual recordings stationary?
"""

from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
from scipy import signal as sp_signal
from scipy import stats

from .loader import VibrationDataLoader, VibrationSample

CLASS_ORDER = ["Ideal", "Cracking", "Offset_Pulley", "Wear"]
AXIS_ORDER = ["X", "Y", "Z"]


# ---------------------------------------------------------------------------
# Sampling frequency
# ---------------------------------------------------------------------------

def find_mat_sampling_frequencies(data_dir: Union[str, Path]) -> pd.DataFrame:
    """
    Scan MATLAB workspace files under ``data_dir`` for an ``fs`` variable.

    The dataset ships one ``.mat`` per class/axis folder. Some contain the
    original author's MATLAB workspace (including ``fs``); others contain
    only a processed array ``y``.

    Returns:
        DataFrame with columns: mat_file, condition, axis_dir, fs, variables
    """
    from scipy.io import loadmat

    records = []
    for mat_path in sorted(Path(data_dir).glob("*/*/*.mat")):
        try:
            contents = loadmat(str(mat_path))
        except Exception as e:  # pragma: no cover - corrupt file
            records.append({"mat_file": mat_path.name, "error": str(e)})
            continue
        variables = sorted(k for k in contents if not k.startswith("__"))
        fs = contents.get("fs")
        records.append({
            "mat_file": mat_path.name,
            "condition": mat_path.parent.parent.name,
            "axis_dir": mat_path.parent.name,
            "fs": float(np.squeeze(fs)) if fs is not None else np.nan,
            "variables": ",".join(variables),
        })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------

def build_catalog(samples: List[VibrationSample]) -> pd.DataFrame:
    """
    Per-file summary table: identity, header metadata and basic statistics.
    """
    rows = []
    for s in samples:
        x = s.signal
        rows.append({
            "file_id": s.file_id,
            "condition": s.condition,
            "axis": s.axis,
            "stem": s.file_path.stem,
            "group_id": f"{s.condition}_{s.file_path.stem}",
            "n_samples": s.n_samples,
            "timestamp": s.metadata.timestamp,
            "channel": s.metadata.channel,
            "serial_number": s.metadata.serial_number,
            "slope": s.metadata.slope,
            "offset": s.metadata.offset,
            "mean": float(np.mean(x)),
            "std": float(np.std(x)),
            "rms": float(np.sqrt(np.mean(x ** 2))),
            "peak": float(np.max(np.abs(x))),
            "crest_factor": float(np.max(np.abs(x)) / (np.sqrt(np.mean(x ** 2)) + 1e-12)),
            "kurtosis": float(stats.kurtosis(x, fisher=True)),
            "skewness": float(stats.skew(x)),
        })
    df = pd.DataFrame(rows)
    df["condition"] = pd.Categorical(df["condition"], CLASS_ORDER, ordered=True)
    return df.sort_values(["condition", "axis", "timestamp"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Structural checks
# ---------------------------------------------------------------------------

def axis_synchrony(catalog: pd.DataFrame) -> pd.DataFrame:
    """
    For each (condition, stem) group, compare X/Y/Z header timestamps.

    If axes were recorded simultaneously the spread would be ~0 s. A large
    spread means the "same" file number on different axes is a different
    recording session, so per-window cross-axis features are invalid.
    """
    rows = []
    for (cond, stem), g in catalog.groupby(["condition", "stem"], observed=True):
        ts = g.set_index("axis")["timestamp"]
        if ts.isna().any() or len(ts) < 2:
            continue
        spread = (ts.max() - ts.min()).total_seconds()
        rows.append({
            "condition": cond,
            "stem": stem,
            "n_axes": len(ts),
            **{f"t_{ax}": ts.get(ax) for ax in AXIS_ORDER},
            "spread_s": spread,
            "len_" + "_".join(AXIS_ORDER): "/".join(
                str(int(n)) for n in g.set_index("axis").reindex(AXIS_ORDER)["n_samples"].fillna(0)
            ),
        })
    return pd.DataFrame(rows)


EXPECTED_CHANNEL = {"X": 3, "Y": 2, "Z": 1}  # majority mapping observed in headers


def find_duplicate_signals(samples: List[VibrationSample], decimals: int = 6) -> pd.DataFrame:
    """
    Detect files whose signals are identical (after rounding).

    Duplicates in different file groups leak across CV folds, so every hit
    must be resolved in configs/data_quality.yaml.
    """
    import hashlib

    buckets: Dict[str, List[VibrationSample]] = {}
    for s in samples:
        key = hashlib.md5(np.round(s.signal, decimals).tobytes()).hexdigest()
        buckets.setdefault(key, []).append(s)
    rows = []
    for dup_id, group in enumerate(g for g in buckets.values() if len(g) > 1):
        for s in group:
            rows.append({
                "duplicate_group": dup_id,
                "file_id": s.file_id,
                "timestamp": s.metadata.timestamp,
                "channel": s.metadata.channel,
                "n_samples": s.n_samples,
            })
    return pd.DataFrame(rows, columns=["duplicate_group", "file_id", "timestamp", "channel", "n_samples"])


def header_anomalies(catalog: pd.DataFrame) -> pd.DataFrame:
    """
    Files whose header disagrees with the folder they live in or with the
    majority: wrong channel for the axis, unusual serial number, or a
    missing timestamp.
    """
    majority_sn = catalog["serial_number"].mode().iloc[0]
    issues = []
    for _, r in catalog.iterrows():
        problems = []
        exp = EXPECTED_CHANNEL.get(r["axis"])
        if pd.notna(r["channel"]) and int(r["channel"]) != exp:
            problems.append(f"channel {int(r['channel'])} but axis {r['axis']} expects {exp}")
        if r["serial_number"] != majority_sn:
            problems.append(f"serial {r['serial_number']} (majority {majority_sn})")
        if pd.isna(r["timestamp"]):
            problems.append("missing timestamp")
        if problems:
            issues.append({"file_id": r["file_id"], "issues": "; ".join(problems)})
    return pd.DataFrame(issues, columns=["file_id", "issues"])


def recording_sessions(catalog: pd.DataFrame) -> pd.DataFrame:
    """
    Recording time window per class (and per class/axis).

    Non-overlapping class windows indicate that class label is confounded
    with recording session (time-of-day, temperature, sensor mounting...).
    """
    agg = (
        catalog.groupby(["condition", "axis"], observed=True)["timestamp"]
        .agg(["min", "max", "count"])
        .reset_index()
    )
    agg["duration_min"] = (agg["max"] - agg["min"]).dt.total_seconds() / 60
    return agg


def class_time_overlap(catalog: pd.DataFrame) -> pd.DataFrame:
    """
    Pairwise overlap (minutes) of class recording windows.
    Zero everywhere off the diagonal => fully session-confounded.
    """
    spans = catalog.groupby("condition", observed=True)["timestamp"].agg(["min", "max"])
    classes = list(spans.index)
    out = pd.DataFrame(0.0, index=classes, columns=classes)
    for a in classes:
        for b in classes:
            lo = max(spans.loc[a, "min"], spans.loc[b, "min"])
            hi = min(spans.loc[a, "max"], spans.loc[b, "max"])
            out.loc[a, b] = max(0.0, (hi - lo).total_seconds() / 60)
    return out


def drift_within_class(catalog: pd.DataFrame, cols=("rms", "mean", "kurtosis")) -> pd.DataFrame:
    """
    Spearman correlation between recording time and per-file statistics
    within each class/axis. Strong correlations suggest slow drift
    (warm-up, loosening) that a model could exploit instead of fault physics.
    """
    rows = []
    for (cond, axis), g in catalog.groupby(["condition", "axis"], observed=True):
        t = g["timestamp"].astype("int64")
        row = {"condition": cond, "axis": axis, "n": len(g)}
        for c in cols:
            rho, p = stats.spearmanr(t, g[c])
            row[f"rho_{c}"] = rho
            row[f"p_{c}"] = p
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Separability & stationarity
# ---------------------------------------------------------------------------

def univariate_separability(catalog: pd.DataFrame, cols=("rms", "std", "mean", "crest_factor", "kurtosis", "skewness")) -> pd.DataFrame:
    """
    Kruskal-Wallis H test per statistic and axis (file-level).

    A small p-value says the class distributions differ; it does NOT say
    the classes are separable file-by-file. Effect size is reported as
    epsilon-squared = (H - k + 1) / (n - k).
    """
    rows = []
    for axis, g in catalog.groupby("axis"):
        for c in cols:
            groups = [v[c].values for _, v in g.groupby("condition", observed=True)]
            h, p = stats.kruskal(*groups)
            n, k = len(g), len(groups)
            rows.append({
                "axis": axis, "statistic": c, "H": h, "p_value": p,
                "epsilon_sq": (h - k + 1) / (n - k),
            })
    return pd.DataFrame(rows).sort_values(["axis", "epsilon_sq"], ascending=[True, False])


def stationarity_table(samples: List[VibrationSample], significance_level: float = 0.05) -> pd.DataFrame:
    """Run the project's StationarityAnalyzer voting test on every file."""
    from ..preprocessing.stationarity import StationarityAnalyzer

    analyzer = StationarityAnalyzer(significance_level=significance_level)
    rows = []
    for s in samples:
        results = analyzer.analyze(s.signal)
        votes = sum(r.is_stationary for r in results.values())
        rows.append({
            "file_id": s.file_id,
            "condition": s.condition,
            "axis": s.axis,
            "votes": votes,
            "n_tests": len(results),
            "likely_stationary": votes >= len(results) / 2,
            **{f"{name}_p": r.p_value for name, r in results.items()},
        })
    return pd.DataFrame(rows)


def mean_psd(
    samples: List[VibrationSample], fs: float, nperseg: int = 512
) -> Dict[tuple, tuple]:
    """
    Welch PSD averaged over files for each (condition, axis).

    Returns:
        {(condition, axis): (freqs, mean_psd, std_psd)}
    """
    out: Dict[tuple, list] = {}
    for s in samples:
        x = s.signal - np.mean(s.signal)
        f, pxx = sp_signal.welch(x, fs=fs, nperseg=min(nperseg, len(x)))
        out.setdefault((s.condition, s.axis), []).append((f, pxx))
    result = {}
    for key, lst in out.items():
        f = lst[0][0]
        P = np.vstack([p for _, p in lst if len(p) == len(f)])
        result[key] = (f, P.mean(axis=0), P.std(axis=0))
    return result


def dominant_peaks(psd: Dict[tuple, tuple], n_peaks: int = 5) -> pd.DataFrame:
    """Top spectral peaks (Hz) of each class/axis mean PSD."""
    rows = []
    for (cond, axis), (f, p, _) in psd.items():
        idx, _ = sp_signal.find_peaks(p, prominence=np.max(p) * 0.02)
        top = idx[np.argsort(p[idx])[::-1][:n_peaks]]
        rows.append({
            "condition": cond, "axis": axis,
            "peaks_hz": ", ".join(f"{f[i]:.1f}" for i in sorted(top)),
            "top_peak_hz": float(f[top[0]]) if len(top) else np.nan,
        })
    return pd.DataFrame(rows).sort_values(["axis", "condition"])


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _colors():
    # Okabe-Ito palette (colour-blind safe), one per class
    return dict(zip(CLASS_ORDER, ["#009E73", "#D55E00", "#0072B2", "#CC79A7"]))


def plot_timeline(catalog: pd.DataFrame):
    import matplotlib.pyplot as plt

    colors = _colors()
    fig, ax = plt.subplots(figsize=(11, 3.2))
    y_of = {a: i for i, a in enumerate(AXIS_ORDER)}
    for cond in CLASS_ORDER:
        g = catalog[catalog["condition"] == cond]
        ax.scatter(g["timestamp"], g["axis"].map(y_of), s=28, color=colors[cond], label=cond)
    ax.set_yticks(range(len(AXIS_ORDER)), AXIS_ORDER)
    ax.set_ylabel("Axis")
    ax.set_title("Recording start time per file — each class was recorded in its own session")
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.grid(axis="x", alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_waveforms(samples: List[VibrationSample], fs: float, n_show: int = 680):
    import matplotlib.pyplot as plt

    colors = _colors()
    fig, axes = plt.subplots(len(CLASS_ORDER), len(AXIS_ORDER), figsize=(13, 8), sharex=True, sharey=True)
    for i, cond in enumerate(CLASS_ORDER):
        for j, axis in enumerate(AXIS_ORDER):
            s = next((s for s in samples if s.condition == cond and s.axis == axis), None)
            ax = axes[i, j]
            if s is None:
                continue
            x = s.signal[:n_show]
            ax.plot(np.arange(len(x)) / fs, x, lw=0.6, color=colors[cond])
            if i == 0:
                ax.set_title(f"Axis {axis}")
            if j == 0:
                ax.set_ylabel(f"{cond}\nm/s²")
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    fig.suptitle(f"Example raw waveforms (first {n_show} samples, fs={fs:g} Hz)")
    fig.tight_layout()
    return fig


def plot_psd(psd: Dict[tuple, tuple]):
    import matplotlib.pyplot as plt

    colors = _colors()
    fig, axes = plt.subplots(1, len(AXIS_ORDER), figsize=(14, 3.8), sharey=True)
    for j, axis in enumerate(AXIS_ORDER):
        ax = axes[j]
        for cond in CLASS_ORDER:
            if (cond, axis) not in psd:
                continue
            f, p, _ = psd[(cond, axis)]
            ax.semilogy(f, p, lw=1.1, color=colors[cond], label=cond)
        ax.set_title(f"Axis {axis}")
        ax.set_xlabel("Frequency (Hz)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("PSD ((m/s²)²/Hz)")
    axes[-1].legend(frameon=False)
    fig.suptitle("Mean Welch PSD per class (DC removed)")
    fig.tight_layout()
    return fig


def plot_stat_distributions(catalog: pd.DataFrame, cols=("rms", "mean", "crest_factor", "kurtosis")):
    import matplotlib.pyplot as plt

    colors = _colors()
    fig, axes = plt.subplots(len(cols), len(AXIS_ORDER), figsize=(13, 2.6 * len(cols)), sharey="row")
    rng = np.random.default_rng(0)
    for i, c in enumerate(cols):
        for j, axis in enumerate(AXIS_ORDER):
            ax = axes[i, j]
            g = catalog[catalog["axis"] == axis]
            data = [g[g["condition"] == cond][c].values for cond in CLASS_ORDER]
            ax.boxplot(data, widths=0.5, showfliers=False)
            for k, (cond, vals) in enumerate(zip(CLASS_ORDER, data), start=1):
                ax.scatter(k + rng.uniform(-0.12, 0.12, len(vals)), vals, s=12, color=colors[cond], alpha=0.8)
            ax.set_xticks(range(1, len(CLASS_ORDER) + 1), CLASS_ORDER if i == len(cols) - 1 else [""] * len(CLASS_ORDER))
            if i == 0:
                ax.set_title(f"Axis {axis}")
            if j == 0:
                ax.set_ylabel(c)
            ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Per-file statistics by class (one dot per file)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------

def load_samples(
    data_dir: Union[str, Path],
    axes: Optional[List[str]] = None,
    apply_exclusions: bool = True,
) -> List[VibrationSample]:
    """Load samples, by default skipping files in configs/data_quality.yaml."""
    from .loader import load_exclusions

    exclude = load_exclusions() if apply_exclusions else []
    return VibrationDataLoader(data_dir, exclude_file_ids=exclude).load_all(axes=axes)
