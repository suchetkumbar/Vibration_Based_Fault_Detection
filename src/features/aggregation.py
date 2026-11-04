"""
Aggregation of window-level features to file level, and axis fusion.

Three granularities are used downstream:

1. **window**: one row per window per file (``build_window_table``).
2. **file**: one row per file (condition, stem, axis), with statistics over
   its windows (``aggregate_windows``).
3. **fused**: one row per file group (condition, stem) with the X/Y/Z file
   rows side by side (``fuse_axes``). The axes are separate recordings, so
   this is a late fusion of per-file summaries. Windows are never aligned.

Metadata columns are kept separate from feature columns via ``META_COLS``.
"""

from typing import Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..data.loader import VibrationSample
from .extractor import FeatureExtractor

META_COLS = [
    "file_id", "group_id", "condition", "axis", "stem",
    "timestamp", "n_samples", "window_idx", "n_windows",
]
AXES = ("X", "Y", "Z")


def feature_columns(df: pd.DataFrame) -> List[str]:
    """Columns of ``df`` that are features (not metadata)."""
    return [c for c in df.columns if c not in META_COLS]


def build_window_table(
    samples: Iterable[VibrationSample], extractor: FeatureExtractor
) -> pd.DataFrame:
    """
    Extract window-level features for every sample.

    Returns:
        DataFrame with META_COLS (minus n_windows) + feature columns.
        ``group_id`` = condition + file stem: the unit that must never be
        split across train/test.
    """
    frames = []
    for s in samples:
        feats = extractor.extract_from_signal(s.signal).features
        meta = pd.DataFrame({
            "file_id": s.file_id,
            "group_id": f"{s.condition}_{s.file_path.stem}",
            "condition": s.condition,
            "axis": s.axis,
            "stem": s.file_path.stem,
            "timestamp": s.metadata.timestamp,
            "n_samples": s.n_samples,
            "window_idx": np.arange(len(feats)),
        })
        frames.append(pd.concat([meta, feats.reset_index(drop=True)], axis=1))
    return pd.concat(frames, ignore_index=True)


def aggregate_windows(
    windows: pd.DataFrame, stats: Sequence[str] = ("mean", "std")
) -> pd.DataFrame:
    """
    Reduce window rows to one row per file.

    Feature columns become ``<feature>__<stat>``. ``std`` of a single-window
    file is defined as 0.
    """
    feats = feature_columns(windows)
    keys = ["file_id", "group_id", "condition", "axis", "stem", "timestamp", "n_samples"]
    # Group a frame containing only the key + features: in pandas 3 a column
    # literally named "axis" breaks DataFrameGroupBy.agg(list_of_funcs).
    agg = windows[["file_id"] + feats].groupby("file_id", sort=False).agg(list(stats))
    agg.columns = [f"{f}__{s}" for f, s in agg.columns]
    agg = agg.fillna(0.0)
    grouped = windows[keys].groupby("file_id", sort=False)
    meta = grouped.first()
    meta["n_windows"] = grouped.size()
    return meta.join(agg).reset_index()


def fuse_axes(
    files: pd.DataFrame, axes: Sequence[str] = AXES, how: str = "inner"
) -> pd.DataFrame:
    """
    Late fusion: one row per (condition, stem) with per-axis file features
    prefixed ``x_``, ``y_``, ``z_``.

    Args:
        how: ``"inner"`` drops groups missing any axis (e.g. after a file was
            excluded); ``"outer"`` keeps them with NaN.
    """
    feats = feature_columns(files)
    out: Optional[pd.DataFrame] = None
    for ax in axes:
        part = files[files["axis"] == ax][["group_id", "condition", "stem"] + feats]
        part = part.rename(columns={f: f"{ax.lower()}_{f}" for f in feats})
        out = part if out is None else out.merge(part, on=["group_id", "condition", "stem"], how=how)
    return out.reset_index(drop=True)
