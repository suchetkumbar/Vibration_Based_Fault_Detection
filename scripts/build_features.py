"""
Build and cache feature tables from the raw CSVs.

Usage:
    python scripts/build_features.py [--config configs/features.yaml]
                                     [--data Data] [--out outputs/features]
                                     [--force]

Writes to ``<out>/<config-hash>/``:
    windows.parquet  one row per window   (file_id, group_id, condition, axis, ..., features)
    files.parquet    one row per file     (<feature>__mean, <feature>__std, n_windows)
    fused.parquet    one row per M(k)     (x_/y_/z_ prefixed file features; complete groups only)
    manifest.json    config, hash, exclusions, row counts, library versions

The hash covers the extractor config, aggregation stats and the exclusion
list, so changing any of them produces a new cache directory. An existing
cache is reused unless --force is given.
"""

import argparse
import json
import platform
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import config_hash, load_feature_config  # noqa: E402
from src.data import VibrationDataLoader, load_exclusions  # noqa: E402
from src.features import (  # noqa: E402
    FeatureExtractor,
    aggregate_windows,
    build_window_table,
    feature_columns,
    fuse_axes,
)


def cache_key(extractor: FeatureExtractor, stats, excluded) -> str:
    return config_hash({
        "extractor": extractor.config,
        "aggregation_stats": list(stats),
        "excluded": sorted(excluded),
    })


def build(config_path=None, data_dir=None, out_dir=None, force=False) -> Path:
    """Build (or reuse) the feature cache and return its directory."""
    cfg = load_feature_config(config_path)
    extractor = FeatureExtractor.from_config(cfg)
    stats = (cfg.get("aggregation", {}) or {}).get("stats", ["mean", "std"])
    excluded = load_exclusions()

    key = cache_key(extractor, stats, excluded)
    out = Path(out_dir or ROOT / "outputs" / "features") / key
    if (out / "manifest.json").exists() and not force:
        print(f"Cache hit: {out}")
        return out
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    samples = VibrationDataLoader(data_dir or ROOT / "Data", exclude_file_ids=excluded).load_all()
    windows = build_window_table(samples, extractor)
    files = aggregate_windows(windows, stats=stats)
    fused = fuse_axes(files, how="inner")
    elapsed = time.time() - t0

    feats = feature_columns(windows)
    n_nonfinite = int((~np.isfinite(windows[feats].to_numpy())).sum())
    if n_nonfinite:
        raise ValueError(f"{n_nonfinite} non-finite feature values in window table")
    missing = sorted(set(files["group_id"]) - set(fused["group_id"]))

    windows.to_parquet(out / "windows.parquet", index=False)
    files.to_parquet(out / "files.parquet", index=False)
    fused.to_parquet(out / "fused.parquet", index=False)

    import scipy
    import sklearn

    manifest = {
        "hash": key,
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
        "feature_config": cfg,
        "extractor": extractor.config,
        "aggregation_stats": list(stats),
        "excluded_files": excluded,
        "counts": {
            "files": int(files.shape[0]),
            "windows": int(windows.shape[0]),
            "fused_groups": int(fused.shape[0]),
            "groups_dropped_from_fused": missing,
            "window_features": len(feats),
            "file_features": len(feature_columns(files)),
            "fused_features": int(fused.shape[1] - 3),
            "windows_per_file": windows.groupby("file_id").size().describe().round(2).to_dict(),
        },
        "build_seconds": round(elapsed, 1),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(
        f"Built {out} in {elapsed:.1f}s: {len(windows)} windows, {len(files)} files, "
        f"{len(fused)} fused groups (dropped incomplete: {missing or 'none'})"
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="Feature config YAML (default configs/features.yaml)")
    ap.add_argument("--data", default=None, help="Data directory (default <repo>/Data)")
    ap.add_argument("--out", default=None, help="Cache root (default <repo>/outputs/features)")
    ap.add_argument("--force", action="store_true", help="Rebuild even if the cache exists")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    build(args.config, args.data, args.out, args.force)


if __name__ == "__main__":
    main()
