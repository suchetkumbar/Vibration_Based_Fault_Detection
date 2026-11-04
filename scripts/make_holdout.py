"""
Freeze the final held-out set of file groups into configs/holdout.yaml.

Run once. The file is refused if it already exists unless --force is given,
because re-drawing the holdout after looking at results defeats its purpose.

Usage:
    python scripts/make_holdout.py [--frac 0.2] [--min-per-class 2]
                                   [--method latest|random] [--seed 0] [--force]
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import VibrationDataLoader, load_exclusions  # noqa: E402
from src.evaluation.holdout import HOLDOUT_PATH, group_table, save_holdout, select_holdout  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frac", type=float, default=0.2)
    ap.add_argument("--min-per-class", type=int, default=2)
    ap.add_argument("--method", choices=["latest", "random"], default="latest")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="Overwrite an existing holdout")
    args = ap.parse_args()

    # Groups come straight from the raw catalog, so the holdout does not
    # depend on any feature configuration.
    samples = VibrationDataLoader(ROOT / "Data", exclude_file_ids=load_exclusions()).load_all()
    import pandas as pd
    df = pd.DataFrame({
        "group_id": [f"{s.condition}_{s.file_path.stem}" for s in samples],
        "condition": [s.condition for s in samples],
        "timestamp": [s.metadata.timestamp for s in samples],
    })
    params = {"frac": args.frac, "min_per_class": args.min_per_class,
              "method": args.method, "seed": args.seed}
    ids = select_holdout(df, frac=args.frac, min_per_class=args.min_per_class,
                         method=args.method, seed=args.seed)
    try:
        path = save_holdout(ids, params, HOLDOUT_PATH, overwrite=args.force)
    except FileExistsError as e:
        raise SystemExit(f"Refusing to overwrite: {e}") from None

    g = group_table(df)
    g["holdout"] = g["group_id"].isin(ids)
    print(g.groupby("condition")["holdout"].agg(dev=lambda s: int((~s).sum()), holdout="sum").to_string())
    print(f"Wrote {path}: {len(ids)} groups")


if __name__ == "__main__":
    main()
