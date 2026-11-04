"""
Configuration loading.

All YAML files live in ``<repo>/configs``. Code should read parameters
through these helpers rather than hard-coding defaults, so that the YAML is
the single source of truth and can be hashed for caching / experiment
tracking.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def load_yaml(path_or_name: Union[str, Path]) -> Dict[str, Any]:
    """
    Load a YAML config.

    Args:
        path_or_name: A path, or a bare name such as ``"features"`` which
            resolves to ``configs/features.yaml``.
    """
    path = Path(path_or_name)
    if not path.suffix:
        path = CONFIG_DIR / f"{path_or_name}.yaml"
    elif not path.is_absolute() and not path.exists():
        path = REPO_ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_feature_config(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load ``configs/features.yaml`` (or an explicit path)."""
    return load_yaml(path or "features")


def load_model_config(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load ``configs/models.yaml`` (or an explicit path)."""
    return load_yaml(path or "models")


def config_hash(cfg: Dict[str, Any], length: int = 10) -> str:
    """Stable short hash of a (JSON-serialisable) config dict."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:length]
