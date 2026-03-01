"""Load YAML config with optional override from environment or CLI."""
from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML config file. Returns nested dict."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_nested(config: Dict[str, Any], key_path: str, default: Any = None) -> Any:
    """Get a value by dot path, e.g. 'image.prune_ratio'."""
    keys = key_path.split(".")
    obj = config
    for k in keys:
        obj = obj.get(k) if isinstance(obj, dict) else default
        if obj is None:
            return default
    return obj
