"""YAML configuration loader with safe validation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Union

try:
    import yaml
except ImportError:  # pragma: no cover - optional in bare stdlib test env
    yaml = None


def load_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a YAML configuration file as a dictionary."""
    if yaml is None:
        raise RuntimeError("PyYAML is required to load YAML configs. Install with: pip install pyyaml")
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def save_yaml(data: Dict[str, Any], path: Union[str, Path]) -> Path:
    """Persist a dictionary to YAML, creating parent directories if needed."""
    if yaml is None:
        raise RuntimeError("PyYAML is required to save YAML configs. Install with: pip install pyyaml")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)
    return out_path
