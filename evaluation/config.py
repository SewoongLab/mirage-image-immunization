"""Small Hydra-compatible config loader with a PyYAML fallback.

The experiment environment used by this repo does not always have Hydra
installed. These helpers keep the command-line interfaces compatible with
Hydra-style YAML composition and dotted overrides while still supporting
minimal local runs with PyYAML only.
"""

from __future__ import annotations

import copy
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def _read_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text())
    return data if isinstance(data, dict) else {}


def _deep_merge(base: dict[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _deep_merge(dict(out[key]), value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _parse_scalar(value: str) -> Any:
    if value == "null":
        return None
    if value == "true":
        return True
    if value == "false":
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    if "," in value:
        return [_parse_scalar(part) for part in value.split(",")]
    return value


def _set_dotted(cfg: dict[str, Any], key: str, value: Any) -> None:
    cursor = cfg
    parts = key.split(".")
    for part in parts[:-1]:
        existing = cursor.get(part)
        if not isinstance(existing, dict):
            existing = {}
            cursor[part] = existing
        cursor = existing
    cursor[parts[-1]] = value


def _load_group(group: str, name: str) -> dict[str, Any]:
    return _read_yaml(CONFIG_DIR / group / f"{name}.yaml")


def load_config(config_name: str, argv: list[str] | None = None) -> dict[str, Any]:
    """Load a top-level config and apply Hydra-style key=value overrides."""

    args = list(sys.argv[1:] if argv is None else argv)
    try:
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf

        overrides = [arg for arg in args if "=" in arg]
        with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
            cfg = compose(config_name=config_name, overrides=overrides)
        return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]
    except ModuleNotFoundError:
        pass

    cfg = _read_yaml(CONFIG_DIR / f"{config_name}.yaml")
    defaults = cfg.pop("defaults", []) or []
    merged: dict[str, Any] = {}
    for item in defaults:
        if item == "_self_":
            continue
        if isinstance(item, Mapping):
            for group, value in item.items():
                if isinstance(value, list):
                    merged[group] = [_load_group(group, str(name)) for name in value]
                else:
                    merged[group] = _load_group(group, str(value))
    merged = _deep_merge(merged, cfg)

    for arg in args:
        if arg.startswith("--"):
            # Accept and ignore common Hydra flags in fallback mode.
            continue
        if "=" not in arg:
            continue
        key, raw_value = arg.split("=", 1)
        if key in {"dataset", "adversary", "evaluator"}:
            parsed = _parse_scalar(raw_value)
            if key == "evaluator" and isinstance(parsed, list):
                merged[key] = [_load_group(key, str(name)) for name in parsed]
            else:
                merged[key] = _load_group(key, str(parsed))
            continue
        _set_dotted(merged, key, _parse_scalar(raw_value))
    return merged


def cfg_get(cfg: Mapping[str, Any], dotted: str, default: Any = None) -> Any:
    cursor: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cursor, Mapping) or part not in cursor:
            return default
        cursor = cursor[part]
    return cursor
