"""YAML config loading with dotted overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def load_config(path: str | Path | None = None, overrides: Iterable[str] = ()) -> dict[str, Any]:
    """Load a YAML config and apply ``section.key=value`` overrides (values parsed as YAML)."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    for item in overrides:
        apply_override(cfg, item)
    return cfg


def apply_override(cfg: dict[str, Any], item: str) -> None:
    if "=" not in item:
        raise ValueError(f"Override {item!r} must look like section.key=value")
    dotted, raw = item.split("=", 1)
    keys = dotted.strip().split(".")
    node = cfg
    for key in keys[:-1]:
        if not isinstance(node.get(key), dict):
            raise KeyError(f"Unknown config section {key!r} in override {item!r}")
        node = node[key]
    if keys[-1] not in node:
        raise KeyError(f"Unknown config key {dotted!r}")
    node[keys[-1]] = yaml.safe_load(raw)


def expand(path: str | Path) -> Path:
    return Path(path).expanduser()
