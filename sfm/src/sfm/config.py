"""Small configuration helpers shared by scripts and the pipeline."""

from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
import yaml


def load_config(path: str | Path | None = None) -> Dict[str, Any]:
    """Load a YAML config file, falling back to the packaged default config."""
    if path is None:
        path = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config file {path} did not contain a mapping")
    return cfg


def merge_config(cfg: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Deep-merge ``overrides`` into a copy of ``cfg``.

    Nested dictionaries are merged recursively; scalar or list values replace
    the existing value. This makes experiment overrides concise.
    """
    out = copy.deepcopy(cfg)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge_config(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def save_config(cfg: Dict[str, Any], path: str | Path) -> None:
    """Write a config dictionary to YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and OpenCV random number generators."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    cv2.setRNGSeed(int(seed))
