"""Config loading, paths and seeding shared by all steps."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    with open(ROOT / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def p(rel: str) -> Path:
    """Absolute path inside the project."""
    return ROOT / rel


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_json(obj, rel: str) -> None:
    path = p(rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(rel: str):
    with open(p(rel), "r", encoding="utf-8") as f:
        return json.load(f)


def thermal_noise_dbm(bandwidth_hz: float, nf_db: float) -> float:
    return -174.0 + 10.0 * np.log10(bandwidth_hz) + nf_db
