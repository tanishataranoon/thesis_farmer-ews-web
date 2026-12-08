"""Shared utilities: config loading, seeding, paths, JSON helpers.

torch is imported lazily so the data pipeline, baselines and evaluation
run on machines without PyTorch installed.
"""

import json
import random
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str = "configs/config.yaml") -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(path: str) -> Path:
    """Resolve a config path relative to the project root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def doy365(dates) -> np.ndarray:
    """Day of year on a fixed 365-day calendar.

    Feb 29 is mapped onto Feb 28 and later days of a leap year are shifted
    back by one, so 1 March is always day 60. Without this, every
    climatology keyed on day-of-year is misaligned by one day after
    February in leap years.
    """
    import pandas as pd

    d = pd.DatetimeIndex(dates)
    doy = d.dayofyear.values.copy()
    leap_after_feb = d.is_leap_year & (d.month > 2)
    doy[leap_after_feb] -= 1
    feb29 = (d.month == 2) & (d.day == 29)
    doy[feb29] = 59
    return doy


def model_dirs(cfg: dict, model_name: str, mode: str = None):
    """(checkpoint_dir, results_dir) for one model and evaluation mode.

    Every model writes ONLY inside its own folders:
        checkpoints/<model_name>/<mode>/
        outputs/Results/<model_name>/<mode>/
    """
    mode = mode or cfg["evaluation"]["mode"]
    ck = resolve(cfg["data"]["checkpoints_root"]) / model_name / mode
    res = resolve(cfg["data"]["results_root"]) / model_name / mode
    ck.mkdir(parents=True, exist_ok=True)
    (res / "figures").mkdir(parents=True, exist_ok=True)
    return ck, res
