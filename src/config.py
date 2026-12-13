from pathlib import Path
from typing import Any
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_SECTIONS = ("dataset_name", "data", "features", "model", "artifacts")


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    missing = [section for section in REQUIRED_SECTIONS if section not in cfg]
    if missing:
        raise ValueError(f"Config {path.name} is missing required sections: {missing}")

    return cfg


def resolve_path(relative_or_abs: str | Path) -> Path:
    path = Path(relative_or_abs)
    return path if path.is_absolute() else PROJECT_ROOT / path