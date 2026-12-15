"""Configuration loading, saving, overriding, and reproducibility seeding."""

from __future__ import annotations

import copy
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - environment dependent
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


def _to_serializable(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    return obj


def deep_merge(base: Mapping[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in updates.items():
        if (
            isinstance(value, Mapping)
            and key in merged
            and isinstance(merged[key], dict)
        ):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def set_by_dotted_key(cfg: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = [p for p in dotted_key.split(".") if p]
    if not parts:
        raise ValueError(f"Invalid empty override key: {dotted_key!r}")

    cursor: dict[str, Any] = cfg
    for part in parts[:-1]:
        existing = cursor.get(part)
        if existing is None:
            cursor[part] = {}
            cursor = cursor[part]
        elif isinstance(existing, dict):
            cursor = existing
        else:
            raise TypeError(
                f"Cannot set nested key {dotted_key!r}: intermediate key {part!r} "
                f"is {type(existing).__name__}, not dict."
            )
    cursor[parts[-1]] = copy.deepcopy(value)


def _apply_overrides(
    cfg: dict[str, Any],
    overrides: Mapping[str, Any] | Sequence[str],
) -> dict[str, Any]:
    result = copy.deepcopy(cfg)

    if isinstance(overrides, Mapping):
        for key, value in overrides.items():
            key_str = str(key)
            if "." in key_str:
                set_by_dotted_key(result, key_str, value)
            elif isinstance(value, Mapping) and isinstance(result.get(key_str), dict):
                result[key_str] = deep_merge(result[key_str], value)
            else:
                result[key_str] = copy.deepcopy(value)
        return result

    for item in overrides:
        if "=" not in item:
            raise ValueError(
                f"Override entry must have 'key=value' format, got {item!r}"
            )
        raw_key, raw_val = item.split("=", 1)
        key = raw_key.strip()
        if not key:
            raise ValueError(f"Override key cannot be empty in {item!r}")
        parsed_val = yaml.safe_load(raw_val)
        set_by_dotted_key(result, key, parsed_val)

    return result


def load_config(
    path: str | Path,
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
) -> dict[str, Any]:
    """Load a YAML config file and optionally apply dict or 'key=value' overrides."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    raw_text = cfg_path.read_text(encoding="utf-8")
    loaded = yaml.safe_load(raw_text)
    if loaded is None:
        cfg: dict[str, Any] = {}
    elif isinstance(loaded, dict):
        cfg = loaded
    else:
        raise ValueError(
            f"Expected top-level YAML mapping in {cfg_path}, got {type(loaded).__name__}."
        )

    if overrides is not None:
        cfg = _apply_overrides(cfg, overrides)

    return cfg


def save_config(cfg: Mapping[str, Any], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serializable = _to_serializable(cfg)
    yaml_text = yaml.safe_dump(
        serializable,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )

    tmp_fd, tmp_name = tempfile.mkstemp(
        dir=str(out_path.parent),
        prefix=f".{out_path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as handle:
            handle.write(yaml_text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, out_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return out_path


def set_seed(seed: int, deterministic: bool = True) -> None:
    seed_int = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed_int)
    random.seed(seed_int)
    np.random.seed(seed_int)

    if TORCH_AVAILABLE and torch is not None:
        torch.manual_seed(seed_int)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed_int)
            torch.cuda.manual_seed_all(seed_int)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = bool(deterministic)
            torch.backends.cudnn.benchmark = not bool(deterministic)
