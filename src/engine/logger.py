"""Structured CSV, JSON, and optional TensorBoard experiment logging."""

from __future__ import annotations

import csv
import json
import os
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

try:
    from torch.utils.tensorboard import SummaryWriter as _SummaryWriter

    TENSORBOARD_AVAILABLE = True
except ImportError:  # pragma: no cover - environment dependent
    _SummaryWriter = None  # type: ignore[assignment]
    TENSORBOARD_AVAILABLE = False


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert values into JSON-serializable primitives."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


def _atomic_write_text(path: Path, text: str) -> Path:
    """Atomically write UTF-8 text to ``path`` (Google Drive safe)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return path


class ExperimentLogger:
    """Log per-epoch metrics to ``metrics.csv`` / ``metrics.json`` and ``run_summary.json``.

    Optionally mirrors scalar metrics to a TensorBoard ``SummaryWriter`` when
    ``enable_tensorboard=True`` and TensorBoard is installed.
    """

    def __init__(
        self,
        log_dir: str | Path,
        *,
        config: Mapping[str, Any] | None = None,
        enable_tensorboard: bool = False,
        tensorboard_dir: str | Path | None = None,
        resume: bool = False,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.metrics_csv_path = self.log_dir / "metrics.csv"
        self.metrics_json_path = self.log_dir / "metrics.json"
        self.run_summary_path = self.log_dir / "run_summary.json"
        self.config: dict[str, Any] | None = (
            _to_json_safe(config) if config is not None else None
        )

        self.history: list[dict[str, Any]] = []
        if resume and self.metrics_json_path.exists():
            self.history = self.load_history()

        self.writer: Any = None
        if enable_tensorboard:
            if TENSORBOARD_AVAILABLE and _SummaryWriter is not None:
                tb_dir = Path(tensorboard_dir) if tensorboard_dir is not None else (self.log_dir / "tb")
                tb_dir.mkdir(parents=True, exist_ok=True)
                self.writer = _SummaryWriter(log_dir=str(tb_dir))
            else:
                warnings.warn(
                    "TensorBoard requested but torch.utils.tensorboard is not installed; "
                    "continuing with CSV/JSON logging only.",
                    RuntimeWarning,
                    stacklevel=2,
                )

    def load_history(self) -> list[dict[str, Any]]:
        """Load previously logged epoch records from ``metrics.json`` if present."""
        if not self.metrics_json_path.exists():
            return []
        payload = json.loads(self.metrics_json_path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return [dict(item) for item in payload]
        return []

    def log_epoch(self, epoch: int, metrics: Mapping[str, Any]) -> dict[str, Any]:
        """Record one epoch's metrics and persist ``metrics.csv`` and ``metrics.json``."""
        record: dict[str, Any] = {"epoch": int(epoch)}
        for key, value in metrics.items():
            if key == "epoch":
                continue
            record[str(key)] = _to_json_safe(value)
        record.setdefault(
            "timestamp",
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )

        # Replace existing entry for same epoch if resuming and re-running that epoch.
        replaced = False
        for idx, existing in enumerate(self.history):
            if existing.get("epoch") == record["epoch"]:
                self.history[idx] = record
                replaced = True
                break
        if not replaced:
            self.history.append(record)
            self.history.sort(key=lambda r: int(r.get("epoch", 0)))

        self._write_metrics_json()
        self._write_metrics_csv()

        if self.writer is not None:
            for key, value in record.items():
                if key in ("epoch", "timestamp"):
                    continue
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    self.writer.add_scalar(key, float(value), int(epoch))
            self.writer.flush()

        return record

    def _write_metrics_json(self) -> Path:
        content = json.dumps(self.history, ensure_ascii=False, indent=2) + "\n"
        return _atomic_write_text(self.metrics_json_path, content)

    def _write_metrics_csv(self) -> Path:
        fieldnames: list[str] = ["epoch"]
        seen: set[str] = {"epoch"}
        for row in self.history:
            for key in row.keys():
                if key not in seen and key != "timestamp":
                    fieldnames.append(key)
                    seen.add(key)
        if any("timestamp" in row for row in self.history):
            fieldnames.append("timestamp")

        from io import StringIO

        buf = StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in self.history:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
        return _atomic_write_text(self.metrics_csv_path, buf.getvalue())

    def _infer_best_metrics(self) -> tuple[int | None, float | None, float | None]:
        """Infer best (epoch, val_cer, val_wer) from logged history."""
        best_epoch: int | None = None
        best_cer: float | None = None
        best_wer: float | None = None

        for row in self.history:
            val_cer = row.get("val_cer")
            if isinstance(val_cer, (int, float)) and not isinstance(val_cer, bool):
                val_cer_f = float(val_cer)
                if best_cer is None or val_cer_f < best_cer:
                    best_cer = val_cer_f
                    best_epoch = int(row["epoch"])
                    raw_wer = row.get("val_wer")
                    best_wer = (
                        float(raw_wer)
                        if isinstance(raw_wer, (int, float)) and not isinstance(raw_wer, bool)
                        else None
                    )
        return best_epoch, best_cer, best_wer

    def save_run_summary(
        self,
        *,
        model_params: Mapping[str, Any] | int | None = None,
        total_training_time_sec: float | None = None,
        best_epoch: int | None = None,
        best_val_cer: float | None = None,
        best_val_wer: float | None = None,
        config: Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> Path:
        """Write ``run_summary.json`` with model params, timing, best metrics, and config."""
        inferred_epoch, inferred_cer, inferred_wer = self._infer_best_metrics()
        resolved_best_epoch = best_epoch if best_epoch is not None else inferred_epoch
        resolved_best_cer = best_val_cer if best_val_cer is not None else inferred_cer
        resolved_best_wer = best_val_wer if best_val_wer is not None else inferred_wer
        resolved_config = (
            _to_json_safe(config)
            if config is not None
            else self.config
        )

        summary: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "epochs_completed": len(self.history),
            "model_params": _to_json_safe(model_params),
            "total_training_time_sec": (
                round(float(total_training_time_sec), 4)
                if total_training_time_sec is not None
                else None
            ),
            "best_epoch": int(resolved_best_epoch) if resolved_best_epoch is not None else None,
            "best_val_cer": float(resolved_best_cer) if resolved_best_cer is not None else None,
            "best_val_wer": float(resolved_best_wer) if resolved_best_wer is not None else None,
            "config": resolved_config,
        }
        if extra:
            for key, value in extra.items():
                summary[str(key)] = _to_json_safe(value)

        content = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
        return _atomic_write_text(self.run_summary_path, content)

    def close(self) -> None:
        """Flush and close the optional TensorBoard writer."""
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
            self.writer = None

    def __enter__(self) -> ExperimentLogger:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
