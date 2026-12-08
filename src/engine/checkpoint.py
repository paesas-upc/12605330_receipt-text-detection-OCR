"""Drive-safe checkpoint saving and loading for resumeable Colab training."""

from __future__ import annotations

import os
import pickle
import tempfile
from pathlib import Path
from typing import Any, Mapping

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - environment dependent
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


def build_checkpoint_state(
    *,
    epoch: int,
    model: Any,
    optimizer: Any | None = None,
    scheduler: Any | None = None,
    scaler: Any | None = None,
    best_metric: float | None = None,
    best_val_cer: float | None = None,
    best_val_wer: float | None = None,
    best_epoch: int | None = None,
    epochs_without_improvement: int = 0,
    metrics: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
    vocab_size: int | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a serializable checkpoint state dictionary."""
    state: dict[str, Any] = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict() if hasattr(model, "state_dict") else model,
        "optimizer_state_dict": (
            optimizer.state_dict()
            if optimizer is not None and hasattr(optimizer, "state_dict")
            else None
        ),
        "scheduler_state_dict": (
            scheduler.state_dict()
            if scheduler is not None and hasattr(scheduler, "state_dict")
            else None
        ),
        "scaler_state_dict": (
            scaler.state_dict()
            if scaler is not None and hasattr(scaler, "state_dict")
            else None
        ),
        "best_metric": best_metric,
        "best_val_cer": best_val_cer,
        "best_val_wer": best_val_wer,
        "best_epoch": best_epoch,
        "epochs_without_improvement": int(epochs_without_improvement),
        "metrics": dict(metrics) if metrics is not None else {},
        "config": dict(config) if config is not None else None,
        "vocab_size": int(vocab_size) if vocab_size is not None else None,
    }
    if extra:
        state["extra"] = dict(extra)
    return state


def restore_checkpoint_state(
    checkpoint: Mapping[str, Any],
    model: Any,
    *,
    optimizer: Any | None = None,
    scheduler: Any | None = None,
    scaler: Any | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Restore model and optional optimizer/scheduler/scaler states from a checkpoint."""
    model_state = checkpoint.get("model_state_dict")
    if model_state is not None and hasattr(model, "load_state_dict"):
        model.load_state_dict(model_state, strict=strict)

    opt_state = checkpoint.get("optimizer_state_dict")
    if optimizer is not None and opt_state is not None and hasattr(optimizer, "load_state_dict"):
        optimizer.load_state_dict(opt_state)

    sched_state = checkpoint.get("scheduler_state_dict")
    if scheduler is not None and sched_state is not None and hasattr(scheduler, "load_state_dict"):
        scheduler.load_state_dict(sched_state)

    scaler_state = checkpoint.get("scaler_state_dict")
    if scaler is not None and scaler_state is not None and hasattr(scaler, "load_state_dict"):
        scaler.load_state_dict(scaler_state)

    return {
        "epoch": int(checkpoint.get("epoch", 0)),
        "best_metric": checkpoint.get("best_metric"),
        "best_val_cer": checkpoint.get("best_val_cer"),
        "best_val_wer": checkpoint.get("best_val_wer"),
        "best_epoch": checkpoint.get("best_epoch"),
        "epochs_without_improvement": int(checkpoint.get("epochs_without_improvement", 0)),
        "metrics": dict(checkpoint.get("metrics") or {}),
    }


class CheckpointManager:
    """Manage ``latest.pt``, ``best.pt``, and periodic epoch checkpoints atomically.

    Writes each checkpoint to a temporary file in ``checkpoint_dir``, calls
    ``fsync``, and atomically replaces the destination via ``os.replace`` so
    interrupted Google Colab sessions never leave half-written checkpoints on
    Google Drive.
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        save_every_n_epochs: int = 5,
        monitor: str = "val_cer",
        mode: str = "min",
    ) -> None:
        if mode not in ("min", "max"):
            raise ValueError(f"CheckpointManager mode must be 'min' or 'max', got {mode!r}.")
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.save_every_n_epochs = int(save_every_n_epochs)
        self.monitor = str(monitor)
        self.mode = mode

    @property
    def latest_path(self) -> Path:
        return self.checkpoint_dir / "latest.pt"

    @property
    def best_path(self) -> Path:
        return self.checkpoint_dir / "best.pt"

    def epoch_path(self, epoch: int) -> Path:
        return self.checkpoint_dir / f"epoch_{int(epoch):04d}.pt"

    def has_latest(self) -> bool:
        return self.latest_path.exists()

    def has_best(self) -> bool:
        return self.best_path.exists()

    def list_epoch_checkpoints(self) -> list[Path]:
        """Return periodic ``epoch_*.pt`` checkpoints sorted ascending by name."""
        return sorted(self.checkpoint_dir.glob("epoch_*.pt"))

    def is_better(self, current: float, best: float | None) -> bool:
        """Return True if ``current`` improves upon ``best`` according to ``self.mode``."""
        if best is None:
            return True
        if self.mode == "min":
            return float(current) < float(best)
        return float(current) > float(best)

    def _atomic_save(self, payload: Mapping[str, Any], target_path: Path) -> Path:
        """Write ``payload`` to ``target_path`` atomically via a temporary file."""
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_name = tempfile.mkstemp(
            dir=str(target_path.parent),
            prefix=f".{target_path.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(tmp_fd, "wb") as handle:
                if TORCH_AVAILABLE and torch is not None:
                    torch.save(dict(payload), handle)
                else:
                    pickle.dump(dict(payload), handle, protocol=pickle.HIGHEST_PROTOCOL)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, target_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return target_path

    def save_checkpoint(
        self,
        state: Mapping[str, Any],
        *,
        epoch: int,
        is_best: bool = False,
        save_periodic: bool | None = None,
    ) -> dict[str, Path]:
        """Save ``latest.pt``, optionally ``best.pt``, and periodic epoch checkpoints."""
        saved: dict[str, Path] = {}
        saved["latest"] = self._atomic_save(state, self.latest_path)

        if is_best:
            saved["best"] = self._atomic_save(state, self.best_path)

        should_save_periodic = (
            save_periodic
            if save_periodic is not None
            else (self.save_every_n_epochs > 0 and int(epoch) % self.save_every_n_epochs == 0)
        )
        if should_save_periodic:
            saved["periodic"] = self._atomic_save(state, self.epoch_path(epoch))

        return saved

    def load_checkpoint(
        self,
        path: str | Path | None = None,
        *,
        map_location: Any = "cpu",
        weights_only: bool = False,
    ) -> dict[str, Any]:
        """Load a checkpoint dictionary from ``path`` (defaults to ``latest.pt``)."""
        ckpt_path = self.latest_path if path is None else Path(path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        if TORCH_AVAILABLE and torch is not None:
            try:
                loaded = torch.load(
                    ckpt_path,
                    map_location=map_location,
                    weights_only=weights_only,
                )
            except TypeError:
                # Compatibility with older PyTorch versions without weights_only arg.
                loaded = torch.load(ckpt_path, map_location=map_location)
        else:
            with ckpt_path.open("rb") as handle:
                loaded = pickle.load(handle)

        if not isinstance(loaded, dict):
            raise ValueError(
                f"Expected checkpoint dict at {ckpt_path}, got {type(loaded).__name__}."
            )
        return loaded
