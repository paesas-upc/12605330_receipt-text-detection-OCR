"""Training and evaluation loop for CTC-based receipt OCR models."""

from __future__ import annotations

import contextlib
import inspect
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.data.vocab import CharVocab
from src.engine.checkpoint import (
    CheckpointManager,
    build_checkpoint_state,
    restore_checkpoint_state,
)
from src.engine.logger import ExperimentLogger
from src.evaluation import (
    ctc_beam_search_decode,
    ctc_greedy_decode,
    evaluate_predictions,
)
from src.models import (
    TORCH_AVAILABLE,
    compute_backbone_output_widths,
    count_parameters,
)

if TORCH_AVAILABLE:
    import torch
    import torch.nn as nn
else:  # pragma: no cover - environment dependent
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


def compute_warmup_cosine_lr_factor(
    epoch_idx: int,
    total_epochs: int,
    warmup_epochs: int = 0,
    min_lr_ratio: float = 0.01,
) -> float:
    """Compute LR multiplier for 0-indexed ``epoch_idx`` under linear warmup + cosine decay.

    Args:
        epoch_idx: 0-based epoch index (as passed by PyTorch ``LambdaLR``).
        total_epochs: Total scheduled training epochs (>= 1).
        warmup_epochs: Number of linear warmup epochs (>= 0).
        min_lr_ratio: Minimum LR ratio at the end of cosine decay (in ``[0.0, 1.0]``).

    Returns:
        Multiplicative learning-rate factor in ``(0.0, 1.0]``.
    """
    total = max(1, int(total_epochs))
    warmup = max(0, min(int(warmup_epochs), total))
    idx = max(0, int(epoch_idx))
    min_ratio = max(0.0, min(1.0, float(min_lr_ratio)))

    if warmup > 0 and idx < warmup:
        return float(idx + 1) / float(warmup)

    decay_epochs = total - warmup
    if decay_epochs <= 1:
        return 1.0

    progress = min(1.0, max(0.0, float(idx - warmup) / float(decay_epochs - 1)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def build_optimizer_param_groups(
    model: Any,
    lr: float,
    weight_decay: float,
    backbone_lr_scale: float = 0.1,
) -> list[dict[str, Any]]:
    """Build optimizer parameter groups with differential LR for ``model.backbone``.

    Parameters under ``model.backbone`` receive ``lr * backbone_lr_scale`` while
    sequence-head and classifier parameters receive ``lr``. If ``model`` has no
    ``.backbone`` attribute (or no trainable backbone parameters), falls back to
    a single parameter group at ``lr``.
    """
    lr_val = float(lr)
    wd_val = float(weight_decay)
    scale_val = float(backbone_lr_scale)
    if lr_val <= 0.0:
        raise ValueError(f"lr must be positive, got {lr_val}.")
    if wd_val < 0.0:
        raise ValueError(f"weight_decay must be non-negative, got {wd_val}.")
    if scale_val < 0.0:
        raise ValueError(f"backbone_lr_scale must be non-negative, got {scale_val}.")

    target = getattr(model, "module", model)
    backbone = getattr(target, "backbone", None)

    if backbone is not None and callable(getattr(backbone, "parameters", None)):
        backbone_params = [
            p for p in backbone.parameters() if getattr(p, "requires_grad", True)
        ]
        backbone_ids = {id(p) for p in backbone_params}
        head_params = [
            p
            for p in target.parameters()
            if getattr(p, "requires_grad", True) and id(p) not in backbone_ids
        ]

        groups: list[dict[str, Any]] = []
        if head_params:
            groups.append(
                {
                    "name": "head",
                    "params": head_params,
                    "lr": lr_val,
                    "weight_decay": wd_val,
                }
            )
        if backbone_params:
            groups.append(
                {
                    "name": "backbone",
                    "params": backbone_params,
                    "lr": lr_val * scale_val,
                    "weight_decay": wd_val,
                }
            )
        if groups:
            return groups

    all_params = [p for p in target.parameters() if getattr(p, "requires_grad", True)]
    return [
        {
            "name": "all",
            "params": all_params,
            "lr": lr_val,
            "weight_decay": wd_val,
        }
    ]


def count_ctc_infeasible_samples(
    input_lengths: Sequence[int] | Any,
    target_sequences: Sequence[Sequence[Any]] | Any,
) -> int:
    """Count samples where CTC cannot align target into ``input_len`` timesteps.

    Matches PyTorch ``CTCLoss`` infeasibility before ``zero_infinity=True`` masks
    them: a target sequence ``t`` requires at least ``len(t) + adjacent_repeats``
    input timesteps (each repeated adjacent symbol needs an intervening blank).
    """
    lengths = (
        input_lengths.detach().cpu().tolist()
        if hasattr(input_lengths, "detach")
        else (input_lengths.tolist() if hasattr(input_lengths, "tolist") else list(input_lengths))
    )
    seqs = list(target_sequences)
    if len(lengths) != len(seqs):
        raise ValueError(
            f"Length mismatch: got {len(lengths)} input_lengths and {len(seqs)} target_sequences."
        )

    infeasible = 0
    for inp_len, raw_seq in zip(lengths, seqs):
        if hasattr(raw_seq, "detach"):
            seq: Sequence[Any] = raw_seq.detach().cpu().tolist()
        elif hasattr(raw_seq, "tolist"):
            seq = raw_seq.tolist()
        else:
            seq = raw_seq
        adj_repeats = sum(1 for a, b in zip(seq, seq[1:]) if a == b)
        min_required = len(seq) + adj_repeats
        if min_required > int(inp_len):
            infeasible += 1
    return infeasible


def _split_batch_target_sequences(targets: Any, target_lengths: Any) -> list[list[int]]:
    """Slice 1D concatenated or 2D padded CTC targets into per-sample token lists."""
    lengths = (
        target_lengths.detach().cpu().tolist()
        if hasattr(target_lengths, "detach")
        else [int(v) for v in target_lengths]
    )
    t_cpu = targets.detach().cpu() if hasattr(targets, "detach") else targets
    ndim = getattr(t_cpu, "ndim", 1)
    if ndim == 2:
        rows = t_cpu.tolist() if hasattr(t_cpu, "tolist") else list(t_cpu)
        return [list(row[: int(n)]) for row, n in zip(rows, lengths)]

    flat = t_cpu.tolist() if hasattr(t_cpu, "tolist") else list(t_cpu)
    sequences: list[list[int]] = []
    offset = 0
    for n in lengths:
        n_int = int(n)
        sequences.append(flat[offset : offset + n_int])
        offset += n_int
    return sequences


def model_accepts_image_widths(model: Any) -> bool:
    """Return True if ``model``'s forward signature accepts an ``image_widths`` keyword argument."""
    target = getattr(model, "module", model)
    fn = getattr(target, "forward", None)
    if not callable(fn):
        fn = target if callable(target) else None
    if fn is None:
        return False

    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False

    for name, param in sig.parameters.items():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if name == "image_widths" and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def forward_model(
    model: Any,
    images: Any,
    image_widths: Any = None,
    *,
    accepts_image_widths: bool | None = None,
) -> Any:
    """Invoke ``model`` passing ``image_widths`` only when its forward signature accepts it."""
    use_widths = (
        model_accepts_image_widths(model)
        if accepts_image_widths is None
        else bool(accepts_image_widths)
    )
    if use_widths:
        return model(images, image_widths=image_widths)
    return model(images)


def _make_grad_scaler(enabled: bool) -> Any:
    """Create a CUDA GradScaler compatible across PyTorch 1.x and 2.x."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _autocast_context(device_type: str, enabled: bool) -> Any:
    """Return an autocast context manager for CUDA AMP, or a no-op context."""
    if not enabled or device_type != "cuda":
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


class Trainer:
    """End-to-end CTC OCR trainer with AMP, cosine warmup LR, early stopping, and Drive checkpoints."""

    def __init__(
        self,
        model: Any,
        vocab: CharVocab,
        cfg: Mapping[str, Any],
        *,
        device: str | Any | None = None,
        logger: ExperimentLogger | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        optimizer: Any | None = None,
        scheduler: Any | None = None,
        criterion: Any | None = None,
    ) -> None:
        if not TORCH_AVAILABLE or torch is None or nn is None:
            raise ImportError(
                "PyTorch is required to instantiate Trainer. Install torch to run training."
            )

        self.cfg: dict[str, Any] = dict(cfg)
        self.vocab = vocab

        if device is None or str(device) == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = model.to(self.device)
        self._model_accepts_image_widths: bool = model_accepts_image_widths(self.model)
        self.logger = logger
        self.checkpoint_manager = checkpoint_manager

        model_cfg = self.cfg.get("model", {})
        train_cfg = self.cfg.get("training", {})
        eval_cfg = self.cfg.get("evaluation", {})

        self.epochs = int(train_cfg.get("epochs", 40))
        self.learning_rate = float(train_cfg.get("learning_rate", 3.0e-4))
        self.backbone_lr_scale = float(train_cfg.get("backbone_lr_scale", 0.1))
        self.weight_decay = float(train_cfg.get("weight_decay", 1.0e-4))
        self.warmup_epochs = int(train_cfg.get("warmup_epochs", 3))
        self.min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.01))
        self.grad_clip_norm = float(train_cfg.get("grad_clip_norm", 5.0))
        self.early_stopping_patience = int(train_cfg.get("early_stopping_patience", 8))
        self.use_amp = bool(train_cfg.get("amp", True)) and self.device.type == "cuda"

        self.decode_strategy = str(eval_cfg.get("decode_strategy", "greedy")).lower()
        self.unicode_normalization = eval_cfg.get("unicode_normalization", "NFC")
        self.ctc_blank_id = int(model_cfg.get("ctc_blank_id", vocab.blank_id))

        self.criterion = (
            criterion
            if criterion is not None
            else nn.CTCLoss(blank=self.ctc_blank_id, zero_infinity=True)
        )
        self.optimizer = (
            optimizer
            if optimizer is not None
            else self._build_optimizer(train_cfg)
        )
        self.scheduler = (
            scheduler
            if scheduler is not None
            else self._build_scheduler(train_cfg)
        )
        self.scaler = _make_grad_scaler(enabled=self.use_amp)

        # Training state (preserved across checkpoints / resume).
        self.best_metric: float | None = None
        self.best_val_cer: float | None = None
        self.best_val_wer: float | None = None
        self.best_epoch: int | None = None
        self.epochs_without_improvement: int = 0

    def _build_optimizer(self, train_cfg: Mapping[str, Any]) -> Any:
        opt_name = str(train_cfg.get("optimizer", "adamw")).lower()
        param_groups = build_optimizer_param_groups(
            self.model,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            backbone_lr_scale=self.backbone_lr_scale,
        )
        if opt_name == "adamw":
            return torch.optim.AdamW(
                param_groups,
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )
        if opt_name == "adam":
            return torch.optim.Adam(
                param_groups,
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )
        if opt_name == "sgd":
            return torch.optim.SGD(
                param_groups,
                lr=self.learning_rate,
                momentum=float(train_cfg.get("momentum", 0.9)),
                weight_decay=self.weight_decay,
            )
        raise ValueError(
            f"Unsupported optimizer {opt_name!r}. Expected one of ('adamw', 'adam', 'sgd')."
        )

    def _build_scheduler(self, train_cfg: Mapping[str, Any]) -> Any | None:
        sched_name = str(train_cfg.get("scheduler", "cosine")).lower()
        if sched_name in ("none", "constant", ""):
            return None
        if sched_name == "cosine":
            total_epochs = self.epochs
            warmup_epochs = self.warmup_epochs
            min_lr_ratio = self.min_lr_ratio
            return torch.optim.lr_scheduler.LambdaLR(
                self.optimizer,
                lr_lambda=lambda ep: compute_warmup_cosine_lr_factor(
                    ep,
                    total_epochs=total_epochs,
                    warmup_epochs=warmup_epochs,
                    min_lr_ratio=min_lr_ratio,
                ),
            )
        raise ValueError(
            f"Unsupported scheduler {sched_name!r}. Expected 'cosine' or 'none'."
        )

    def _forward_model(self, images: Any, image_widths: Any = None) -> Any:
        """Run ``self.model`` forward, passing ``image_widths`` when supported."""
        accepts_widths = getattr(self, "_model_accepts_image_widths", None)
        return forward_model(
            self.model,
            images,
            image_widths=image_widths,
            accepts_image_widths=accepts_widths,
        )

    def _compute_input_lengths(self, image_widths: Any, max_time_steps: int) -> Any:
        if hasattr(self.model, "compute_output_widths"):
            lengths = self.model.compute_output_widths(
                image_widths,
                max_output_width=max_time_steps,
            )
        else:
            lengths = compute_backbone_output_widths(
                image_widths,
                max_output_width=max_time_steps,
            )

        if not isinstance(lengths, torch.Tensor):
            lengths = torch.tensor(lengths, dtype=torch.long)
        return lengths.to(device=self.device, dtype=torch.long).clamp(
            min=1,
            max=max_time_steps,
        )

    def current_lr(self) -> float:
        """Return the current optimizer learning rate."""
        return float(self.optimizer.param_groups[0]["lr"])

    def train_one_epoch(self, train_loader: Any, epoch: int = 1) -> dict[str, float]:
        """Run a single training epoch and return loss, LR, and timing metrics."""
        self.model.train()
        start_time = time.perf_counter()

        total_loss = 0.0
        total_samples = 0
        total_seen_samples = 0
        ctc_infeasible_samples = 0
        num_batches = 0

        for batch in train_loader:
            images = batch["images"].to(self.device, non_blocking=True)
            targets = batch["targets"].to(self.device, non_blocking=True, dtype=torch.long)
            target_lengths = batch["target_lengths"].to(
                self.device,
                non_blocking=True,
                dtype=torch.long,
            )
            image_widths = batch.get("image_widths")
            batch_size = int(images.shape[0])
            if batch_size == 0:
                continue

            self.optimizer.zero_grad(set_to_none=True)

            with _autocast_context(self.device.type, self.use_amp):
                log_probs = self._forward_model(images, image_widths=image_widths)  # (T, B, C)
                max_time_steps = int(log_probs.shape[0])
                input_lengths = self._compute_input_lengths(image_widths, max_time_steps)
                target_sequences = _split_batch_target_sequences(targets, target_lengths)
                ctc_infeasible_samples += count_ctc_infeasible_samples(
                    input_lengths,
                    target_sequences,
                )
                total_seen_samples += batch_size
                # Compute CTC loss in fp32 for numerical stability under AMP.
                loss = self.criterion(
                    log_probs.float(),
                    targets,
                    input_lengths,
                    target_lengths,
                )

            if self.use_amp:
                self.scaler.scale(loss).backward()
                if self.grad_clip_norm > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.grad_clip_norm,
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.grad_clip_norm,
                    )
                self.optimizer.step()

            loss_val = float(loss.detach().item())
            if math.isfinite(loss_val):
                total_loss += loss_val * batch_size
                total_samples += batch_size
            num_batches += 1

        elapsed = time.perf_counter() - start_time
        avg_loss = (total_loss / total_samples) if total_samples > 0 else float("nan")
        ctc_infeasible_ratio = (
            float(ctc_infeasible_samples) / float(total_seen_samples)
            if total_seen_samples > 0
            else 0.0
        )
        return {
            "epoch": float(epoch),
            "train_loss": avg_loss,
            "lr": self.current_lr(),
            "train_time_sec": round(elapsed, 4),
            "train_samples": float(total_samples),
            "train_batches": float(num_batches),
            "train_ctc_infeasible_samples": int(ctc_infeasible_samples),
            "train_ctc_infeasible_ratio": ctc_infeasible_ratio,
        }

    def evaluate(
        self,
        data_loader: Any,
        *,
        decode_strategy: str | None = None,
        beam_width: int = 5,
        return_predictions: bool = False,
    ) -> dict[str, Any]:
        """Evaluate the model on ``data_loader`` using CTC decoding + CER/WER metrics."""
        self.model.eval()
        start_time = time.perf_counter()

        strategy = (decode_strategy or self.decode_strategy).lower()
        if strategy not in ("greedy", "beam_search", "beam"):
            raise ValueError(
                f"Unsupported decode_strategy {strategy!r}. Expected 'greedy' or 'beam_search'."
            )

        total_loss = 0.0
        total_samples = 0
        eval_ctc_samples = 0
        eval_ctc_infeasible_samples = 0
        all_predictions: list[str] = []
        all_references: list[str] = []
        detailed_records: list[dict[str, str]] = []

        with torch.no_grad():
            for batch in data_loader:
                images = batch["images"].to(self.device, non_blocking=True)
                image_widths = batch.get("image_widths")
                batch_size = int(images.shape[0])
                if batch_size == 0:
                    continue

                with _autocast_context(self.device.type, self.use_amp):
                    log_probs = self._forward_model(images, image_widths=image_widths)  # (T, B, C)

                max_time_steps = int(log_probs.shape[0])
                input_lengths = self._compute_input_lengths(image_widths, max_time_steps)

                if "targets" in batch and "target_lengths" in batch:
                    targets = batch["targets"].to(
                        self.device,
                        non_blocking=True,
                        dtype=torch.long,
                    )
                    target_lengths = batch["target_lengths"].to(
                        self.device,
                        non_blocking=True,
                        dtype=torch.long,
                    )
                    target_sequences = _split_batch_target_sequences(targets, target_lengths)
                    eval_ctc_infeasible_samples += count_ctc_infeasible_samples(
                        input_lengths,
                        target_sequences,
                    )
                    eval_ctc_samples += batch_size
                    loss = self.criterion(
                        log_probs.float(),
                        targets,
                        input_lengths,
                        target_lengths,
                    )
                    loss_val = float(loss.detach().item())
                    if math.isfinite(loss_val):
                        total_loss += loss_val * batch_size
                        total_samples += batch_size

                log_probs_cpu = log_probs.detach().float().cpu()
                lengths_cpu = input_lengths.detach().cpu().tolist()

                if strategy == "greedy":
                    preds = ctc_greedy_decode(
                        log_probs_cpu,
                        self.vocab,
                        input_lengths=lengths_cpu,
                        time_major=True,
                    )
                else:
                    preds = ctc_beam_search_decode(
                        log_probs_cpu,
                        self.vocab,
                        input_lengths=lengths_cpu,
                        beam_width=beam_width,
                        time_major=True,
                    )

                refs = [str(t) for t in batch["texts"]]
                all_predictions.extend(preds)
                all_references.extend(refs)

                if return_predictions:
                    receipt_ids = batch.get("receipt_ids", [""] * batch_size)
                    image_paths = batch.get("image_paths", [""] * batch_size)
                    for pred, ref, rid, img_path in zip(preds, refs, receipt_ids, image_paths):
                        detailed_records.append(
                            {
                                "image_path": str(img_path),
                                "receipt_id": str(rid),
                                "reference": ref,
                                "prediction": pred,
                            }
                        )

        metrics = evaluate_predictions(
            all_predictions,
            all_references,
            unicode_normalization=self.unicode_normalization,
        )
        elapsed = time.perf_counter() - start_time
        avg_loss = (total_loss / total_samples) if total_samples > 0 else float("nan")
        eval_ctc_infeasible_ratio = (
            float(eval_ctc_infeasible_samples) / float(eval_ctc_samples)
            if eval_ctc_samples > 0
            else 0.0
        )

        result: dict[str, Any] = {
            "loss": avg_loss,
            **metrics,
            "ctc_infeasible_samples": int(eval_ctc_infeasible_samples),
            "ctc_infeasible_ratio": eval_ctc_infeasible_ratio,
            "eval_time_sec": round(elapsed, 4),
            "decode_strategy": strategy,
        }
        if return_predictions:
            result["predictions"] = detailed_records
        return result

    def resume(self, checkpoint_path: str | Path) -> int:
        """Restore training state from ``checkpoint_path`` and return ``start_epoch``."""
        loader = (
            self.checkpoint_manager
            if self.checkpoint_manager is not None
            else CheckpointManager(Path(checkpoint_path).parent)
        )
        ckpt = loader.load_checkpoint(checkpoint_path, map_location=self.device)
        restored = restore_checkpoint_state(
            ckpt,
            self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler if self.use_amp else None,
        )
        self.best_metric = restored["best_metric"]
        self.best_val_cer = restored["best_val_cer"]
        self.best_val_wer = restored["best_val_wer"]
        self.best_epoch = restored["best_epoch"]
        self.epochs_without_improvement = restored["epochs_without_improvement"]
        return int(restored["epoch"]) + 1

    def fit(
        self,
        train_loader: Any,
        val_loader: Any | None = None,
        *,
        epochs: int | None = None,
        resume_from: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run the full training loop with validation, checkpointing, early stopping, and logging."""
        total_epochs = int(epochs) if epochs is not None else self.epochs
        start_epoch = 1

        if resume_from is not None:
            resume_str = str(resume_from)
            if resume_str == "latest":
                if self.checkpoint_manager is not None and self.checkpoint_manager.has_latest():
                    start_epoch = self.resume(self.checkpoint_manager.latest_path)
            else:
                start_epoch = self.resume(resume_from)

        fit_start = time.perf_counter()
        history: list[dict[str, Any]] = []
        stopped_early = False

        for epoch in range(start_epoch, total_epochs + 1):
            epoch_start = time.perf_counter()
            train_stats = self.train_one_epoch(train_loader, epoch=epoch)

            epoch_metrics: dict[str, Any] = {
                "train_loss": train_stats["train_loss"],
                "lr": train_stats["lr"],
                "train_time_sec": train_stats["train_time_sec"],
                "train_ctc_infeasible_samples": int(train_stats["train_ctc_infeasible_samples"]),
                "train_ctc_infeasible_ratio": float(train_stats["train_ctc_infeasible_ratio"]),
            }

            if val_loader is not None:
                val_stats = self.evaluate(val_loader)
                epoch_metrics.update(
                    {
                        "val_loss": val_stats["loss"],
                        "val_cer": val_stats["cer"],
                        "val_wer": val_stats["wer"],
                        "val_exact_match": val_stats["exact_match"],
                        "val_ctc_infeasible_samples": int(val_stats["ctc_infeasible_samples"]),
                        "val_ctc_infeasible_ratio": float(val_stats["ctc_infeasible_ratio"]),
                        "val_time_sec": val_stats["eval_time_sec"],
                    }
                )
                monitor_value = float(val_stats["cer"])
            else:
                monitor_value = float(train_stats["train_loss"])

            if self.scheduler is not None:
                self.scheduler.step()

            epoch_metrics["epoch_time_sec"] = round(time.perf_counter() - epoch_start, 4)

            is_best = (
                self.checkpoint_manager.is_better(monitor_value, self.best_metric)
                if self.checkpoint_manager is not None
                else (self.best_metric is None or monitor_value < self.best_metric)
            )
            if is_best:
                self.best_metric = monitor_value
                self.best_epoch = epoch
                self.epochs_without_improvement = 0
                if val_loader is not None:
                    self.best_val_cer = float(epoch_metrics["val_cer"])
                    self.best_val_wer = float(epoch_metrics["val_wer"])
            else:
                self.epochs_without_improvement += 1

            epoch_metrics["is_best"] = is_best

            if self.logger is not None:
                logged = self.logger.log_epoch(epoch, epoch_metrics)
                history.append(logged)
            else:
                history.append({"epoch": epoch, **epoch_metrics})

            if self.checkpoint_manager is not None:
                state = build_checkpoint_state(
                    epoch=epoch,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    scaler=self.scaler if self.use_amp else None,
                    best_metric=self.best_metric,
                    best_val_cer=self.best_val_cer,
                    best_val_wer=self.best_val_wer,
                    best_epoch=self.best_epoch,
                    epochs_without_improvement=self.epochs_without_improvement,
                    metrics=epoch_metrics,
                    config=self.cfg,
                    vocab_size=len(self.vocab),
                )
                self.checkpoint_manager.save_checkpoint(
                    state,
                    epoch=epoch,
                    is_best=is_best,
                )

            if (
                self.early_stopping_patience > 0
                and self.epochs_without_improvement >= self.early_stopping_patience
            ):
                stopped_early = True
                break

        total_time = time.perf_counter() - fit_start
        param_counts = count_parameters(self.model)

        if self.logger is not None:
            self.logger.save_run_summary(
                model_params=param_counts,
                total_training_time_sec=total_time,
                best_epoch=self.best_epoch,
                best_val_cer=self.best_val_cer,
                best_val_wer=self.best_val_wer,
                config=self.cfg,
                extra={
                    "stopped_early": stopped_early,
                    "device": str(self.device),
                    "amp_enabled": self.use_amp,
                    "vocab_size": len(self.vocab),
                },
            )

        return {
            "history": history,
            "best_epoch": self.best_epoch,
            "best_metric": self.best_metric,
            "best_val_cer": self.best_val_cer,
            "best_val_wer": self.best_val_wer,
            "stopped_early": stopped_early,
            "total_training_time_sec": round(total_time, 4),
            "model_params": param_counts,
        }
