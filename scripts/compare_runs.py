#!/usr/bin/env python3
"""Compare FairShare receipt OCR training/evaluation runs and extract top-K CER errors."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

# Allow running directly as `python3 scripts/compare_runs.py` without PYTHONPATH=.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.evaluation.metrics import edit_distance, normalize_eval_text  # noqa: E402

try:
    import yaml  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - PyYAML is in requirements.txt
    yaml = None  # type: ignore[assignment]


KORIE_PUBLISHED_BASELINES: list[dict[str, Any]] = [
    {
        "run_name": "KORIE PaddleOCR (published)*",
        "model_head": "PaddleOCR",
        "split_mode": "official (crop-level)",
        "params_total": None,
        "train_time_sec": None,
        "best_val_cer": None,
        "best_val_wer": None,
        "test_cer": 0.1584,
        "test_wer": 0.2673,
        "test_exact_match": None,
        "is_published_baseline": True,
    },
    {
        "run_name": "KORIE Attention-BiGRU (published)*",
        "model_head": "Attention-BiGRU",
        "split_mode": "official (crop-level)",
        "params_total": None,
        "train_time_sec": None,
        "best_val_cer": None,
        "best_val_wer": None,
        "test_cer": 0.2269,
        "test_wer": 0.4447,
        "test_exact_match": None,
        "is_published_baseline": True,
    },
]

KORIE_COMPARABILITY_FOOTNOTE = (
    "*Comparability note: Published KORIE OCR baselines (PaddleOCR: 15.84% CER / 26.73% WER; "
    "Attention-BiGRU: 22.69% CER / 44.47% WER) were evaluated on the official crop-level split, "
    "which shares receipts across train/val/test. Runs evaluated under `receipt_disjoint` splits "
    "enforce zero receipt-ID overlap across splits and are therefore harder and not directly "
    "comparable; use `--split-mode official` for an apples-to-apples split comparison."
)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for comparing OCR experiment runs."""
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate FairShare OCR run_summary.json, metrics.csv/json, and eval_*.json "
            "artifacts into a Markdown comparison table, JSON summary, and top-K CER error list."
        ),
    )
    parser.add_argument(
        "--runs",
        type=Path,
        nargs="+",
        default=None,
        help="One or more run directories to compare.",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Parent directory whose subdirectories are discovered as run directories.",
    )
    parser.add_argument(
        "--eval-file",
        type=str,
        default="eval_*.json",
        help="Glob pattern for evaluation JSON files inside each run dir (default: eval_*.json).",
    )
    parser.add_argument(
        "--include-korie-baselines",
        action="store_true",
        help=(
            "Append published KORIE baselines (PaddleOCR 15.84%% CER / 26.73%% WER, "
            "Attention-BiGRU 22.69%% CER / 44.47%% WER) with an explicit comparability footnote."
        ),
    )
    parser.add_argument(
        "--top-errors",
        type=int,
        default=10,
        help="Number of highest-CER prediction errors to extract per run (default: 10; 0 disables).",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Optional path to write the Markdown comparison report.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write the structured JSON comparison summary.",
    )
    return parser


def _is_run_dir(path: Path, eval_pattern: str = "eval_*.json") -> bool:
    """Return True if ``path`` looks like an experiment run directory."""
    if not path.is_dir():
        return False
    direct_markers = (
        path / "run_summary.json",
        path / "logs" / "run_summary.json",
        path / "metrics.json",
        path / "logs" / "metrics.json",
        path / "metrics.csv",
        path / "logs" / "metrics.csv",
        path / "config.yaml",
    )
    if any(marker.is_file() for marker in direct_markers):
        return True
    return any(path.rglob(eval_pattern))


def discover_run_dirs(
    runs: list[Path] | None = None,
    runs_dir: Path | None = None,
    eval_pattern: str = "eval_*.json",
) -> list[Path]:
    """Resolve and deduplicate run directories from ``--runs`` and/or ``--runs-dir``."""
    discovered: list[Path] = []
    seen: set[Path] = set()

    if runs:
        for run_path in runs:
            resolved = run_path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                discovered.append(run_path)

    if runs_dir is not None:
        if not runs_dir.is_dir():
            raise FileNotFoundError(f"Runs parent directory not found: {runs_dir}")
        for child in sorted(runs_dir.iterdir(), key=lambda p: p.name):
            if _is_run_dir(child, eval_pattern=eval_pattern):
                resolved = child.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    discovered.append(child)

    return discovered


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_yaml_config(run_dir: Path) -> dict[str, Any]:
    cfg_path = run_dir / "config.yaml"
    if not cfg_path.is_file() or yaml is None:
        return {}
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _find_first_existing(candidates: list[Path]) -> Path | None:
    for path in candidates:
        if path.is_file():
            return path
    return None


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def _to_int(value: Any) -> int | None:
    val = _to_float(value)
    if val is None:
        return None
    return int(round(val))


def _load_metrics_history(run_dir: Path) -> list[dict[str, Any]]:
    """Load epoch history from ``metrics.json`` or ``metrics.csv`` (under ``logs/`` or root)."""
    json_path = _find_first_existing([run_dir / "logs" / "metrics.json", run_dir / "metrics.json"])
    if json_path is not None:
        payload = _load_json(json_path)
        if isinstance(payload, list):
            return [dict(item) for item in payload if isinstance(item, dict)]

    csv_path = _find_first_existing([run_dir / "logs" / "metrics.csv", run_dir / "metrics.csv"])
    if csv_path is not None:
        rows: list[dict[str, Any]] = []
        with csv_path.open("r", encoding="utf-8") as handle:
            for raw in csv.DictReader(handle):
                parsed: dict[str, Any] = {}
                for key, val in raw.items():
                    if key is None:
                        continue
                    num = _to_float(val)
                    parsed[key] = num if num is not None else val
                rows.append(parsed)
        return rows

    return []


def _infer_best_from_history(
    history: list[dict[str, Any]],
) -> tuple[int | None, float | None, float | None, float | None]:
    """Infer ``(best_epoch, best_val_cer, best_val_wer, total_time_sec)`` from epoch history."""
    best_epoch: int | None = None
    best_cer: float | None = None
    best_wer: float | None = None
    total_time = 0.0
    has_time = False

    for row in history:
        epoch_time = _to_float(row.get("epoch_time_sec"))
        if epoch_time is None:
            epoch_time = _to_float(row.get("train_time_sec"))
        if epoch_time is not None:
            total_time += epoch_time
            has_time = True

        val_cer = _to_float(row.get("val_cer"))
        if val_cer is not None:
            if best_cer is None or val_cer < best_cer:
                best_cer = val_cer
                best_epoch = _to_int(row.get("epoch"))
                best_wer = _to_float(row.get("val_wer"))

    return best_epoch, best_cer, best_wer, (round(total_time, 4) if has_time else None)


def _sample_cer(prediction: str, reference: str) -> tuple[float, int, int]:
    """Compute normalized per-sample CER, edit count, and reference character length."""
    norm_pred = normalize_eval_text(prediction)
    norm_ref = normalize_eval_text(reference)
    edits = edit_distance(norm_pred, norm_ref)
    ref_len = len(norm_ref)
    if ref_len > 0:
        cer = edits / ref_len
    else:
        cer = 0.0 if edits == 0 else 1.0
    return cer, edits, ref_len


def extract_top_errors(
    prediction_files: list[Path],
    run_dir: Path,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Extract the top-K highest-CER prediction errors from saved prediction JSON files.

    When multiple prediction files exist (e.g. val + test, greedy + beam_search),
    prefers the primary test-split prediction file to avoid duplicate samples.
    """
    if top_k <= 0 or not prediction_files:
        return []

    def _file_priority(path: Path) -> tuple[int, int, int, str]:
        rel = str(path.relative_to(run_dir)).lower()
        is_test = 0 if "test" in path.name.lower() else 1
        is_top_level = 0 if path.parent == run_dir else 1
        is_greedy = 0 if "greedy" in rel else (1 if "beam" in rel else 2)
        return (is_test, is_top_level, is_greedy, rel)

    selected_file = sorted(prediction_files, key=_file_priority)[0]
    payload = _load_json(selected_file)
    if isinstance(payload, dict) and isinstance(payload.get("predictions"), list):
        records = payload["predictions"]
    elif isinstance(payload, list):
        records = payload
    else:
        return []

    rel_source = str(selected_file.relative_to(run_dir))
    errors: list[dict[str, Any]] = []
    for item in records:
        if not isinstance(item, dict):
            continue
        if "reference" not in item or "prediction" not in item:
            continue
        ref = str(item.get("reference", ""))
        pred = str(item.get("prediction", ""))
        cer, char_edits, ref_len = _sample_cer(pred, ref)
        if cer <= 0.0:
            continue
        errors.append(
            {
                "cer": round(cer, 6),
                "char_edits": char_edits,
                "ref_len": ref_len,
                "receipt_id": str(item.get("receipt_id", "")),
                "image_path": str(item.get("image_path", "")),
                "reference": ref,
                "prediction": pred,
                "source_file": rel_source,
            }
        )

    errors.sort(key=lambda e: (-float(e["cer"]), -int(e["char_edits"]), e["receipt_id"], e["reference"]))
    return errors[:top_k]


def _collect_eval_files(run_dir: Path, eval_pattern: str) -> tuple[list[Path], list[Path]]:
    """Discover evaluation metric JSONs and prediction JSONs under ``run_dir``."""
    matched_set: set[Path] = set()
    for path in run_dir.rglob(eval_pattern):
        if path.is_file():
            matched_set.add(path)

    metrics_files: list[Path] = []
    prediction_files: list[Path] = []
    for path in sorted(matched_set):
        try:
            payload = _load_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and ("cer" in payload or "wer" in payload):
            metrics_files.append(path)
        elif isinstance(payload, list):
            if any(
                isinstance(item, dict) and "reference" in item and "prediction" in item
                for item in payload
            ):
                prediction_files.append(path)
        elif isinstance(payload, dict) and isinstance(payload.get("predictions"), list):
            prediction_files.append(path)

    return metrics_files, prediction_files


def load_run_record(
    run_dir: Path,
    *,
    eval_pattern: str = "eval_*.json",
    top_errors: int = 10,
) -> dict[str, Any]:
    """Load summary metrics, config metadata, eval results, and top errors for one run."""
    run_summary_path = _find_first_existing(
        [run_dir / "logs" / "run_summary.json", run_dir / "run_summary.json"]
    )
    run_summary: dict[str, Any] = {}
    if run_summary_path is not None:
        loaded = _load_json(run_summary_path)
        if isinstance(loaded, dict):
            run_summary = loaded

    cfg = run_summary.get("config")
    if not isinstance(cfg, dict):
        cfg = _load_yaml_config(run_dir)

    model_cfg = cfg.get("model", {}) if isinstance(cfg.get("model"), dict) else {}
    data_cfg = cfg.get("data", {}) if isinstance(cfg.get("data"), dict) else {}

    model_head = model_cfg.get("sequence_head")
    backbone = model_cfg.get("backbone")
    split_mode = data_cfg.get("split_mode")

    raw_params = run_summary.get("model_params")
    params_total: int | None = None
    params_trainable: int | None = None
    if isinstance(raw_params, dict):
        params_total = _to_int(raw_params.get("total"))
        params_trainable = _to_int(raw_params.get("trainable"))
    elif raw_params is not None:
        params_total = _to_int(raw_params)

    history = _load_metrics_history(run_dir)
    hist_best_epoch, hist_best_cer, hist_best_wer, hist_total_time = _infer_best_from_history(history)

    train_time_sec = _to_float(run_summary.get("total_training_time_sec"))
    if train_time_sec is None:
        train_time_sec = hist_total_time

    best_epoch = _to_int(run_summary.get("best_epoch"))
    if best_epoch is None:
        best_epoch = hist_best_epoch

    best_val_cer = _to_float(run_summary.get("best_val_cer"))
    if best_val_cer is None:
        best_val_cer = hist_best_cer

    best_val_wer = _to_float(run_summary.get("best_val_wer"))
    if best_val_wer is None:
        best_val_wer = hist_best_wer

    epochs_completed = _to_int(run_summary.get("epochs_completed"))
    if epochs_completed is None and history:
        epochs_completed = len(history)

    metrics_files, prediction_files = _collect_eval_files(run_dir, eval_pattern=eval_pattern)
    eval_results: dict[str, dict[str, Any]] = {}
    test_candidates: list[tuple[tuple[int, int, str], dict[str, Any]]] = []
    val_candidates: list[tuple[tuple[int, int, str], dict[str, Any]]] = []

    for mpath in metrics_files:
        payload = _load_json(mpath)
        if not isinstance(payload, dict):
            continue
        rel_key = str(mpath.relative_to(run_dir))
        eval_results[rel_key] = payload

        split_name = str(payload.get("split", "")).lower()
        if not split_name:
            fname = mpath.name.lower()
            if "test" in fname:
                split_name = "test"
            elif "val" in fname:
                split_name = "val"

        strategy = str(payload.get("decode_strategy", "")).lower()
        priority = (
            0 if mpath.parent == run_dir else 1,
            0 if strategy == "greedy" else (1 if strategy in ("beam_search", "beam") else 2),
            rel_key,
        )
        if split_name == "test":
            test_candidates.append((priority, payload))
        elif split_name == "val":
            val_candidates.append((priority, payload))

    primary_test: dict[str, Any] = {}
    if test_candidates:
        test_candidates.sort(key=lambda item: item[0])
        primary_test = test_candidates[0][1]

    if (best_val_cer is None or best_val_wer is None) and val_candidates:
        val_candidates.sort(key=lambda item: item[0])
        primary_val = val_candidates[0][1]
        if best_val_cer is None:
            best_val_cer = _to_float(primary_val.get("cer"))
        if best_val_wer is None:
            best_val_wer = _to_float(primary_val.get("wer"))

    top_error_list = extract_top_errors(prediction_files, run_dir=run_dir, top_k=top_errors)

    return {
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "model_head": str(model_head) if model_head is not None else None,
        "backbone": str(backbone) if backbone is not None else None,
        "split_mode": str(split_mode) if split_mode is not None else None,
        "params_total": params_total,
        "params_trainable": params_trainable,
        "train_time_sec": train_time_sec,
        "epochs_completed": epochs_completed,
        "best_epoch": best_epoch,
        "best_val_cer": best_val_cer,
        "best_val_wer": best_val_wer,
        "test_cer": _to_float(primary_test.get("cer")),
        "test_wer": _to_float(primary_test.get("wer")),
        "test_exact_match": _to_float(primary_test.get("exact_match")),
        "test_decode_strategy": primary_test.get("decode_strategy"),
        "eval_results": eval_results,
        "top_errors": top_error_list,
    }


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 100.0:.2f}%"


def _fmt_params(value: int | None) -> str:
    if value is None:
        return "—"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return str(value)


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    total_sec = int(round(seconds))
    hours, rem = divmod(total_sec, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {mins:02d}m {secs:02d}s"
    return f"{mins}m {secs:02d}s"


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def build_markdown_report(
    run_records: list[dict[str, Any]],
    *,
    include_korie_baselines: bool = False,
    top_errors: int = 10,
) -> str:
    """Format run comparison results (and optional baselines + top errors) as Markdown."""
    lines: list[str] = [
        "# FairShare OCR Experiment Comparison",
        "",
        "| Run | Model Head | Split Mode | Params | Train Time | Best Val CER | Best Val WER | Test CER | Test WER | Exact Match |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    all_rows: list[dict[str, Any]] = list(run_records)
    if include_korie_baselines:
        all_rows.extend(KORIE_PUBLISHED_BASELINES)

    for row in all_rows:
        lines.append(
            "| {run} | {head} | {split} | {params} | {time} | {val_cer} | {val_wer} | {test_cer} | {test_wer} | {em} |".format(
                run=_md_escape(str(row.get("run_name") or "—")),
                head=_md_escape(str(row.get("model_head") or "—")),
                split=_md_escape(str(row.get("split_mode") or "—")),
                params=_fmt_params(row.get("params_total")),
                time=_fmt_duration(row.get("train_time_sec")),
                val_cer=_fmt_pct(row.get("best_val_cer")),
                val_wer=_fmt_pct(row.get("best_val_wer")),
                test_cer=_fmt_pct(row.get("test_cer")),
                test_wer=_fmt_pct(row.get("test_wer")),
                em=_fmt_pct(row.get("test_exact_match")),
            )
        )

    if include_korie_baselines:
        lines.extend(["", KORIE_COMPARABILITY_FOOTNOTE])

    if top_errors > 0 and any(r.get("top_errors") for r in run_records):
        lines.extend(["", f"## Top-{top_errors} Worst-CER Prediction Errors"])
        for run in run_records:
            errs = run.get("top_errors") or []
            if not errs:
                continue
            lines.extend(
                [
                    "",
                    f"### {run['run_name']}",
                    "",
                    "| # | CER | Receipt ID | Reference | Prediction |",
                    "| ---: | ---: | --- | --- | --- |",
                ]
            )
            for idx, err in enumerate(errs[:top_errors], start=1):
                lines.append(
                    "| {idx} | {cer} | {rid} | `{ref}` | `{pred}` |".format(
                        idx=idx,
                        cer=_fmt_pct(err.get("cer")),
                        rid=_md_escape(str(err.get("receipt_id") or "—")),
                        ref=_md_escape(str(err.get("reference", ""))),
                        pred=_md_escape(str(err.get("prediction", ""))),
                    )
                )

    return "\n".join(lines) + "\n"


def compare_runs(
    run_dirs: list[Path],
    *,
    eval_pattern: str = "eval_*.json",
    include_korie_baselines: bool = False,
    top_errors: int = 10,
) -> tuple[dict[str, Any], str]:
    """Compare ``run_dirs`` and return ``(json_payload, markdown_report)``."""
    records = [
        load_run_record(rdir, eval_pattern=eval_pattern, top_errors=top_errors)
        for rdir in run_dirs
    ]
    payload: dict[str, Any] = {
        "runs": records,
    }
    if include_korie_baselines:
        payload["korie_baselines"] = [dict(b) for b in KORIE_PUBLISHED_BASELINES]
        payload["comparability_footnote"] = KORIE_COMPARABILITY_FOOTNOTE

    markdown = build_markdown_report(
        records,
        include_korie_baselines=include_korie_baselines,
        top_errors=top_errors,
    )
    return payload, markdown


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for comparing FairShare OCR runs."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.runs and args.runs_dir is None:
        parser.error("Provide at least one run via --runs or a parent directory via --runs-dir.")

    run_dirs = discover_run_dirs(
        runs=args.runs,
        runs_dir=args.runs_dir,
        eval_pattern=args.eval_file,
    )
    if not run_dirs:
        print("ERROR: No run directories found to compare.", file=sys.stderr)
        return 1

    missing = [str(p) for p in run_dirs if not p.is_dir()]
    if missing:
        print(f"ERROR: Run directory does not exist: {', '.join(missing)}", file=sys.stderr)
        return 1

    payload, markdown = compare_runs(
        run_dirs,
        eval_pattern=args.eval_file,
        include_korie_baselines=bool(args.include_korie_baselines),
        top_errors=int(args.top_errors),
    )

    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown, encoding="utf-8")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print(markdown, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
