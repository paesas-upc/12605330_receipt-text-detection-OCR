#!/usr/bin/env python3
"""Zero-dependency local browser reviewer for auto-labeled receipt line crops.

Step B of the personal receipt fine-tuning workflow:
- Uses only Python standard library modules (``http.server``, ``json``, ``pathlib``,
  ``threading``, ``webbrowser``) — no external dependencies required.
- Displays a single-page HTML/JS app with progress bar & counts
  (reviewed/total/approved/skipped), zoomed strip image, UTF-8 text box supporting
  German characters (ä ö ü Ä Ö Ü ß €), and keyboard shortcuts:
  - ``Enter``: Approve & Next
  - ``Escape`` (or Skip button): Skip / Discard junk box
  - ``Prev`` button (or ``Alt+Left``): Go back to previous crop
- Immediately persists every action to both ``<crop>.txt`` and
  ``draft_manifest.json`` (``status='approved'`` or ``status='skipped'``) via atomic
  file replacement so review progress is never lost.
"""

from __future__ import annotations

import argparse
import copy
import json
import mimetypes
import os
import re
import sys
import threading
import unicodedata
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

MANIFEST_FILENAME = "draft_manifest.json"
SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
VALID_STATUSES: frozenset[str] = frozenset({"pending", "approved", "skipped"})
_CROP_INDEX_SUFFIX_RE = re.compile(r"^(?P<receipt_id>.+)_\d{3,}$")


def _normalize_text(text: Any) -> str:
    """Normalize text to single-line Unicode NFC UTF-8."""
    normalized = unicodedata.normalize("NFC", str(text))
    return " ".join(normalized.splitlines()).strip()


def _infer_receipt_id(crop_filename: str) -> str:
    stem = Path(crop_filename).stem
    match = _CROP_INDEX_SUFFIX_RE.match(stem)
    if match:
        return match.group("receipt_id")
    return stem


def _atomic_write_text(path: Path, content: str) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


class ReviewStore:
    """Thread-safe persistent store managing ``draft_manifest.json`` and ``<crop>.txt``."""

    def __init__(
        self,
        crops_dir: Path | str,
        manifest_name: str = MANIFEST_FILENAME,
    ) -> None:
        self.crops_dir = Path(crops_dir)
        self.manifest_path = self.crops_dir / manifest_name
        self.records: list[dict[str, Any]] = []
        self._lock = threading.RLock()

    def load(self) -> list[dict[str, Any]]:
        """Load records from ``draft_manifest.json``, or bootstrap from crop image files."""
        with self._lock:
            if not self.crops_dir.exists():
                raise FileNotFoundError(f"Crops directory not found: {self.crops_dir}")
            if not self.crops_dir.is_dir():
                raise NotADirectoryError(f"Crops path is not a directory: {self.crops_dir}")

            if self.manifest_path.is_file():
                raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("records"), list):
                    raw_records = raw["records"]
                elif isinstance(raw, list):
                    raw_records = raw
                else:
                    raise ValueError(
                        f"Expected a JSON list of records in {self.manifest_path}."
                    )
                self.records = [self._canonicalize_record(item) for item in raw_records]
            else:
                self.records = self._bootstrap_from_directory()
                self._save_manifest()

            return self.get_records()

    def _canonicalize_record(self, item: dict[str, Any]) -> dict[str, Any]:
        crop_file = str(item.get("crop_file", "")).strip()
        receipt_id = str(item.get("receipt_id") or _infer_receipt_id(crop_file))
        draft_text = _normalize_text(item.get("draft_text", ""))

        if "text" in item and item["text"] is not None:
            text = _normalize_text(item["text"])
        else:
            txt_path = self._txt_path_for(crop_file)
            if txt_path.is_file():
                text = _normalize_text(txt_path.read_text(encoding="utf-8"))
            else:
                text = draft_text

        status = str(item.get("status", "pending")).strip().lower()
        if status not in VALID_STATUSES:
            status = "pending"

        confidence_raw = item.get("confidence", 0.0)
        try:
            confidence = float(confidence_raw)
        except (TypeError, ValueError):
            confidence = 0.0

        box = item.get("box")
        return {
            "crop_file": crop_file,
            "receipt_id": receipt_id,
            "draft_text": draft_text,
            "text": text,
            "confidence": confidence,
            "box": copy.deepcopy(box) if box is not None else None,
            "status": status,
        }

    def _bootstrap_from_directory(self) -> list[dict[str, Any]]:
        image_files = [
            path
            for path in sorted(self.crops_dir.iterdir(), key=lambda p: p.name.lower())
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ]
        records: list[dict[str, Any]] = []
        for img_path in image_files:
            txt_path = img_path.with_suffix(".txt")
            draft_text = (
                _normalize_text(txt_path.read_text(encoding="utf-8"))
                if txt_path.is_file()
                else ""
            )
            records.append(
                {
                    "crop_file": img_path.name,
                    "receipt_id": _infer_receipt_id(img_path.name),
                    "draft_text": draft_text,
                    "text": draft_text,
                    "confidence": 1.0,
                    "box": None,
                    "status": "pending",
                }
            )
        return records

    def _txt_path_for(self, crop_file: str) -> Path:
        safe_name = Path(crop_file).name
        return self.crops_dir / Path(safe_name).with_suffix(".txt").name

    def _save_manifest(self) -> None:
        payload = json.dumps(self.records, ensure_ascii=False, indent=2) + "\n"
        _atomic_write_text(self.manifest_path, payload)

    def _validate_index(self, index: int) -> int:
        idx = int(index)
        if idx < 0 or idx >= len(self.records):
            raise IndexError(
                f"Record index {idx} out of range for {len(self.records)} records."
            )
        return idx

    def get_records(self) -> list[dict[str, Any]]:
        """Return a deep copy of all review records."""
        with self._lock:
            return copy.deepcopy(self.records)

    def get_record(self, index: int) -> dict[str, Any]:
        """Return a copy of the record at ``index``."""
        with self._lock:
            idx = self._validate_index(index)
            return copy.deepcopy(self.records[idx])

    def approve(self, index: int, text: str) -> dict[str, Any]:
        """Approve record ``index`` with ``text`` and persist immediately."""
        with self._lock:
            idx = self._validate_index(index)
            cleaned = _normalize_text(text)
            record = self.records[idx]
            record["text"] = cleaned
            record["status"] = "approved"
            _atomic_write_text(self._txt_path_for(record["crop_file"]), cleaned)
            self._save_manifest()
            return copy.deepcopy(record)

    def skip(self, index: int) -> dict[str, Any]:
        """Mark record ``index`` as skipped/discarded and persist immediately."""
        with self._lock:
            idx = self._validate_index(index)
            record = self.records[idx]
            record["text"] = ""
            record["status"] = "skipped"
            _atomic_write_text(self._txt_path_for(record["crop_file"]), "")
            self._save_manifest()
            return copy.deepcopy(record)

    def get_summary(self) -> dict[str, int]:
        """Return aggregate review counts (total, reviewed, pending, approved, skipped)."""
        with self._lock:
            total = len(self.records)
            approved = sum(1 for r in self.records if r.get("status") == "approved")
            skipped = sum(1 for r in self.records if r.get("status") == "skipped")
            reviewed = approved + skipped
            pending = total - reviewed
            return {
                "total": total,
                "reviewed": reviewed,
                "pending": pending,
                "approved": approved,
                "skipped": skipped,
            }

    def get_next_index(self, start_after: int = -1) -> int | None:
        """Return the next ``pending`` record index after ``start_after`` (wrapping around).

        Returns ``None`` when no pending records remain.
        """
        with self._lock:
            n = len(self.records)
            if n == 0:
                return None

            start = max(-1, min(n - 1, int(start_after)))
            for idx in range(start + 1, n):
                if self.records[idx].get("status") == "pending":
                    return idx
            for idx in range(0, start + 1):
                if self.records[idx].get("status") == "pending":
                    return idx
            return None

    def get_image_path(self, crop_file: str) -> Path:
        """Resolve ``crop_file`` safely inside ``crops_dir`` (preventing path traversal)."""
        base = self.crops_dir.resolve()
        candidate = (base / Path(crop_file).name).resolve()
        if candidate.parent != base or not candidate.is_file():
            raise FileNotFoundError(f"Crop image not found: {crop_file}")
        return candidate


REVIEW_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>FairShare Receipt Label Reviewer</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-alt: #0b1220;
    --border: #334155;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --approve: #22c55e;
    --approve-hover: #16a34a;
    --skip: #ef4444;
    --skip-hover: #dc2626;
    --pending: #f59e0b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 20px 16px 40px;
  }
  .container {
    width: 100%;
    max-width: 980px;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
  }
  h1 {
    margin: 0;
    font-size: 1.35rem;
    letter-spacing: 0.01em;
  }
  .subtitle {
    color: var(--muted);
    font-size: 0.9rem;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px;
  }
  .stats-row {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 10px;
    font-size: 0.95rem;
  }
  .stat-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    background: var(--panel-alt);
    border: 1px solid var(--border);
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
  .dot.approved { background: var(--approve); }
  .dot.skipped { background: var(--skip); }
  .dot.pending { background: var(--pending); }
  .progress-track {
    width: 100%;
    height: 12px;
    border-radius: 999px;
    background: var(--panel-alt);
    overflow: hidden;
    border: 1px solid var(--border);
  }
  .progress-fill {
    height: 100%;
    width: 0%;
    background: linear-gradient(90deg, var(--accent), var(--approve));
    transition: width 160ms ease;
  }
  .meta-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 12px;
    font-size: 0.9rem;
    color: var(--muted);
  }
  .badge {
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    text-transform: uppercase;
  }
  .badge.pending { background: rgba(245, 158, 11, 0.18); color: #fbbf24; }
  .badge.approved { background: rgba(34, 197, 94, 0.18); color: #4ade80; }
  .badge.skipped { background: rgba(239, 68, 68, 0.18); color: #f87171; }
  .zoom-controls {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.85rem;
  }
  .image-stage {
    background: #020617;
    border: 1px solid var(--border);
    border-radius: 10px;
    min-height: 170px;
    max-height: 360px;
    overflow: auto;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 18px;
    margin-bottom: 16px;
  }
  #crop-img {
    display: block;
    image-rendering: auto;
    border-radius: 4px;
    box-shadow: 0 6px 24px rgba(0, 0, 0, 0.55);
    max-width: none;
    transform-origin: center center;
  }
  .input-label {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 6px;
    font-size: 0.9rem;
    color: var(--muted);
  }
  #text-input {
    width: 100%;
    padding: 14px 16px;
    font-size: 1.35rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    background: var(--panel-alt);
    color: var(--text);
    border: 2px solid var(--accent);
    border-radius: 10px;
    outline: none;
  }
  #text-input:focus {
    box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.28);
  }
  .char-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 10px;
    align-items: center;
  }
  .char-bar span {
    color: var(--muted);
    font-size: 0.82rem;
    margin-right: 4px;
  }
  .char-btn {
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 0.95rem;
    cursor: pointer;
  }
  .char-btn:hover { border-color: var(--accent); color: var(--accent); }
  .actions {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 16px;
    align-items: center;
  }
  button.btn {
    border: none;
    border-radius: 8px;
    padding: 10px 18px;
    font-size: 0.98rem;
    font-weight: 600;
    cursor: pointer;
    color: #fff;
  }
  button.btn-approve { background: var(--approve); color: #052e16; }
  button.btn-approve:hover { background: var(--approve-hover); color: #fff; }
  button.btn-skip { background: var(--skip); }
  button.btn-skip:hover { background: var(--skip-hover); }
  button.btn-nav {
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
  }
  button.btn-nav:hover { border-color: var(--accent); }
  .spacer { flex: 1; }
  .shortcuts {
    color: var(--muted);
    font-size: 0.84rem;
    margin-top: 12px;
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
  }
  kbd {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1px 6px;
    font-size: 0.82rem;
    color: var(--text);
  }
  .toast {
    min-height: 22px;
    font-size: 0.88rem;
    color: #4ade80;
    margin-top: 8px;
  }
  .banner {
    display: none;
    background: rgba(34, 197, 94, 0.14);
    border: 1px solid var(--approve);
    border-radius: 10px;
    padding: 14px 16px;
    color: #bbf7d0;
    line-height: 1.45;
  }
  .banner.visible { display: block; }
  .empty-state {
    text-align: center;
    padding: 40px 20px;
    color: var(--muted);
  }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>FairShare Receipt Label Reviewer</h1>
      <div class="subtitle">Instant UTF-8 persistence to <code>&lt;crop&gt;.txt</code> and <code>draft_manifest.json</code></div>
    </div>
    <div id="progress-pct" class="subtitle">0% reviewed</div>
  </header>

  <section class="card">
    <div class="stats-row">
      <div class="stat-pill">Reviewed: <strong id="stat-reviewed">0</strong> / <strong id="stat-total">0</strong></div>
      <div class="stat-pill"><span class="dot approved"></span>Approved: <strong id="stat-approved">0</strong></div>
      <div class="stat-pill"><span class="dot skipped"></span>Skipped: <strong id="stat-skipped">0</strong></div>
      <div class="stat-pill"><span class="dot pending"></span>Pending: <strong id="stat-pending">0</strong></div>
    </div>
    <div class="progress-track"><div id="progress-fill" class="progress-fill"></div></div>
  </section>

  <div id="done-banner" class="banner">
    <strong>All crops reviewed!</strong> Every edit has already been saved to
    <code>draft_manifest.json</code> and individual <code>.txt</code> files.
    You can still click <strong>Prev</strong> to double-check any crop, or close this tab
    and upload your reviewed crops to Google Drive for fine-tuning.
  </div>

  <main id="reviewer-card" class="card">
    <div class="meta-bar">
      <div>
        Item <strong id="item-pos">0 / 0</strong> &middot;
        Receipt: <strong id="item-receipt">-</strong> &middot;
        File: <code id="item-file">-</code> &middot;
        Conf: <strong id="item-conf">-</strong>
      </div>
      <div class="zoom-controls">
        <span id="item-status" class="badge pending">pending</span>
        <label for="zoom-slider">Zoom <span id="zoom-val">2.5x</span></label>
        <input id="zoom-slider" type="range" min="1" max="4.5" step="0.25" value="2.5" />
      </div>
    </div>

    <div class="image-stage">
      <img id="crop-img" alt="Receipt line crop" />
    </div>

    <div class="input-label">
      <label for="text-input">Ground-truth transcription (UTF-8)</label>
      <span id="draft-hint"></span>
    </div>
    <input id="text-input" type="text" autocomplete="off" spellcheck="false" placeholder="Type exact line text..." />

    <div class="char-bar">
      <span>Quick insert:</span>
      <button type="button" class="char-btn" data-char="ä">ä</button>
      <button type="button" class="char-btn" data-char="ö">ö</button>
      <button type="button" class="char-btn" data-char="ü">ü</button>
      <button type="button" class="char-btn" data-char="Ä">Ä</button>
      <button type="button" class="char-btn" data-char="Ö">Ö</button>
      <button type="button" class="char-btn" data-char="Ü">Ü</button>
      <button type="button" class="char-btn" data-char="ß">ß</button>
      <button type="button" class="char-btn" data-char="€">€</button>
    </div>

    <div class="actions">
      <button type="button" id="btn-prev" class="btn btn-nav">&larr; Prev</button>
      <button type="button" id="btn-skip" class="btn btn-skip">Skip / Discard (Esc)</button>
      <button type="button" id="btn-approve" class="btn btn-approve">Approve &amp; Next (Enter)</button>
      <div class="spacer"></div>
      <button type="button" id="btn-next-pending" class="btn btn-nav">Next Pending &rarr;</button>
    </div>

    <div id="toast" class="toast"></div>
    <div class="shortcuts">
      <span><kbd>Enter</kbd> Approve &amp; Next</span>
      <span><kbd>Esc</kbd> Skip / Discard junk box</span>
      <span><kbd>Alt</kbd>+<kbd>&larr;</kbd> Prev</span>
    </div>
  </main>

  <div id="empty-state" class="card empty-state" style="display:none;">
    No cropped receipt images found in this directory.
  </div>
</div>

<script>
(function() {
  let records = [];
  let summary = { total: 0, reviewed: 0, pending: 0, approved: 0, skipped: 0 };
  let currentIndex = 0;
  let busy = false;
  let zoom = 2.5;

  const elReviewed = document.getElementById("stat-reviewed");
  const elTotal = document.getElementById("stat-total");
  const elApproved = document.getElementById("stat-approved");
  const elSkipped = document.getElementById("stat-skipped");
  const elPending = document.getElementById("stat-pending");
  const elPct = document.getElementById("progress-pct");
  const elFill = document.getElementById("progress-fill");
  const elBanner = document.getElementById("done-banner");
  const elCard = document.getElementById("reviewer-card");
  const elEmpty = document.getElementById("empty-state");
  const elPos = document.getElementById("item-pos");
  const elReceipt = document.getElementById("item-receipt");
  const elFile = document.getElementById("item-file");
  const elConf = document.getElementById("item-conf");
  const elStatus = document.getElementById("item-status");
  const elImg = document.getElementById("crop-img");
  const elInput = document.getElementById("text-input");
  const elDraftHint = document.getElementById("draft-hint");
  const elToast = document.getElementById("toast");
  const elZoom = document.getElementById("zoom-slider");
  const elZoomVal = document.getElementById("zoom-val");

  function updateSummaryUI() {
    elReviewed.textContent = summary.reviewed;
    elTotal.textContent = summary.total;
    elApproved.textContent = summary.approved;
    elSkipped.textContent = summary.skipped;
    elPending.textContent = summary.pending;
    const pct = summary.total > 0 ? Math.round((summary.reviewed / summary.total) * 100) : 0;
    elPct.textContent = pct + "% reviewed";
    elFill.style.width = pct + "%";
    if (summary.total > 0 && summary.pending === 0) {
      elBanner.classList.add("visible");
    } else {
      elBanner.classList.remove("visible");
    }
  }

  function applyZoom() {
    elZoomVal.textContent = zoom.toFixed(2).replace(/\\.00$/, "") + "x";
    if (elImg.naturalWidth > 0 && elImg.naturalHeight > 0) {
      elImg.style.width = Math.round(elImg.naturalWidth * zoom) + "px";
      elImg.style.height = Math.round(elImg.naturalHeight * zoom) + "px";
    }
  }

  elImg.addEventListener("load", applyZoom);
  elZoom.addEventListener("input", () => {
    zoom = parseFloat(elZoom.value) || 2.5;
    applyZoom();
  });

  function renderCurrent() {
    if (!records.length) {
      elCard.style.display = "none";
      elEmpty.style.display = "block";
      return;
    }
    elCard.style.display = "block";
    elEmpty.style.display = "none";

    if (currentIndex < 0) currentIndex = 0;
    if (currentIndex >= records.length) currentIndex = records.length - 1;

    const rec = records[currentIndex];
    elPos.textContent = (currentIndex + 1) + " / " + records.length;
    elReceipt.textContent = rec.receipt_id || "-";
    elFile.textContent = rec.crop_file || "-";
    elConf.textContent = typeof rec.confidence === "number" ? rec.confidence.toFixed(2) : "-";
    elStatus.textContent = rec.status;
    elStatus.className = "badge " + rec.status;

    elImg.style.width = "";
    elImg.style.height = "";
    elImg.src = "/images/" + encodeURIComponent(rec.crop_file) + "?t=" + Date.now();

    const prefill = rec.text ? rec.text : (rec.draft_text || "");
    elInput.value = prefill;
    elDraftHint.textContent = rec.draft_text ? ("Draft: " + rec.draft_text) : "Draft: (empty)";
    elInput.focus();
    elInput.select();
  }

  async function loadInitialState() {
    const resp = await fetch("/api/state");
    const data = await resp.json();
    records = data.records || [];
    summary = data.summary || summary;
    currentIndex = (data.next_index !== null && data.next_index !== undefined) ? data.next_index : 0;
    updateSummaryUI();
    renderCurrent();
  }

  async function approveCurrent() {
    if (busy || !records.length) return;
    busy = true;
    try {
      const idx = currentIndex;
      const text = elInput.value;
      const resp = await fetch("/api/approve", {
        method: "POST",
        headers: { "Content-Type": "application/json; charset=utf-8" },
        body: JSON.stringify({ index: idx, text: text })
      });
      if (!resp.ok) throw new Error("Save failed (" + resp.status + ")");
      const data = await resp.json();
      records[idx] = data.record;
      summary = data.summary;
      updateSummaryUI();
      elToast.textContent = "Approved & saved: " + data.record.crop_file.replace(/\\.[^.]+$/, ".txt");
      if (data.next_index !== null && data.next_index !== undefined) {
        currentIndex = data.next_index;
      } else if (idx + 1 < records.length) {
        currentIndex = idx + 1;
      }
      renderCurrent();
    } catch (err) {
      elToast.textContent = "Error: " + err.message;
    } finally {
      busy = false;
    }
  }

  async function skipCurrent() {
    if (busy || !records.length) return;
    busy = true;
    try {
      const idx = currentIndex;
      const resp = await fetch("/api/skip", {
        method: "POST",
        headers: { "Content-Type": "application/json; charset=utf-8" },
        body: JSON.stringify({ index: idx })
      });
      if (!resp.ok) throw new Error("Skip failed (" + resp.status + ")");
      const data = await resp.json();
      records[idx] = data.record;
      summary = data.summary;
      updateSummaryUI();
      elToast.textContent = "Skipped & saved: " + data.record.crop_file;
      if (data.next_index !== null && data.next_index !== undefined) {
        currentIndex = data.next_index;
      } else if (idx + 1 < records.length) {
        currentIndex = idx + 1;
      }
      renderCurrent();
    } catch (err) {
      elToast.textContent = "Error: " + err.message;
    } finally {
      busy = false;
    }
  }

  function goPrev() {
    if (!records.length) return;
    if (currentIndex > 0) {
      currentIndex -= 1;
      renderCurrent();
    }
  }

  function goNextPending() {
    if (!records.length) return;
    for (let i = currentIndex + 1; i < records.length; i++) {
      if (records[i].status === "pending") {
        currentIndex = i;
        renderCurrent();
        return;
      }
    }
    for (let i = 0; i <= currentIndex; i++) {
      if (records[i].status === "pending") {
        currentIndex = i;
        renderCurrent();
        return;
      }
    }
    elToast.textContent = "No pending crops remaining.";
  }

  document.getElementById("btn-approve").addEventListener("click", approveCurrent);
  document.getElementById("btn-skip").addEventListener("click", skipCurrent);
  document.getElementById("btn-prev").addEventListener("click", goPrev);
  document.getElementById("btn-next-pending").addEventListener("click", goNextPending);

  document.querySelectorAll(".char-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const ch = btn.getAttribute("data-char") || "";
      const start = elInput.selectionStart ?? elInput.value.length;
      const end = elInput.selectionEnd ?? elInput.value.length;
      elInput.value = elInput.value.slice(0, start) + ch + elInput.value.slice(end);
      elInput.focus();
      elInput.setSelectionRange(start + ch.length, start + ch.length);
    });
  });

  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey && !ev.ctrlKey && !ev.metaKey) {
      ev.preventDefault();
      approveCurrent();
    } else if (ev.key === "Escape") {
      ev.preventDefault();
      skipCurrent();
    } else if (ev.altKey && ev.key === "ArrowLeft") {
      ev.preventDefault();
      goPrev();
    }
  });

  loadInitialState();
})();
</script>
</body>
</html>
"""


class ReviewHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying a reference to the active :class:`ReviewStore`."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        store: ReviewStore,
        *,
        quiet: bool = False,
    ) -> None:
        self.store = store
        self.quiet = quiet
        super().__init__(server_address, ReviewRequestHandler)


class ReviewRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the single-page reviewer UI, crop images, and JSON API."""

    server: ReviewHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        if not getattr(self.server, "quiet", False):
            super().log_message(format, *args)

    def _send_bytes(
        self,
        body: bytes,
        *,
        status: int = HTTPStatus.OK,
        content_type: str = "application/octet-stream",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: Any, *, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(
            body,
            status=status,
            content_type="application/json; charset=utf-8",
        )

    def _read_json_body(self) -> dict[str, Any]:
        content_length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(content_length) if content_length > 0 else b"{}"
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("Request body must be a JSON object.")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            self._send_bytes(
                REVIEW_HTML.encode("utf-8"),
                content_type="text/html; charset=utf-8",
            )
            return

        if path == "/api/state":
            store = self.server.store
            self._send_json(
                {
                    "summary": store.get_summary(),
                    "next_index": store.get_next_index(),
                    "records": store.get_records(),
                }
            )
            return

        if path.startswith("/api/item/"):
            raw_idx = path[len("/api/item/") :]
            try:
                idx = int(raw_idx)
                record = self.server.store.get_record(idx)
            except (ValueError, IndexError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json(
                {
                    "index": idx,
                    "record": record,
                    "summary": self.server.store.get_summary(),
                }
            )
            return

        if path.startswith("/images/"):
            crop_name = urllib.parse.unquote(path[len("/images/") :])
            try:
                img_path = self.server.store.get_image_path(crop_name)
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                return
            mime_type, _ = mimetypes.guess_type(img_path.name)
            self._send_bytes(
                img_path.read_bytes(),
                content_type=mime_type or "image/jpeg",
            )
            return

        self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
        except (ValueError, UnicodeDecodeError) as exc:
            self._send_json({"error": f"Invalid JSON body: {exc}"}, status=HTTPStatus.BAD_REQUEST)
            return

        store = self.server.store
        if path == "/api/approve":
            if "index" not in body:
                self._send_json({"error": "Missing 'index' field."}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                idx = int(body["index"])
                text = str(body.get("text", ""))
                record = store.approve(idx, text)
            except (ValueError, IndexError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(
                {
                    "record": record,
                    "summary": store.get_summary(),
                    "next_index": store.get_next_index(start_after=idx),
                }
            )
            return

        if path == "/api/skip":
            if "index" not in body:
                self._send_json({"error": "Missing 'index' field."}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                idx = int(body["index"])
                record = store.skip(idx)
            except (ValueError, IndexError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(
                {
                    "record": record,
                    "summary": store.get_summary(),
                    "next_index": store.get_next_index(start_after=idx),
                }
            )
            return

        self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)


def create_review_server(
    crops_dir: Path | str,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    quiet: bool = False,
) -> ReviewHTTPServer:
    """Load :class:`ReviewStore` for ``crops_dir`` and return a configured HTTP server."""
    store = ReviewStore(crops_dir)
    store.load()
    return ReviewHTTPServer((host, int(port)), store, quiet=quiet)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the local browser label reviewer."""
    parser = argparse.ArgumentParser(
        description=(
            "Launch a zero-dependency local browser UI to review and correct "
            "auto-labeled receipt crops with instant persistence."
        ),
    )
    parser.add_argument(
        "--crops-dir",
        type=Path,
        required=True,
        help="Directory containing cropped .jpg/.txt files and draft_manifest.json.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host interface to bind (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="TCP port to listen on (default: 8000).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the reviewer URL in the default browser.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    try:
        server = create_review_server(
            args.crops_dir,
            host=args.host,
            port=args.port,
        )
    except (FileNotFoundError, NotADirectoryError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    host, actual_port = server.server_address[:2]
    url = f"http://{host}:{actual_port}/"
    summary = server.store.get_summary()
    print(
        f"Reviewing {summary['total']} crops in {args.crops_dir} "
        f"(reviewed={summary['reviewed']}, pending={summary['pending']})."
    )
    print(f"Open {url} in your browser. Press Ctrl+C to stop.")

    if not args.no_browser:
        threading.Timer(0.25, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping label reviewer (all edits are already saved).")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
