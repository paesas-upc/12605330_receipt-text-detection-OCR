"""Character-level vocabulary for Korean and receipt OCR (CTC-compatible)."""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

BLANK_TOKEN = "<blank>"
UNK_TOKEN = "<unk>"
BLANK_ID = 0
UNK_ID = 1


def normalize_text(text: str, form: str | None = "NFC") -> str:
    """Apply Unicode normalization (NFC by default) without Jamo decomposition."""
    if not form:
        return text
    return unicodedata.normalize(form, text)


class CharVocab:
    """Direct character-level vocabulary for Korean/receipt OCR with CTC blank & UNK.

    Korean Hangul syllables are kept as composed NFC characters (no Jamo splitting).
    Token index 0 is reserved for ``<blank>`` (CTC blank) and index 1 for ``<unk>``.
    """

    def __init__(
        self,
        tokens: Sequence[str] | None = None,
        *,
        blank_token: str = BLANK_TOKEN,
        unk_token: str = UNK_TOKEN,
        unicode_normalization: str | None = "NFC",
    ) -> None:
        self.blank_token: str = blank_token
        self.unk_token: str = unk_token
        self.blank_id: int = BLANK_ID
        self.unk_id: int = UNK_ID
        self.unicode_normalization: str | None = unicode_normalization

        itos: list[str] = [self.blank_token, self.unk_token]
        seen: set[str] = {self.blank_token, self.unk_token}

        if tokens is not None:
            for tok in tokens:
                if tok in seen:
                    continue
                norm_tok = normalize_text(tok, self.unicode_normalization)
                if norm_tok in seen:
                    continue
                itos.append(norm_tok)
                seen.add(norm_tok)

        self.itos: list[str] = itos
        self.stoi: dict[str, int] = {tok: idx for idx, tok in enumerate(self.itos)}

    @classmethod
    def from_texts(
        cls,
        texts: Iterable[str],
        min_freq: int = 1,
        *,
        unicode_normalization: str | None = "NFC",
    ) -> CharVocab:
        """Build a deterministic character vocabulary from an iterable of texts."""
        if min_freq < 1:
            raise ValueError(f"min_freq must be >= 1, got {min_freq}")

        counter: Counter[str] = Counter()
        for text in texts:
            if not text:
                continue
            norm = normalize_text(text, unicode_normalization)
            counter.update(norm)

        kept_chars = sorted(
            ch
            for ch, freq in counter.items()
            if freq >= min_freq and ch not in (BLANK_TOKEN, UNK_TOKEN)
        )
        return cls(
            tokens=kept_chars,
            unicode_normalization=unicode_normalization,
        )

    def normalize(self, text: str) -> str:
        """Normalize input text using this vocabulary's Unicode normalization form."""
        return normalize_text(text, self.unicode_normalization)

    def encode(self, text: str) -> list[int]:
        """Encode a string into character token IDs (unknown characters map to unk_id)."""
        norm = self.normalize(text)
        return [self.stoi.get(ch, self.unk_id) for ch in norm]

    def decode(
        self,
        ids: Iterable[int],
        collapse_ctc: bool = False,
        *,
        skip_blank: bool | None = None,
        ignore_unk: bool = False,
    ) -> str:
        """Decode a sequence of token IDs back into a string.

        When ``collapse_ctc=True``, consecutive duplicate IDs are collapsed first
        and ``blank_id`` tokens are removed (standard greedy CTC decoding).
        """
        remove_blank = collapse_ctc if skip_blank is None else skip_blank
        chars: list[str] = []
        prev_id: int | None = None

        for raw_id in ids:
            idx = int(raw_id)
            if collapse_ctc:
                if idx == prev_id:
                    continue
                prev_id = idx
            if remove_blank and idx == self.blank_id:
                continue
            if idx == self.unk_id and ignore_unk:
                continue
            if 0 <= idx < len(self.itos):
                chars.append(self.itos[idx])
            elif not ignore_unk:
                chars.append(self.unk_token)

        return "".join(chars)

    def compute_oov_stats(self, texts: Iterable[str]) -> dict[str, Any]:
        """Compute character-level and sample-level OOV statistics on ``texts``."""
        total_samples = 0
        oov_samples = 0
        total_chars = 0
        oov_chars = 0
        oov_unique: set[str] = set()

        for text in texts:
            total_samples += 1
            norm = self.normalize(text)
            sample_has_oov = False
            for ch in norm:
                total_chars += 1
                if ch not in self.stoi:
                    oov_chars += 1
                    oov_unique.add(ch)
                    sample_has_oov = True
            if sample_has_oov:
                oov_samples += 1

        char_oov_rate = (oov_chars / total_chars) if total_chars > 0 else 0.0
        sample_oov_rate = (oov_samples / total_samples) if total_samples > 0 else 0.0
        return {
            "total_samples": total_samples,
            "oov_samples": oov_samples,
            "sample_oov_rate": sample_oov_rate,
            "total_chars": total_chars,
            "oov_chars": oov_chars,
            "char_oov_rate": char_oov_rate,
            "unique_oov_chars": len(oov_unique),
        }

    def save(self, path: str | Path) -> Path:
        """Save vocabulary to a UTF-8 JSON file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "blank_token": self.blank_token,
            "unk_token": self.unk_token,
            "blank_id": self.blank_id,
            "unk_id": self.unk_id,
            "unicode_normalization": self.unicode_normalization,
            "tokens": self.itos,
        }
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> CharVocab:
        """Load vocabulary from a JSON file created by :meth:`save`."""
        in_path = Path(path)
        payload = json.loads(in_path.read_text(encoding="utf-8"))
        tokens = payload["tokens"]
        blank_token = payload.get("blank_token", BLANK_TOKEN)
        unk_token = payload.get("unk_token", UNK_TOKEN)
        unicode_normalization = payload.get("unicode_normalization", "NFC")

        if len(tokens) < 2 or tokens[BLANK_ID] != blank_token or tokens[UNK_ID] != unk_token:
            raise ValueError(
                f"Invalid vocab JSON at {in_path}: expected tokens[0]=={blank_token!r} "
                f"and tokens[1]=={unk_token!r}."
            )

        return cls(
            tokens=tokens[2:],
            blank_token=blank_token,
            unk_token=unk_token,
            unicode_normalization=unicode_normalization,
        )

    def __len__(self) -> int:
        return len(self.itos)

    def __contains__(self, token: object) -> bool:
        if not isinstance(token, str):
            return False
        if token in (self.blank_token, self.unk_token):
            return True
        return self.normalize(token) in self.stoi

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CharVocab):
            return NotImplemented
        return (
            self.itos == other.itos
            and self.blank_token == other.blank_token
            and self.unk_token == other.unk_token
            and self.unicode_normalization == other.unicode_normalization
        )

    def __repr__(self) -> str:
        return (
            f"CharVocab(size={len(self)}, blank_id={self.blank_id}, "
            f"unk_id={self.unk_id}, unicode_normalization={self.unicode_normalization!r})"
        )
