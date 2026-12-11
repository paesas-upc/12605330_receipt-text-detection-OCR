"""Qwen2.5-3B-Instruct structured receipt parser with 4-bit quantization and fallback."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Sequence

from src.parsing.base import ReceiptParser
from src.parsing.rule_based import RuleBasedReceiptParser
from src.parsing.schema import ParsedReceipt


DEFAULT_QWEN_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")

_SYSTEM_PROMPT = (
    "You are an accurate receipt information extraction assistant supporting "
    "both Korean and European/English receipts. "
    "Given noisy OCR lines from a receipt, extract a single JSON object with "
    "the exact schema:\n"
    "{\n"
    '  "merchant_name": string or null,\n'
    '  "transaction_date": "YYYY-MM-DD" or null,\n'
    '  "transaction_time": "HH:MM" or "HH:MM:SS" or null,\n'
    '  "subtotal": number or null,\n'
    '  "total_tax": number or null,\n'
    '  "total": number or null,\n'
    '  "items": [\n'
    "    {\n"
    '      "name": string,\n'
    '      "quantity": number or null,\n'
    '      "unit": string or null,\n'
    '      "unit_price": number or null,\n'
    '      "total_price": number or null\n'
    "    }\n"
    "  ]\n"
    "}\n"
    "Rules:\n"
    "- Use numbers (no currency symbols or commas) for prices and quantities.\n"
    "- Use null when a field is missing or uncertain.\n"
    "- Return ONLY valid JSON with no extra explanation."
)


def build_extraction_prompt(lines: Sequence[str]) -> list[dict[str, str]]:
    """Build chat-format prompt messages for structured receipt extraction."""
    cleaned_lines = [str(line).strip() for line in lines if str(line).strip()]
    ocr_block = "\n".join(cleaned_lines)
    user_content = (
        "Extract the structured receipt JSON from the following OCR lines:\n\n"
        f"{ocr_block}"
    )
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _try_parse_json_object(candidate: str) -> dict[str, Any] | None:
    """Try to parse ``candidate`` as a JSON dict, with minor trailing-comma repair."""
    text = candidate.strip()
    if not text:
        return None
    for attempt in (text, _TRAILING_COMMA_RE.sub(r"\1", text)):
        try:
            parsed = json.loads(attempt)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _extract_balanced_braces(text: str) -> list[str]:
    """Return top-level balanced ``{ ... }`` substrings while respecting JSON strings."""
    candidates: list[str] = []
    depth = 0
    start_idx: int | None = None
    in_string = False
    escape = False

    for idx, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start_idx = idx
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start_idx is not None:
                    candidates.append(text[start_idx : idx + 1])
                    start_idx = None

    return candidates


def extract_json_from_response(text: str) -> dict[str, Any]:
    """Extract a JSON object from an LLM response, handling fences and noisy text.

    Raises:
        ValueError: If no valid JSON object can be extracted from ``text``.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty LLM response; expected a JSON object.")

    # 1. Direct JSON object.
    parsed = _try_parse_json_object(text)
    if parsed is not None:
        return parsed

    # 2. Markdown code fences (```json ... ``` or ``` ... ```).
    for match in _FENCED_JSON_RE.finditer(text):
        fenced = match.group(1)
        parsed = _try_parse_json_object(fenced)
        if parsed is not None:
            return parsed
        for block in _extract_balanced_braces(fenced):
            parsed = _try_parse_json_object(block)
            if parsed is not None:
                return parsed

    # 3. Balanced brace scan over noisy surrounding text.
    for block in _extract_balanced_braces(text):
        parsed = _try_parse_json_object(block)
        if parsed is not None:
            return parsed

    raise ValueError("Could not extract a valid JSON object from LLM response.")


class QwenReceiptParser(ReceiptParser):
    """Structured receipt parser powered by Qwen2.5-3B-Instruct (optional 4-bit).

    Designed for free Colab T4 GPUs with ``load_in_4bit=True`` via
    ``transformers`` + ``bitsandbytes``, while supporting an injectable
    ``generate_fn`` for fast, dependency-free CPU unit testing.
    """

    name: str = "qwen"

    def __init__(
        self,
        model_id: str = DEFAULT_QWEN_MODEL_ID,
        *,
        load_in_4bit: bool = True,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        device_map: str = "auto",
        generate_fn: Callable[[list[dict[str, str]]], str] | None = None,
        fallback_parser: ReceiptParser | None = None,
    ) -> None:
        self.model_id = model_id
        self.load_in_4bit = load_in_4bit
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.device_map = device_map
        self.generate_fn = generate_fn
        self.fallback_parser: ReceiptParser = fallback_parser or RuleBasedReceiptParser()
        self._tokenizer: Any = None
        self._model: Any = None

    def _load_model(self) -> None:
        """Lazily load tokenizer and Qwen model (with optional 4-bit quantization)."""
        if self._model is not None and self._tokenizer is not None:
            return

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "QwenReceiptParser requires 'torch' and 'transformers'. "
                "Install with: pip install torch transformers accelerate bitsandbytes"
            ) from exc

        model_kwargs: dict[str, Any] = {"device_map": self.device_map}
        if self.load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:
                raise ImportError(
                    "4-bit quantization requires 'transformers' and 'bitsandbytes'. "
                    "Install with: pip install bitsandbytes accelerate"
                ) from exc

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        else:
            model_kwargs["torch_dtype"] = (
                torch.float16 if torch.cuda.is_available() else torch.float32
            )

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id, **model_kwargs
        )
        self._model.eval()

    def _generate(self, messages: list[dict[str, str]]) -> str:
        """Generate a raw text response for chat ``messages``."""
        if self.generate_fn is not None:
            return self.generate_fn(messages)

        self._load_model()
        import torch

        prompt_text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer(prompt_text, return_tensors="pt")
        model_device = getattr(self._model, "device", None)
        if model_device is not None:
            inputs = {k: v.to(model_device) for k, v in inputs.items()}

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0.0,
        }
        if self.temperature > 0.0:
            gen_kwargs["temperature"] = self.temperature

        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **gen_kwargs)

        prompt_len = inputs["input_ids"].shape[-1]
        generated_ids = output_ids[0][prompt_len:]
        return str(
            self._tokenizer.decode(generated_ids, skip_special_tokens=True)
        )

    def parse(
        self,
        lines: Sequence[str],
        *,
        raw_text: str | None = None,
    ) -> ParsedReceipt:
        normalized_lines = self._normalize_lines(lines, raw_text=raw_text)
        if not normalized_lines:
            return ParsedReceipt(raw_lines=[], parser_name=self.name)

        messages = build_extraction_prompt(normalized_lines)
        try:
            response_text = self._generate(messages)
            payload = extract_json_from_response(response_text)
            receipt = ParsedReceipt.from_dict(payload)
            receipt.raw_lines = normalized_lines
            receipt.parser_name = self.name
            return receipt
        except (ValueError, TypeError, json.JSONDecodeError):
            fallback = self.fallback_parser.parse(normalized_lines)
            fallback.raw_lines = normalized_lines
            fallback.parser_name = f"{self.name}_fallback"
            return fallback
