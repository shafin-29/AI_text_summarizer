"""OpenRouter client, chunking (map-reduce) and model-fallback logic."""
from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)

from prompts import LENGTHS, build_chunk_messages, build_messages

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Last-resort list used only if OpenRouter's model catalogue cannot be fetched.
# "openrouter/free" is OpenRouter's own router that picks any available free model.
FREE_MODELS: List[str] = ["openrouter/free"]
MODELS_URL = OPENROUTER_BASE_URL + "/models"
MAX_MODELS_TRIED = 6

MIN_WORDS = 30                 # below this, summarizing makes no sense
MAX_SINGLE_PASS_WORDS = 6000   # above this, use map-reduce
CHUNK_WORDS = 4000             # target words per chunk
REQUEST_TIMEOUT = 90.0         # seconds per API call

ProgressCallback = Callable[[int, int, str], None]


class SummarizerError(Exception):
    """Base class for friendly, user-presentable errors."""


class MissingAPIKeyError(SummarizerError):
    """No OpenRouter API key was provided."""


class InvalidAPIKeyError(SummarizerError):
    """OpenRouter rejected the API key."""


class EmptyInputError(SummarizerError):
    """The input text is empty."""


class TextTooShortError(SummarizerError):
    """The input text is too short to summarize."""


class AllModelsFailedError(SummarizerError):
    """Every candidate model failed."""

    def __init__(self, message: str, rate_limited: bool = False) -> None:
        super().__init__(message)
        self.rate_limited = rate_limited


@dataclass
class SummaryResult:
    """Container for a finished summary and its statistics."""

    summary: str
    model_used: str
    elapsed_seconds: float
    original_words: int
    summary_words: int
    chunks: int
    length: str
    tone: str
    output_format: str

    @property
    def compression_pct(self) -> float:
        """Percentage by which the text was shortened."""
        if self.original_words == 0:
            return 0.0
        return max(0.0, (1 - self.summary_words / self.original_words) * 100)


def word_count(text: str) -> int:
    """Count whitespace-separated words."""
    return len(text.split())


def get_client(api_key: str) -> OpenAI:
    """Create an OpenAI SDK client pointed at OpenRouter."""
    return OpenAI(
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        timeout=REQUEST_TIMEOUT,
        max_retries=0,  # we do our own model-level fallback
        default_headers={"X-Title": "AI Text Summarizer"},
    )


def fetch_free_models(limit: int = 12) -> List[str]:
    """Fetch currently available free text models from OpenRouter (public endpoint).

    Returns ids ending in ``:free`` (largest context first), followed by the
    ``openrouter/free`` router as a last resort. Falls back to :data:`FREE_MODELS`.
    """
    try:
        req = urllib.request.Request(MODELS_URL, headers={"User-Agent": "ai-text-summarizer"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.load(resp).get("data", [])
        free = []
        for m in data:
            mid = m.get("id", "")
            arch = m.get("architecture") or {}
            if (
                mid.endswith(":free")
                and "text" in (arch.get("input_modalities") or ["text"])
                and "text" in (arch.get("output_modalities") or ["text"])
            ):
                free.append((m.get("context_length") or 0, mid))
        ids = [mid for _, mid in sorted(free, reverse=True)][:limit]
        return (ids + ["openrouter/free"]) if ids else list(FREE_MODELS)
    except Exception:  # noqa: BLE001 - offline / blocked: use the static fallback
        return list(FREE_MODELS)


def chunk_text(text: str, chunk_words: int = CHUNK_WORDS) -> List[str]:
    """Split text into chunks of roughly ``chunk_words`` words on paragraph boundaries."""
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0
    for para in [p.strip() for p in text.split("\n") if p.strip()]:
        words = para.split()
        # A single paragraph larger than a chunk: hard-split it by words.
        if len(words) > chunk_words:
            if current:
                chunks.append("\n".join(current))
                current, current_len = [], 0
            for i in range(0, len(words), chunk_words):
                chunks.append(" ".join(words[i : i + chunk_words]))
            continue
        if current_len + len(words) > chunk_words and current:
            chunks.append("\n".join(current))
            current, current_len = [], 0
        current.append(para)
        current_len += len(words)
    if current:
        chunks.append("\n".join(current))
    return chunks


def _call_with_fallback(
    client: OpenAI,
    models: Sequence[str],
    messages: List[dict],
    max_tokens: int,
) -> Tuple[str, str]:
    """Try each model in order; return ``(content, model_used)``.

    Raises:
        InvalidAPIKeyError: key rejected (no point trying other models).
        AllModelsFailedError: every model failed.
    """
    errors: List[str] = []
    rate_limited_count = 0
    for model in models:
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens + 2000,  # headroom: some free models 'think' first
                temperature=0.3,
            )
            content = (resp.choices[0].message.content or "").strip() if resp.choices else ""
            if not content:
                errors.append(f"{model}: empty response")
                continue
            return content, model
        except AuthenticationError as exc:
            raise InvalidAPIKeyError("OpenRouter rejected the API key.") from exc
        except RateLimitError:
            rate_limited_count += 1
            errors.append(f"{model}: rate limited")
        except APITimeoutError:
            errors.append(f"{model}: timed out")
        except APIConnectionError:
            errors.append(f"{model}: connection error")
        except APIStatusError as exc:
            reason = str(getattr(exc, "message", "") or "")[:110]
            errors.append(f"{model}: HTTP {exc.status_code} {reason}".strip())
        except Exception as exc:  # noqa: BLE001 - never crash the UI on a model quirk
            errors.append(f"{model}: {type(exc).__name__}")
        time.sleep(0.5)
    raise AllModelsFailedError(
        "All models failed -> " + "; ".join(errors),
        rate_limited=rate_limited_count == len(models),
    )


def summarize(
    text: str,
    *,
    api_key: Optional[str],
    models: Sequence[str],
    length: str = "Medium",
    tone: str = "Neutral",
    output_format: str = "Paragraph",
    client: Optional[OpenAI] = None,
    progress_cb: Optional[ProgressCallback] = None,
) -> SummaryResult:
    """Summarize ``text``, using map-reduce when it is very long.

    Args:
        text: Source text.
        api_key: OpenRouter key (ignored if ``client`` is given).
        models: Ordered candidate model ids (first = preferred).
        length: "Short", "Medium" or "Detailed".
        tone: Tone key from ``prompts.TONES``.
        output_format: Format key from ``prompts.FORMATS``.
        client: Optional pre-built client (e.g. cached by Streamlit).
        progress_cb: Optional ``(done, total, message)`` progress callback.

    Returns:
        A :class:`SummaryResult`.
    """
    text = (text or "").strip()
    if not text:
        raise EmptyInputError("Please paste or upload some text first.")
    n_words = word_count(text)
    if n_words < MIN_WORDS:
        raise TextTooShortError(
            f"The text is only {n_words} words - please provide at least {MIN_WORDS}."
        )
    if client is None:
        api_key = (api_key or os.getenv("OPENROUTER_API_KEY", "")).strip()
        if not api_key:
            raise MissingAPIKeyError("No OpenRouter API key found.")
        client = get_client(api_key)

    start = time.perf_counter()
    notify = progress_cb or (lambda d, t, m: None)
    chunk_count = 1
    is_combined = False
    working = text

    if n_words > MAX_SINGLE_PASS_WORDS:
        # MAP: summarize each chunk. Repeat REDUCE-style until the digest fits in one pass.
        while word_count(working) > MAX_SINGLE_PASS_WORDS:
            parts = chunk_text(working)
            total = len(parts) + 1
            chunk_count = max(chunk_count, len(parts)) if not is_combined else chunk_count
            partials: List[str] = []
            for i, part in enumerate(parts, 1):
                notify(i - 1, total, f"Summarizing section {i} of {len(parts)}...")
                partial, _ = _call_with_fallback(
                    client, models, build_chunk_messages(part, i, len(parts)), 500
                )
                partials.append(partial)
            working = "\n\n".join(partials)
            is_combined = True
        notify(total - 1, total, "Combining section summaries...")
    else:
        notify(0, 1, "Generating summary...")

    summary, model_used = _call_with_fallback(
        client,
        models,
        build_messages(working, length, tone, output_format, is_combined=is_combined),
        int(LENGTHS[length]["max_tokens"]),
    )
    notify(1, 1, "Done")
    return SummaryResult(
        summary=summary,
        model_used=model_used,
        elapsed_seconds=time.perf_counter() - start,
        original_words=n_words,
        summary_words=word_count(summary),
        chunks=chunk_count if is_combined else 1,
        length=length,
        tone=tone,
        output_format=output_format,
    )