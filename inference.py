"""OpenAI inference, Langfuse tracing, response parsing, and cost accounting."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import threading
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path

import tiktoken
from dotenv import load_dotenv

from tsrbench import (
    PROJECT_ROOT,
    chart_path_for_task,
    load_chart_jpeg,
    prepare_multimodal_input,
    prepare_numerical_input,
    prepare_visual_input,
)

load_dotenv(PROJECT_ROOT / ".env", override=False)

MODELS = {
    "gpt-6-luna": "GPT-6 Luna",
    "gpt-6.1-terra": "GPT-6.1 Terra",
}
DEFAULT_MODEL = "gpt-6-luna"
CONFIGURATIONS = ("numerical", "visual", "multimodal")
DEFAULT_CONFIGURATION = "multimodal"
CONFIGURATION_LABELS = {
    "numerical": "Numerical",
    "visual": "Visual",
    "multimodal": "Multimodal",
}
REQUIRED_CREDENTIALS = (
    "OPENAI_API_KEY",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_BASE_URL",
)
RESPONSE_SCHEMA_NAME = "tsrbench_answer"
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {
            "type": "string",
            "description": "Step-by-step reasoning process",
        },
        "answer": {
            "type": "string",
            "description": "Final answer as a single letter",
        },
    },
    "required": ["reasoning", "answer"],
    "additionalProperties": False,
}
# Original text and vision scripts default to low. The publication reports
# GPT-5 default low-reasoning. Original multimodal scripts default to high
# or minimal; this project uses low for all baseline configurations so the
# three input representations remain comparable.
INFERENCE_PARAMETERS = {
    "api": "chat.completions",
    "reasoning_effort": "low",
    "response_format": {
        "type": "json_schema",
        "json_schema": {
            "name": RESPONSE_SCHEMA_NAME,
            "strict": True,
            "schema": RESPONSE_SCHEMA,
        },
    },
}
PRICING_SOURCE = "https://developers.openai.com/api/docs/pricing"
PRICING_VERIFIED_ON = "2026-12-23"
# Standard short-context rates in USD per token. Long-context rates apply
# above 272,000 input tokens.
MODEL_PRICING = {
    "gpt-6-luna": {
        "input": 0.10 / 1_000_000,
        "cached_input": 0.01 / 1_000_000,
        "cache_write": 0.125 / 1_000_000,
        "output": 0.50 / 1_000_000,
        "long_input": 0.20 / 1_000_000,
        "long_cached_input": 0.02 / 1_000_000,
        "long_cache_write": 0.25 / 1_000_000,
        "long_output": 0.75 / 1_000_000,
    },
    "gpt-6.1-terra": {
        "input": 1.00 / 1_000_000,
        "cached_input": 0.05 / 1_000_000,
        "cache_write": 1.25 / 1_000_000,
        "output": 5.00 / 1_000_000,
        "long_input": 2.00 / 1_000_000,
        "long_cached_input": 0.10 / 1_000_000,
        "long_cache_write": 2.50 / 1_000_000,
        "long_output": 7.50 / 1_000_000,
    },
}
LONG_CONTEXT_INPUT_TOKENS = 272_000
SECRET_PATTERN = re.compile(
    r"(sk-[A-Za-z0-9_\-]+|Bearer\s+[A-Za-z0-9_\-\.]+)",
    re.IGNORECASE,
)
REQUEST_TIMEOUT_SECONDS = {
    "connect": 10.0,
    "read": 180.0,
    "write": 60.0,
    "pool": 30.0,
}
RATE_LIMIT_SAFETY_MARGIN = 0.9
MAX_RATE_LIMIT_RETRIES = 2
RATE_LIMIT_BACKOFF_SECONDS = (1.0, 2.0, 4.0)
_ENCODING = None
_ENCODING_LOCK = threading.Lock()
_CLIENTS: dict[bool, object] = {}
_CLIENT_LOCK = threading.Lock()
_RATE_LIMITER = None
_RATE_LIMITER_LOCK = threading.Lock()


def missing_credential_names() -> list[str]:
    return [name for name in REQUIRED_CREDENTIALS if not os.getenv(name)]


def credentials_ready() -> bool:
    return not missing_credential_names()


def sanitize_error(message: str) -> str:
    sanitized = SECRET_PATTERN.sub("[redacted]", message)
    for name in REQUIRED_CREDENTIALS:
        value = os.getenv(name)
        if value:
            sanitized = sanitized.replace(value, "[redacted]")
    return sanitized


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def prepare_configuration_input(
    record: dict,
    task: str,
    configuration: str,
    image_jpeg: bytes | None,
    encode_image: bool = True,
) -> dict:
    """Reuse the existing prepared messages. Do not reconstruct prompts."""
    if configuration == "numerical":
        return prepare_numerical_input(record, task)
    if configuration == "visual":
        return prepare_visual_input(
            record,
            task,
            image_jpeg=image_jpeg,
            generate_chart=False,
            encode_image=encode_image,
        )
    if configuration == "multimodal":
        return prepare_multimodal_input(
            record,
            task,
            image_jpeg=image_jpeg,
            generate_chart=False,
            encode_image=encode_image,
        )
    raise ValueError(f"Unsupported configuration: {configuration}")


def configuration_needs_image(configuration: str) -> bool:
    return configuration in {"visual", "multimodal"}


def load_observation_chart(task: str, index: int, charts_root: Path | None = None) -> bytes | None:
    return load_chart_jpeg(chart_path_for_task(task, index, charts_root))


def input_fingerprint(
    *,
    model: str,
    configuration: str,
    task: str,
    observation_index: int,
    prompt: str,
    image_jpeg: bytes | None,
    parameters: dict | None = None,
) -> str:
    payload = {
        "model": model,
        "configuration": configuration,
        "task": task,
        "observation_index": observation_index,
        "prompt": prompt,
        "image_sha256": sha256_bytes(image_jpeg) if image_jpeg is not None else None,
        "parameters": parameters or INFERENCE_PARAMETERS,
        "response_schema": RESPONSE_SCHEMA,
    }
    return sha256_text(canonical_json(payload))


def parse_model_response(raw_response: str | None) -> dict:
    """Parse a model response with JSON only. Never use eval()."""
    if raw_response is None or not str(raw_response).strip():
        return {
            "status": "invalid",
            "predicted_answer": None,
            "explanation": None,
            "parsed": None,
        }
    text = str(raw_response).replace("```json", " ").replace("```", " ").strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {
            "status": "invalid",
            "predicted_answer": None,
            "explanation": None,
            "parsed": None,
        }
    if not isinstance(parsed, dict) or "answer" not in parsed:
        return {
            "status": "invalid",
            "predicted_answer": None,
            "explanation": parsed.get("reasoning") if isinstance(parsed, dict) else None,
            "parsed": parsed if isinstance(parsed, dict) else None,
        }
    answer = parsed.get("answer")
    if not isinstance(answer, str):
        return {
            "status": "invalid",
            "predicted_answer": None,
            "explanation": parsed.get("reasoning")
            if isinstance(parsed.get("reasoning"), str)
            else None,
            "parsed": parsed,
        }
    explanation = parsed.get("reasoning")
    return {
        "status": "parsed",
        "predicted_answer": answer,
        "explanation": explanation if isinstance(explanation, str) else None,
        "parsed": parsed,
    }


def normalize_answer_letter(answer: str) -> str:
    """Apply the original TSRBench answer normalization without eval()."""
    cleaned = (
        answer.replace(",", "")
        .replace("$", "")
        .replace(" ", "")
        .replace("*", "")
        .replace("(", "")
        .replace(")", "")
        .strip()
    )
    return cleaned


def usage_from_response(usage: object | None) -> dict:
    if usage is None:
        return {
            "input_tokens": None,
            "output_tokens": None,
            "cached_input_tokens": None,
            "cache_write_tokens": None,
            "reasoning_tokens": None,
            "total_tokens": None,
        }

    def _get(obj: object, name: str):
        if isinstance(obj, dict):
            return obj.get(name)
        return getattr(obj, name, None)

    prompt_details = _get(usage, "prompt_tokens_details") or _get(usage, "input_tokens_details")
    completion_details = _get(usage, "completion_tokens_details") or _get(
        usage, "output_tokens_details"
    )
    return {
        "input_tokens": _get(usage, "prompt_tokens") or _get(usage, "input_tokens"),
        "output_tokens": _get(usage, "completion_tokens") or _get(usage, "output_tokens"),
        "cached_input_tokens": _get(prompt_details, "cached_tokens") if prompt_details else None,
        "cache_write_tokens": _get(prompt_details, "cache_write_tokens")
        if prompt_details
        else None,
        "reasoning_tokens": (
            _get(completion_details, "reasoning_tokens") if completion_details else None
        ),
        "total_tokens": _get(usage, "total_tokens"),
    }


def usage_from_record(record: dict) -> dict:
    return {
        "input_tokens": record.get("input_tokens"),
        "output_tokens": record.get("output_tokens"),
        "cached_input_tokens": record.get("cached_input_tokens"),
        "cache_write_tokens": record.get("cache_write_tokens"),
        "reasoning_tokens": record.get("reasoning_tokens"),
        "total_tokens": record.get("total_tokens"),
    }


def estimate_cost_from_usage(model: str, usage: dict) -> float | None:
    """Estimate cost from API-reported usage without double-counting token subsets.

    prompt_tokens / input_tokens include ordinary input, cached reads, and cache
    writes. Cache-write pricing replaces the ordinary input rate; it is not an
    additive surcharge. completion_tokens / output_tokens already include
    reasoning tokens, which are billed as output and must not be added again.
    Chat Completions uses the default 30-minute cache-write rate.
    """
    prices = MODEL_PRICING.get(model)
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    if prices is None or input_tokens is None or output_tokens is None:
        return None
    cached = usage.get("cached_input_tokens") or 0
    cache_write = usage.get("cache_write_tokens") or 0
    ordinary = max(input_tokens - cached - cache_write, 0)
    long_context = input_tokens > LONG_CONTEXT_INPUT_TOKENS
    input_rate = prices["long_input"] if long_context else prices["input"]
    cached_rate = prices["long_cached_input"] if long_context else prices["cached_input"]
    write_rate = prices["long_cache_write"] if long_context else prices["cache_write"]
    output_rate = prices["long_output"] if long_context else prices["output"]
    return (
        ordinary * input_rate
        + cached * cached_rate
        + cache_write * write_rate
        + output_tokens * output_rate
    )


def estimated_cost_for_record(record: dict) -> float | None:
    """Recompute cost from stored usage when possible. Leave stored files unchanged."""
    model = record.get("model_requested") or record.get("model_returned")
    if model:
        corrected = estimate_cost_from_usage(model, usage_from_record(record))
        if corrected is not None:
            return corrected
    return record.get("estimated_cost_usd")


TOKENIZER_NAME = "o200k_base"
TOKENIZER_STATUS = (
    "approximation: tiktoken 0.14.0 has no official encoding_for_model mapping "
    "for gpt-6-luna or gpt-6.1-terra"
)
# Calibrated from the real Numerical call on numerical_reasoning:0000:
# API input 1098 minus o200k_base prompt tokens 1039.
REQUEST_OVERHEAD_TOKENS = 59
MIN_CACHEABLE_TOKENS = 1024
OUTPUT_TOKEN_SCENARIOS = (250, 500, 1000, 2000)
BATCH_PRICE_FACTOR = 0.5
# Empirical image tokens for the persisted numerical_reasoning:0000 chart
# (438x236, 112 patches). Visual and Multimodal residuals were both 193,
# so 193 - 59 overhead = 134 image tokens.
IMAGE_CALIBRATION_PATCHES = 112
IMAGE_CALIBRATION_TOKENS = 134
ASTRA_IMAGE_MULTIPLIER = 1.2
TOKEN_CACHE_PATH = PROJECT_ROOT / ".cache" / "token_estimates.json"


def text_encoding():
    global _ENCODING
    if _ENCODING is None:
        with _ENCODING_LOCK:
            if _ENCODING is None:
                _ENCODING = tiktoken.get_encoding(TOKENIZER_NAME)
    return _ENCODING


def estimate_text_tokens(prompt: str) -> int:
    """Count prepared prompt tokens with the labeled o200k_base approximation."""
    return len(text_encoding().encode(prompt))


def jpeg_dimensions(data: bytes) -> tuple[int, int] | None:
    """Read JPEG width and height from SOF markers without decoding pixels."""
    if len(data) < 4 or not data.startswith(b"\xff\xd8"):
        return None
    index = 2
    while index < len(data) - 8:
        if data[index] != 0xFF:
            index += 1
            continue
        marker = data[index + 1]
        if marker in {0xC0, 0xC1, 0xC2}:
            height = int.from_bytes(data[index + 5 : index + 7], "big")
            width = int.from_bytes(data[index + 7 : index + 9], "big")
            return width, height
        if marker in {0xD8, 0xD9, 0x01} or 0xD0 <= marker <= 0xD7:
            index += 2
            continue
        length = int.from_bytes(data[index + 2 : index + 4], "big")
        if length < 2:
            return None
        index += 2 + length
    return None


def image_patch_count(width: int, height: int) -> int:
    return math.ceil(width / 32) * math.ceil(height / 32)


def estimate_image_tokens(image_jpeg: bytes | None) -> dict:
    """Estimate image tokens. Never treat a missing estimate as zero."""
    if image_jpeg is None:
        return {
            "available": False,
            "width": None,
            "height": None,
            "patches": None,
            "low": None,
            "central": None,
            "high": None,
        }
    dimensions = jpeg_dimensions(image_jpeg)
    if dimensions is None:
        return {
            "available": False,
            "width": None,
            "height": None,
            "patches": None,
            "low": None,
            "central": None,
            "high": None,
        }
    width, height = dimensions
    patches = image_patch_count(width, height)
    central = max(1, round(patches * IMAGE_CALIBRATION_TOKENS / IMAGE_CALIBRATION_PATCHES))
    return {
        "available": True,
        "width": width,
        "height": height,
        "patches": patches,
        "low": patches,
        "central": central,
        "high": math.ceil(patches * ASTRA_IMAGE_MULTIPLIER),
    }


def input_billing_kind(input_tokens: int) -> str:
    if input_tokens >= MIN_CACHEABLE_TOKENS:
        return "cache_write"
    return "ordinary"


def estimate_input_cost(
    model: str,
    input_tokens: int,
    *,
    billing: str | None = None,
    batch: bool = False,
) -> float:
    prices = MODEL_PRICING[model]
    kind = billing or input_billing_kind(input_tokens)
    long_context = input_tokens > LONG_CONTEXT_INPUT_TOKENS
    if kind == "cached":
        rate = prices["long_cached_input"] if long_context else prices["cached_input"]
    elif kind == "cache_write":
        rate = prices["long_cache_write"] if long_context else prices["cache_write"]
    else:
        rate = prices["long_input"] if long_context else prices["input"]
    cost = input_tokens * rate
    if batch:
        cost *= BATCH_PRICE_FACTOR
    return cost


def estimate_output_cost(model: str, output_tokens: int, *, batch: bool = False) -> float:
    prices = MODEL_PRICING[model]
    cost = output_tokens * prices["output"]
    if batch:
        cost *= BATCH_PRICE_FACTOR
    return cost


def estimate_request_cost(
    model: str,
    prompt: str,
    has_image: bool,
    image_jpeg: bytes | None = None,
) -> dict:
    """Estimate one request from the prepared prompt and optional JPEG bytes.

    Text tokens use the labeled o200k_base approximation. Image tokens stay
    separate and are never counted from Base64 strings. Base64 is not required.
    """
    text_tokens = estimate_text_tokens(prompt)
    overhead_tokens = REQUEST_OVERHEAD_TOKENS
    image_estimate = estimate_image_tokens(image_jpeg) if has_image else None
    notes = [
        f"Text tokens use tiktoken {TOKENIZER_NAME} as an {TOKENIZER_STATUS}.",
        "Counts are approximate and are not official GPT-6 token counts.",
        f"Request overhead is {overhead_tokens} tokens, calibrated from the real "
        "Numerical call on numerical_reasoning:0000.",
        "Output scenarios include reasoning tokens; reasoning is not billed twice.",
        "Primary input billing uses cache-write rates when estimated input is at "
        f"least {MIN_CACHEABLE_TOKENS} tokens, otherwise ordinary input rates.",
        "Cache reads across different observations are not assumed.",
        "This is an estimated expenditure, not an invoiced charge.",
        "Batch prices are a 50% cost-comparison scenario only.",
    ]
    if has_image:
        notes.append(
            "Official image-token multipliers for gpt-6-luna and gpt-6.1-terra "
            "are unpublished. Image estimates use persisted JPEG dimensions, "
            "32px patch counts, and empirical calibration from the real Visual "
            "and Multimodal calls. Low uses unmultiplied patches, central scales "
            "the calibrated 134 tokens, and high uses the documented GPT-6 Astra "
            "1.2 multiplier as a labeled related-model approximation."
        )
        if image_estimate is None or not image_estimate["available"]:
            return {
                "estimated_text_tokens": text_tokens,
                "estimated_overhead_tokens": overhead_tokens,
                "estimated_image_tokens": None,
                "estimated_input_tokens": None,
                "estimated_cost_usd": None,
                "estimated_cost_usd_low": None,
                "estimated_cost_usd_high": None,
                "available": False,
                "notes": notes,
                "image_estimate": image_estimate,
            }
        image_low = image_estimate["low"]
        image_central = image_estimate["central"]
        image_high = image_estimate["high"]
    else:
        image_low = 0
        image_central = 0
        image_high = 0

    input_central = text_tokens + overhead_tokens + image_central
    input_low = text_tokens + overhead_tokens + image_low
    input_high = text_tokens + overhead_tokens + image_high
    cost_low = estimate_input_cost(model, input_low) + estimate_output_cost(
        model, OUTPUT_TOKEN_SCENARIOS[0]
    )
    cost_high = estimate_input_cost(model, input_high) + estimate_output_cost(
        model, OUTPUT_TOKEN_SCENARIOS[-1]
    )
    cost_central = estimate_input_cost(model, input_central) + estimate_output_cost(
        model, OUTPUT_TOKEN_SCENARIOS[1]
    )
    return {
        "estimated_text_tokens": text_tokens,
        "estimated_overhead_tokens": overhead_tokens,
        "estimated_image_tokens": image_central if has_image else 0,
        "estimated_image_tokens_low": image_low if has_image else 0,
        "estimated_image_tokens_high": image_high if has_image else 0,
        "estimated_input_tokens": input_central,
        "estimated_cost_usd": cost_central,
        "estimated_cost_usd_low": cost_low,
        "estimated_cost_usd_high": cost_high,
        "available": True,
        "notes": notes,
        "image_estimate": image_estimate,
        "billing_kind": input_billing_kind(input_central),
    }


def _response_content(response: object) -> str | None:
    choices = getattr(response, "choices", None)
    if not choices:
        return None
    message = getattr(choices[0], "message", None)
    if message is None:
        return None
    content = getattr(message, "content", None)
    return content if isinstance(content, str) else None


def optional_positive_int(name: str) -> int | None:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return None
    try:
        value = int(str(raw).strip())
    except ValueError:
        return None
    return value if value > 0 else None


def request_timeout():
    from openai import Timeout

    return Timeout(
        connect=REQUEST_TIMEOUT_SECONDS["connect"],
        read=REQUEST_TIMEOUT_SECONDS["read"],
        write=REQUEST_TIMEOUT_SECONDS["write"],
        pool=REQUEST_TIMEOUT_SECONDS["pool"],
    )


def get_inference_client(*, enable_tracing: bool):
    """Return a process-wide reusable OpenAI client.

    The official OpenAI SDK client is safe to share across threads and owns the
    HTTP connection pool. Langfuse instruments that same client class. SDK
    retries are disabled so application-level retry decisions stay observable.
    """
    with _CLIENT_LOCK:
        client = _CLIENTS.get(enable_tracing)
        if client is not None:
            return client
        if enable_tracing:
            from langfuse.openai import OpenAI
        else:
            from openai import OpenAI
        client = OpenAI(timeout=request_timeout(), max_retries=0)
        _CLIENTS[enable_tracing] = client
        return client


def _client_or_default(client: object | None, *, enable_tracing: bool):
    if client is not None:
        return client
    return get_inference_client(enable_tracing=enable_tracing)


def _header_map(headers: object | None) -> dict[str, str]:
    if headers is None:
        return {}
    items = headers.items() if hasattr(headers, "items") else []
    return {str(key).lower(): str(value) for key, value in items}


def extract_rate_limit_headers(source: object | None) -> dict[str, str]:
    if source is None:
        return {}
    headers = getattr(source, "headers", None)
    if headers is None and hasattr(source, "response"):
        headers = getattr(source.response, "headers", None)
    mapped = _header_map(headers)
    names = (
        "x-ratelimit-limit-requests",
        "x-ratelimit-remaining-requests",
        "x-ratelimit-reset-requests",
        "x-ratelimit-limit-tokens",
        "x-ratelimit-remaining-tokens",
        "x-ratelimit-reset-tokens",
        "retry-after",
        "retry-after-ms",
        "x-should-retry",
    )
    return {name: mapped[name] for name in names if name in mapped}


def parse_reset_seconds(value: str | None) -> float | None:
    if not value:
        return None
    text = value.strip().lower()
    try:
        return float(text)
    except ValueError:
        pass
    total = 0.0
    number = ""
    matched = False
    for char in text:
        if char.isdigit() or char == ".":
            number += char
            continue
        if not number:
            continue
        amount = float(number)
        number = ""
        if char == "h":
            total += amount * 3600
            matched = True
        elif char == "m":
            total += amount * 60
            matched = True
        elif char == "s":
            total += amount
            matched = True
    if number:
        total += float(number)
        matched = True
    return total if matched else None


def retry_delay_seconds(headers: dict[str, str], attempt: int) -> float:
    if headers.get("retry-after-ms"):
        try:
            return max(float(headers["retry-after-ms"]) / 1000.0, 0.0)
        except ValueError:
            pass
    retry_after = headers.get("retry-after")
    if retry_after:
        parsed = parse_reset_seconds(retry_after)
        if parsed is not None:
            return max(parsed, 0.0)
    base = RATE_LIMIT_BACKOFF_SECONDS[min(attempt, len(RATE_LIMIT_BACKOFF_SECONDS) - 1)]
    return base + random.random() * 0.25


def is_quota_or_billing_error(error_type: str | None, error: str | None) -> bool:
    text = f"{error_type or ''} {error or ''}".lower()
    markers = ("insufficient_quota", "quota", "billing", "exceeded your current quota")
    return any(marker in text for marker in markers)


def is_rate_limit_rejection(error_type: str | None, error: str | None) -> bool:
    if is_quota_or_billing_error(error_type, error):
        return False
    text = f"{error_type or ''} {error or ''}".lower()
    markers = ("ratelimit", "rate_limit", "rate limit", "429", "slow_down")
    return any(marker in text for marker in markers)


def should_retry_rate_limit(headers: dict[str, str]) -> bool:
    return headers.get("x-should-retry", "true").lower() != "false"


class RateLimiter:
    """Shared request and estimated-token budget for concurrent workers."""

    def __init__(
        self,
        *,
        rpm_limit: int | None = None,
        tpm_limit: int | None = None,
        clock=time.monotonic,
        sleeper=time.sleep,
    ) -> None:
        self.rpm_limit = rpm_limit
        self.tpm_limit = tpm_limit
        self.clock = clock
        self.sleeper = sleeper
        self.lock = threading.Lock()
        self.request_times: deque[float] = deque()
        self.token_events: deque[tuple[float, int]] = deque()
        self.pause_until = 0.0
        self.provider_remaining_requests: int | None = None
        self.provider_remaining_tokens: int | None = None
        self.provider_reset_requests = 0.0
        self.provider_reset_tokens = 0.0

    def pause(self, seconds: float) -> None:
        if seconds <= 0:
            return
        with self.lock:
            self.pause_until = max(self.pause_until, self.clock() + seconds)

    def observe_headers(self, headers: dict[str, str]) -> None:
        if not headers:
            return
        with self.lock:
            remaining_requests = headers.get("x-ratelimit-remaining-requests")
            remaining_tokens = headers.get("x-ratelimit-remaining-tokens")
            if remaining_requests is not None:
                try:
                    self.provider_remaining_requests = int(float(remaining_requests))
                except ValueError:
                    pass
            if remaining_tokens is not None:
                try:
                    self.provider_remaining_tokens = int(float(remaining_tokens))
                except ValueError:
                    pass
            reset_requests = parse_reset_seconds(headers.get("x-ratelimit-reset-requests"))
            reset_tokens = parse_reset_seconds(headers.get("x-ratelimit-reset-tokens"))
            now = self.clock()
            if reset_requests is not None:
                self.provider_reset_requests = now + reset_requests
            if reset_tokens is not None:
                self.provider_reset_tokens = now + reset_tokens
            if self.provider_remaining_requests == 0 and reset_requests:
                self.pause_until = max(self.pause_until, now + reset_requests)
            if self.provider_remaining_tokens == 0 and reset_tokens:
                self.pause_until = max(self.pause_until, now + reset_tokens)

    def _prune(self, now: float) -> None:
        cutoff = now - 60.0
        while self.request_times and self.request_times[0] <= cutoff:
            self.request_times.popleft()
        while self.token_events and self.token_events[0][0] <= cutoff:
            self.token_events.popleft()

    def _wait_seconds(self, estimated_tokens: int, now: float) -> float:
        waits = [max(self.pause_until - now, 0.0)]
        rpm_budget = (
            max(int(self.rpm_limit * RATE_LIMIT_SAFETY_MARGIN), 1) if self.rpm_limit else None
        )
        tpm_budget = (
            max(int(self.tpm_limit * RATE_LIMIT_SAFETY_MARGIN), 1) if self.tpm_limit else None
        )
        if rpm_budget is not None and len(self.request_times) >= rpm_budget:
            waits.append(max(self.request_times[0] + 60.0 - now, 0.0))
        used_tokens = sum(tokens for _, tokens in self.token_events)
        if tpm_budget is not None:
            if estimated_tokens > tpm_budget:
                if self.token_events:
                    waits.append(max(self.token_events[0][0] + 60.0 - now, 0.0))
            elif used_tokens + estimated_tokens > tpm_budget and self.token_events:
                waits.append(max(self.token_events[0][0] + 60.0 - now, 0.0))
        if (
            self.provider_remaining_requests is not None
            and self.provider_remaining_requests <= 0
            and self.provider_reset_requests > now
        ):
            waits.append(self.provider_reset_requests - now)
        if (
            self.provider_remaining_tokens is not None
            and estimated_tokens > self.provider_remaining_tokens
            and self.provider_reset_tokens > now
        ):
            waits.append(self.provider_reset_tokens - now)
        return max(waits)

    def acquire(self, estimated_tokens: int) -> None:
        tokens = max(int(estimated_tokens), 1)
        while True:
            with self.lock:
                now = self.clock()
                self._prune(now)
                wait_for = self._wait_seconds(tokens, now)
                if wait_for <= 0:
                    self.request_times.append(now)
                    self.token_events.append((now, tokens))
                    if self.provider_remaining_requests is not None:
                        self.provider_remaining_requests = max(
                            self.provider_remaining_requests - 1, 0
                        )
                    if self.provider_remaining_tokens is not None:
                        self.provider_remaining_tokens = max(
                            self.provider_remaining_tokens - tokens, 0
                        )
                    return
            self.sleeper(min(wait_for, 1.0))


def get_rate_limiter() -> RateLimiter:
    global _RATE_LIMITER
    with _RATE_LIMITER_LOCK:
        rpm = optional_positive_int("OPENAI_RPM_LIMIT")
        tpm = optional_positive_int("OPENAI_TPM_LIMIT")
        if (
            _RATE_LIMITER is None
            or _RATE_LIMITER.rpm_limit != rpm
            or _RATE_LIMITER.tpm_limit != tpm
        ):
            _RATE_LIMITER = RateLimiter(rpm_limit=rpm, tpm_limit=tpm)
        return _RATE_LIMITER


def flush_tracing() -> None:
    try:
        from langfuse import get_client

        get_client().flush()
    except Exception:  # noqa: BLE001
        return


def _create_completion(client: object, request_kwargs: dict, *, enable_tracing: bool):
    completions = client.chat.completions
    raw_api = getattr(completions, "with_raw_response", None)
    if raw_api is not None and hasattr(raw_api, "create"):
        raw = raw_api.create(**request_kwargs)
        headers = extract_rate_limit_headers(raw)
        parsed = raw.parse() if hasattr(raw, "parse") else raw
        return parsed, headers
    response = completions.create(**request_kwargs)
    return response, extract_rate_limit_headers(response)


def run_model_request(
    *,
    model: str,
    messages: list[dict],
    metadata: dict,
    client: object | None = None,
    enable_tracing: bool = True,
    estimated_tokens: int | None = None,
    rate_limiter: RateLimiter | None = None,
) -> dict:
    """Send one Chat Completions request. Ground truth is never included."""
    started = time.perf_counter()
    timestamp = utc_now()
    request_kwargs = {
        "model": model,
        "messages": messages,
        "reasoning_effort": INFERENCE_PARAMETERS["reasoning_effort"],
        "response_format": INFERENCE_PARAMETERS["response_format"],
    }
    if enable_tracing:
        request_kwargs["name"] = "tsrbench-baseline"
        request_kwargs["metadata"] = metadata
    trace_id = None
    tracing_error = None
    headers: dict[str, str] = {}
    limiter = rate_limiter if rate_limiter is not None else get_rate_limiter()
    token_estimate = estimated_tokens if estimated_tokens is not None else 1
    response = None
    attempt = 0
    while True:
        limiter.acquire(token_estimate)
        try:
            active_client = _client_or_default(client, enable_tracing=enable_tracing)
            if enable_tracing:
                from langfuse import get_client, propagate_attributes

                langfuse = get_client()
                try:
                    with langfuse.start_as_current_observation(
                        as_type="span",
                        name=f"{metadata.get('configuration', 'inference')}-observation",
                        metadata=metadata,
                    ):
                        with propagate_attributes(
                            session_id=str(metadata.get("experiment_id") or ""),
                            tags=[
                                str(metadata.get("configuration") or ""),
                                str(metadata.get("model") or model),
                            ],
                        ):
                            response, headers = _create_completion(
                                active_client,
                                request_kwargs,
                                enable_tracing=enable_tracing,
                            )
                        trace_id = langfuse.get_current_trace_id()
                except Exception as tracing_exc:
                    if response is None:
                        raise
                    tracing_error = sanitize_error(str(tracing_exc))
            else:
                response, headers = _create_completion(
                    active_client,
                    request_kwargs,
                    enable_tracing=enable_tracing,
                )
            limiter.observe_headers(headers)
            break
        except Exception as exc:  # noqa: BLE001
            headers = extract_rate_limit_headers(exc)
            limiter.observe_headers(headers)
            error_type = type(exc).__name__
            error = sanitize_error(str(exc))
            if (
                is_rate_limit_rejection(error_type, error)
                and should_retry_rate_limit(headers)
                and attempt < MAX_RATE_LIMIT_RETRIES
            ):
                delay = retry_delay_seconds(headers, attempt)
                limiter.pause(delay)
                limiter.sleeper(delay)
                attempt += 1
                continue
            latency = time.perf_counter() - started
            return {
                "ok": False,
                "timestamp": timestamp,
                "latency_seconds": latency,
                "raw_response": None,
                "model_returned": None,
                "provider_request_id": None,
                "usage": usage_from_response(None),
                "estimated_cost_usd": None,
                "langfuse_trace_id": trace_id,
                "tracing_error": tracing_error,
                "error": error,
                "error_type": error_type,
                "rate_limit_headers": headers,
            }

    latency = time.perf_counter() - started
    usage = usage_from_response(getattr(response, "usage", None))
    raw_response = _response_content(response)
    return {
        "ok": True,
        "timestamp": timestamp,
        "latency_seconds": latency,
        "raw_response": raw_response,
        "model_returned": getattr(response, "model", None),
        "provider_request_id": getattr(response, "id", None),
        "usage": usage,
        "estimated_cost_usd": estimate_cost_from_usage(model, usage),
        "langfuse_trace_id": trace_id,
        "tracing_error": tracing_error,
        "error": None,
        "error_type": None,
        "rate_limit_headers": headers,
    }


def is_systemic_api_error(error_type: str | None, error: str | None) -> bool:
    if is_rate_limit_rejection(error_type, error):
        return False
    text = f"{error_type or ''} {error or ''}".lower()
    markers = (
        "authentication",
        "unauthorized",
        "invalid api key",
        "permission",
        "insufficient_quota",
        "quota",
        "billing",
        "invalid model",
        "model_not_found",
        "does not exist",
    )
    return any(marker in text for marker in markers)
