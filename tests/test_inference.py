"""Tests for parsing, scoring inputs, credentials, and mocked inference."""

from types import SimpleNamespace

import pytest

from inference import (
    REQUEST_TIMEOUT_SECONDS,
    credentials_ready,
    estimate_cost_from_usage,
    estimate_request_cost,
    estimate_text_tokens,
    estimated_cost_for_record,
    jpeg_dimensions,
    missing_credential_names,
    parse_model_response,
    prepare_configuration_input,
    request_timeout,
    run_model_request,
    sanitize_error,
)
from results import evaluate_prediction


class FakeCompletions:
    def __init__(self, content: str | None = None, error: Exception | None = None):
        self.content = content
        self.error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            id="req_123",
            model=kwargs["model"],
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))],
            usage=SimpleNamespace(
                prompt_tokens=11,
                completion_tokens=7,
                total_tokens=18,
                prompt_tokens_details=SimpleNamespace(cached_tokens=2, cache_write_tokens=0),
                completion_tokens_details=SimpleNamespace(reasoning_tokens=3),
            ),
        )


class FakeClient:
    def __init__(self, content: str | None = None, error: Exception | None = None):
        self.chat = SimpleNamespace(completions=FakeCompletions(content, error))


def test_missing_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "OPENAI_API_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    assert missing_credential_names() == [
        "OPENAI_API_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_BASE_URL",
    ]
    assert credentials_ready() is False


def test_parse_and_score_correct_incorrect_and_invalid() -> None:
    correct = evaluate_prediction('{"reasoning": "x", "answer": "B"}', "B")
    incorrect = evaluate_prediction('{"reasoning": "x", "answer": "(A)"}', "B")
    invalid = evaluate_prediction("not-json", "B")

    assert correct["response_status"] == "correct"
    assert incorrect["response_status"] == "incorrect"
    assert invalid["response_status"] == "invalid"
    assert parse_model_response('{"answer": "C"}')["predicted_answer"] == "C"


def test_sanitize_error_hides_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-value")
    assert "sk-secret-value" not in sanitize_error("failed with sk-secret-value")


def test_cost_uses_cached_tokens_without_double_counting_reasoning() -> None:
    usage = {
        "input_tokens": 1000,
        "output_tokens": 100,
        "cached_input_tokens": 200,
        "cache_write_tokens": 0,
        "reasoning_tokens": 40,
    }
    cost = estimate_cost_from_usage("gpt-6-luna", usage)
    expected = (800 * 0.10 + 200 * 0.01 + 100 * 0.50) / 1_000_000
    assert cost == pytest.approx(expected)


def test_observed_multimodal_usage_does_not_double_count_cache_writes() -> None:
    usage = {
        "input_tokens": 1486,
        "output_tokens": 467,
        "cached_input_tokens": 0,
        "cache_write_tokens": 1483,
        "reasoning_tokens": 344,
        "total_tokens": 1953,
    }
    cost = estimate_cost_from_usage("gpt-6-luna", usage)
    expected = (3 * 0.10 + 1483 * 0.125 + 467 * 0.50) / 1_000_000
    double_counted = (1486 * 0.10 + 1483 * 0.125 + 467 * 0.50) / 1_000_000
    assert cost == pytest.approx(expected)
    assert cost == pytest.approx(0.000419175)
    assert double_counted == pytest.approx(0.000567475)
    assert estimated_cost_for_record(
        {
            "model_requested": "gpt-6-luna",
            "estimated_cost_usd": 0.000567475,
            **usage,
        }
    ) == pytest.approx(0.000419175)


def test_mocked_numerical_visual_and_multimodal_requests() -> None:
    record = {
        "question": "Estimate the value from the series.",
        "domain": "Seismology",
        "timeseries": [[0.1, 0.2, 0.3]],
        "choices": ["1.0", "2.0", "3.0", "4.0"],
        "answer": "B",
        "name_of_series": ["Signal"],
    }
    image = b"\xff\xd8fakejpeg\xff\xd9"
    client = FakeClient('{"reasoning": "because", "answer": "B"}')

    numerical = prepare_configuration_input(record, "numerical_reasoning", "numerical", None)
    visual = prepare_configuration_input(record, "numerical_reasoning", "visual", image)
    multimodal = prepare_configuration_input(record, "numerical_reasoning", "multimodal", image)

    for prepared in (numerical, visual, multimodal):
        result = run_model_request(
            model="gpt-6-luna",
            messages=prepared["messages"],
            metadata={"configuration": "numerical"},
            client=client,
            enable_tracing=False,
        )
        assert result["ok"] is True
        assert result["raw_response"] == '{"reasoning": "because", "answer": "B"}'

    assert client.chat.completions.calls[0]["messages"] == numerical["messages"]
    assert client.chat.completions.calls[1]["messages"] == visual["messages"]
    assert client.chat.completions.calls[2]["messages"] == multimodal["messages"]
    assert numerical["messages"][0]["content"][0]["type"] == "text"
    assert visual["messages"][0]["content"][1]["type"] == "image_url"
    assert multimodal["messages"][0]["content"][1]["type"] == "image_url"


def test_api_failure_is_returned_without_raising() -> None:
    client = FakeClient(error=RuntimeError("quota exceeded"))
    result = run_model_request(
        model="gpt-6-luna",
        messages=[{"role": "user", "content": "hello"}],
        metadata={},
        client=client,
        enable_tracing=False,
    )
    assert result["ok"] is False
    assert "quota exceeded" in result["error"]


def test_tracing_wrapper_records_trace_id(monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeClient('{"reasoning": "x", "answer": "A"}')

    class FakeSpan:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeLangfuse:
        def start_as_current_observation(self, **kwargs):
            return FakeSpan()

        def get_current_trace_id(self):
            return "trace-123"

        def flush(self):
            return None

    class FakePropagate:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("langfuse.get_client", lambda: FakeLangfuse())
    monkeypatch.setattr("langfuse.propagate_attributes", lambda **kwargs: FakePropagate())

    result = run_model_request(
        model="gpt-6-luna",
        messages=[{"role": "user", "content": "hello"}],
        metadata={"experiment_id": "exp", "configuration": "numerical"},
        client=client,
        enable_tracing=True,
    )
    assert result["ok"] is True
    assert result["langfuse_trace_id"] == "trace-123"


def test_text_tokens_use_tiktoken_approximation_not_characters_over_four() -> None:
    prompt = "0.12,0.34,0.56,0.78," * 40
    tokens = estimate_text_tokens(prompt)
    chars_over_four = max(1, (len(prompt) + 3) // 4)
    assert tokens > 0
    assert tokens != chars_over_four


def test_image_token_estimate_is_unavailable_without_jpeg_and_ignores_base64() -> None:
    prompt = "Inspect the chart."
    missing = estimate_request_cost("gpt-6-luna", prompt, True, image_jpeg=None)
    assert missing["available"] is False
    assert missing["estimated_image_tokens"] is None
    assert missing["estimated_input_tokens"] is None

    jpeg = (
        b"\xff\xd8\xff\xc0\x00\x11\x08\x00\x10\x00\x20\x03\x01\x22\x00\x02\x11\x01"
        b"\x03\x11\x01\xff\xd9"
    )
    assert jpeg_dimensions(jpeg) == (32, 16)
    estimate = estimate_request_cost("gpt-6-luna", prompt, True, image_jpeg=jpeg)
    assert estimate["available"] is True
    assert estimate["estimated_image_tokens"] > 0
    assert estimate["estimated_text_tokens"] == estimate_text_tokens(prompt)
    encoded = prompt + ("A" * 5000)
    assert estimate_text_tokens(encoded) > estimate["estimated_text_tokens"]


def test_request_timeout_configuration() -> None:
    timeout = request_timeout()
    assert REQUEST_TIMEOUT_SECONDS == {
        "connect": 10.0,
        "read": 180.0,
        "write": 60.0,
        "pool": 30.0,
    }
    assert timeout.connect == 10.0
    assert timeout.read == 180.0
    assert timeout.write == 60.0
    assert timeout.pool == 30.0
