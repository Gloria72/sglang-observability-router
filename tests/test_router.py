from __future__ import annotations

import json

from sglang_observability_router.benchmark import estimate_output_tokens
from sglang_observability_router.metrics import RequestSample, percentile, summarize
from sglang_observability_router.proxy import mock_completion
from sglang_observability_router.routing import Backend, select_backend


def test_select_backend_routes_short_long_and_json() -> None:
    short = Backend("short", "mock://short")
    long = Backend("long", "mock://long")
    json_backend = Backend("json", "mock://json")

    short_decision = select_backend(
        {"messages": [{"role": "user", "content": "hello"}]},
        short_backend=short,
        long_backend=long,
        json_backend=json_backend,
        long_prompt_chars=20,
    )
    assert short_decision.backend.name == "short"

    long_decision = select_backend(
        {"prompt": "x" * 40},
        short_backend=short,
        long_backend=long,
        json_backend=json_backend,
        long_prompt_chars=20,
    )
    assert long_decision.backend.name == "long"

    json_decision = select_backend(
        {"prompt": "return json", "response_format": {"type": "json_object"}},
        short_backend=short,
        long_backend=long,
        json_backend=json_backend,
        long_prompt_chars=20,
    )
    assert json_decision.backend.name == "json"


def test_mock_completion_returns_openai_style_usage() -> None:
    response = mock_completion(
        {"model": "unit-test", "messages": [{"role": "user", "content": "one two"}]},
        Backend("short", "mock://short"),
        "short-prompt",
    )
    payload = json.loads(response.body)
    assert response.status == 200
    assert payload["choices"][0]["message"]["content"]
    assert payload["usage"]["prompt_tokens"] == 2
    assert payload["usage"]["completion_tokens"] > 0


def test_summary_percentiles_and_token_rate() -> None:
    samples = [
        RequestSample("short", True, 200, 10.0, 3.0, 5),
        RequestSample("short", True, 200, 20.0, 5.0, 10),
        RequestSample("long", False, 500, 100.0, None, 0, "boom"),
    ]
    result = summarize(samples)
    assert result["requests"] == 3
    assert result["success"] == 2
    assert result["errors"] == 1
    assert percentile([10, 20], 0.5) == 15
    assert result["output_tokens"] == 15
    assert result["tokens_per_second"] > 0


def test_estimate_output_tokens_from_usage() -> None:
    raw = json.dumps({"usage": {"completion_tokens": 42}}).encode()
    assert estimate_output_tokens(raw) == 42

