from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from .routing import Backend


@dataclass(frozen=True)
class ProxyResponse:
    status: int
    headers: dict[str, str]
    body: bytes
    first_byte_ms: float
    upstream_latency_ms: float


def mock_completion(payload: dict[str, Any], backend: Backend, route_reason: str) -> ProxyResponse:
    start = time.perf_counter()
    text = _prompt_preview(payload)
    max_tokens = int(payload.get("max_tokens") or 48)
    generated = (
        f"[{backend.name}:{route_reason}] "
        f"mock completion for {len(text.split())} input words. "
        "This response is deterministic and safe for local smoke tests."
    )
    generated = " ".join(generated.split()[:max_tokens])
    body = {
        "id": f"mock-{int(start * 1_000_000)}",
        "object": "chat.completion",
        "model": payload.get("model", "mock-sglang"),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": generated},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": len(text.split()),
            "completion_tokens": len(generated.split()),
            "total_tokens": len(text.split()) + len(generated.split()),
        },
    }
    encoded = json.dumps(body).encode("utf-8")
    elapsed = (time.perf_counter() - start) * 1000
    return ProxyResponse(
        status=200,
        headers={"content-type": "application/json"},
        body=encoded,
        first_byte_ms=elapsed,
        upstream_latency_ms=elapsed,
    )


def forward_request(
    payload: dict[str, Any],
    *,
    backend: Backend,
    path: str,
    timeout_s: float,
) -> ProxyResponse:
    if backend.url.startswith("mock://"):
        return mock_completion(payload, backend, "direct")

    target = backend.url.rstrip("/") + path
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        target,
        data=body,
        headers={"content-type": "application/json"},
        method="POST",
    )

    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            first_byte_ms = (time.perf_counter() - start) * 1000
            response_body = response.read()
            elapsed_ms = (time.perf_counter() - start) * 1000
            headers = {key.lower(): value for key, value in response.headers.items()}
            return ProxyResponse(
                status=response.status,
                headers=headers,
                body=response_body,
                first_byte_ms=first_byte_ms,
                upstream_latency_ms=elapsed_ms,
            )
    except urllib.error.HTTPError as exc:
        response_body = exc.read()
        elapsed_ms = (time.perf_counter() - start) * 1000
        return ProxyResponse(
            status=exc.code,
            headers={"content-type": exc.headers.get("content-type", "text/plain")},
            body=response_body,
            first_byte_ms=elapsed_ms,
            upstream_latency_ms=elapsed_ms,
        )


def _prompt_preview(payload: dict[str, Any]) -> str:
    prompt = payload.get("prompt")
    if isinstance(prompt, str):
        return prompt[:1000]
    messages = payload.get("messages")
    if isinstance(messages, list):
        return " ".join(str(message.get("content", "")) for message in messages if isinstance(message, dict))[:1000]
    return ""

