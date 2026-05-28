from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Backend:
    """A named upstream endpoint.

    `url` can be a real HTTP endpoint or a `mock://name` URL for local smoke
    tests. The proxy appends the OpenAI-compatible request path for real URLs.
    """

    name: str
    url: str


@dataclass(frozen=True)
class PromptStats:
    prompt_chars: int
    prompt_words: int
    message_count: int
    wants_json: bool
    wants_stream: bool


@dataclass(frozen=True)
class RouteDecision:
    backend: Backend
    reason: str
    stats: PromptStats


def _message_text(message: Any) -> str:
    if not isinstance(message, dict):
        return ""
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                value = item.get("text") or item.get("content") or ""
                if isinstance(value, str):
                    parts.append(value)
        return " ".join(parts)
    return str(content)


def extract_prompt_text(payload: dict[str, Any]) -> str:
    """Extract plain prompt text from OpenAI-style completion/chat payloads."""

    prompt = payload.get("prompt")
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        return " ".join(str(item) for item in prompt)

    messages = payload.get("messages")
    if isinstance(messages, list):
        return " ".join(_message_text(message) for message in messages)

    return ""


def prompt_stats(payload: dict[str, Any]) -> PromptStats:
    text = extract_prompt_text(payload)
    response_format = payload.get("response_format")
    wants_json = False
    if isinstance(response_format, dict):
        wants_json = response_format.get("type") in {"json_object", "json_schema"}
    wants_json = wants_json or "json" in text.lower()

    messages = payload.get("messages")
    message_count = len(messages) if isinstance(messages, list) else 0
    return PromptStats(
        prompt_chars=len(text),
        prompt_words=len(text.split()),
        message_count=message_count,
        wants_json=wants_json,
        wants_stream=bool(payload.get("stream")),
    )


def select_backend(
    payload: dict[str, Any],
    *,
    short_backend: Backend,
    long_backend: Backend,
    json_backend: Backend,
    long_prompt_chars: int = 1200,
) -> RouteDecision:
    """Choose an upstream based on request shape."""

    stats = prompt_stats(payload)
    if stats.wants_json:
        return RouteDecision(json_backend, "json-response-format", stats)
    if stats.prompt_chars >= long_prompt_chars:
        return RouteDecision(long_backend, "long-prompt", stats)
    return RouteDecision(short_backend, "short-prompt", stats)

