from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .metrics import RequestSample, summarize


def make_payload(index: int, prompt_words: int, stream: bool, json_mode: bool) -> dict[str, Any]:
    prompt = " ".join(f"token{(index + offset) % 97}" for offset in range(prompt_words))
    payload: dict[str, Any] = {
        "model": "local-smoke-model",
        "messages": [
            {"role": "system", "content": "You are a concise benchmark backend."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 48,
        "stream": stream,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    return payload


def run_one(url: str, payload: dict[str, Any], timeout_s: float) -> RequestSample:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"content-type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    first_byte_ms: float | None = None
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            chunks: list[bytes] = []
            while True:
                chunk = response.read(4096)
                if chunk and first_byte_ms is None:
                    first_byte_ms = (time.perf_counter() - started) * 1000
                if not chunk:
                    break
                chunks.append(chunk)
            latency_ms = (time.perf_counter() - started) * 1000
            raw = b"".join(chunks)
            route = response.headers.get("x-ai-infra-route", "unknown")
            tokens = estimate_output_tokens(raw)
            return RequestSample(route, True, response.status, latency_ms, first_byte_ms, tokens)
    except urllib.error.HTTPError as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        return RequestSample("unknown", False, exc.code, latency_ms, first_byte_ms, 0, exc.reason)
    except OSError as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        return RequestSample("unknown", False, 0, latency_ms, first_byte_ms, 0, str(exc))


def estimate_output_tokens(raw: bytes) -> int:
    text = raw.decode("utf-8", errors="replace")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return len(text.split())
    usage = payload.get("usage") if isinstance(payload, dict) else None
    if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
        return int(usage["completion_tokens"])
    choices = payload.get("choices") if isinstance(payload, dict) else None
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message") or {}
            if isinstance(message, dict):
                return len(str(message.get("content", "")).split())
    return 0


def write_outputs(out_dir: Path, samples: list[RequestSample], summary: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "samples.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "route",
                "ok",
                "status",
                "latency_ms",
                "first_byte_ms",
                "output_tokens",
                "error",
            ],
        )
        writer.writeheader()
        for sample in samples:
            writer.writerow(sample.__dict__)
    markdown = [
        "# SGLang Router Benchmark",
        "",
        "| Metric | Value |",
        "| --- | --- |",
    ]
    for key, value in summary.items():
        rendered = f"{value:.3f}" if isinstance(value, float) else str(value)
        markdown.append(f"| `{key}` | {rendered} |")
    (out_dir / "summary.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark an OpenAI-compatible SGLang endpoint.")
    parser.add_argument("--url", required=True)
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout-s", type=float, default=60.0)
    parser.add_argument("--prompt-words", default="16,64,256,512")
    parser.add_argument("--stream-ratio", type=float, default=0.25)
    parser.add_argument("--json-ratio", type=float, default=0.15)
    parser.add_argument("--out", default="reports/sglang-router")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    prompt_sizes = [int(item.strip()) for item in args.prompt_words.split(",") if item.strip()]
    payloads = []
    for index in range(args.requests):
        payloads.append(
            make_payload(
                index,
                prompt_sizes[index % len(prompt_sizes)],
                stream=(index / max(args.requests, 1)) < args.stream_ratio,
                json_mode=(index % max(int(1 / max(args.json_ratio, 0.001)), 1)) == 0,
            )
        )

    samples: list[RequestSample] = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(run_one, args.url, payload, args.timeout_s) for payload in payloads]
        for future in as_completed(futures):
            samples.append(future.result())

    summary = summarize(samples)
    write_outputs(Path(args.out), samples, summary)
    print(json.dumps(summary, indent=2))
    return 0 if summary["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

