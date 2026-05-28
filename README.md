# SGLang Observability Router

An OpenAI-compatible routing proxy and benchmark harness for SGLang-style LLM serving.

This repo is built as a focused AI infrastructure portfolio project: it demonstrates request routing, structured request tracing, TTFT-like timing, p95/p99 latency measurement, and reproducible smoke tests before moving to a real GPU-backed SGLang deployment.

## What It Does

- Routes requests to short-prompt, long-prompt, or JSON-mode upstream backends.
- Supports `mock://` backends so the full proxy and benchmark path runs without a GPU.
- Forwards to real OpenAI-compatible SGLang endpoints when backend URLs are HTTP URLs.
- Emits route, reason, prompt size, first-byte timing, upstream latency, and gateway latency as JSON-line logs.
- Generates benchmark reports in JSON, CSV, and Markdown.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Start the local mock gateway:

```bash
python -m sglang_observability_router.server \
  --host 127.0.0.1 \
  --port 8088 \
  --short-backend mock://short \
  --long-backend mock://long \
  --json-backend mock://json
```

Run the benchmark from another shell:

```bash
python -m sglang_observability_router.benchmark \
  --url http://127.0.0.1:8088/v1/chat/completions \
  --requests 24 \
  --concurrency 4 \
  --out reports/sglang-gateway
```

## Real SGLang Backend

Run an SGLang OpenAI-compatible server separately, then point one or more routes at it:

```bash
python -m sglang_observability_router.server \
  --short-backend http://127.0.0.1:30000 \
  --long-backend http://127.0.0.1:30000 \
  --json-backend http://127.0.0.1:30000
```

The proxy appends `/v1/chat/completions` or `/v1/completions` to the backend URL based on the incoming request path.

## Interview Narrative

The project is intentionally scoped around measurable infrastructure behavior:

- Input: OpenAI-compatible chat/completion payloads with prompt/messages, sampling parameters, streaming flag, and optional JSON response format.
- Routing policy: JSON-mode requests go to the JSON backend; long prompts go to the long-context backend; the rest go to the short-prompt backend.
- Metrics: TTFT-like first-byte timing, p50/p95/p99 latency, output tokens/sec, success rate, route distribution, and error cases.
- Ownership: benchmark harness, observability layer, route policy, and reproducible run reports.

## Example Smoke Result

See [examples/smoke-summary.md](examples/smoke-summary.md).

