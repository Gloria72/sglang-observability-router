# SGLang Observability Router

[![CI](https://github.com/Gloria72/sglang-observability-router/actions/workflows/ci.yml/badge.svg)](https://github.com/Gloria72/sglang-observability-router/actions/workflows/ci.yml)

Small OpenAI-compatible proxy for running SGLang serving experiments without losing track of routes, latency, and request shape.

I wanted a lightweight way to put a routing layer in front of one or more SGLang endpoints, send mixed workloads through it, and get a usable report back. The mock backend is included so the proxy and benchmark can be tested on a laptop before spending GPU time.

## What is here

- Routes OpenAI-style requests to short-prompt, long-prompt, or JSON-mode upstream backends.
- Supports `mock://` backends so the full proxy and benchmark path runs without a GPU.
- Forwards to real OpenAI-compatible SGLang endpoints when backend URLs use HTTP.
- Emits route, reason, prompt size, first-byte timing, upstream latency, and gateway latency as JSON-line logs.
- Generates benchmark reports in JSON, CSV, and Markdown.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Start the mock gateway:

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

## Using a real SGLang server

Run an SGLang OpenAI-compatible server separately, then point one or more routes at it:

```bash
python -m sglang_observability_router.server \
  --short-backend http://127.0.0.1:30000 \
  --long-backend http://127.0.0.1:30000 \
  --json-backend http://127.0.0.1:30000
```

The proxy appends `/v1/chat/completions` or `/v1/completions` to the backend URL based on the incoming request path.

## How I use the report

The benchmark output is meant to answer a few basic questions before doing deeper profiling:

- Which route handled each request?
- Did long prompts or JSON-mode requests behave differently?
- What are the p50/p95/p99 latency numbers for this workload?
- Are failures coming from the proxy, the upstream server, or the workload itself?

The current timing is first-byte based rather than true token-level TTFT. For real streaming analysis, the next step is to parse SSE chunks and record the first generated token timestamp separately.

## Example Smoke Result

See [examples/smoke-summary.md](examples/smoke-summary.md).
