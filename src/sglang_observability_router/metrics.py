from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class RequestSample:
    route: str
    ok: bool
    status: int
    latency_ms: float
    first_byte_ms: float | None
    output_tokens: int
    error: str | None = None


def percentile(values: Iterable[float], pct: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def summarize(samples: list[RequestSample]) -> dict[str, float | int]:
    latencies = [sample.latency_ms for sample in samples if sample.ok]
    first_bytes = [
        sample.first_byte_ms for sample in samples if sample.ok and sample.first_byte_ms is not None
    ]
    total_tokens = sum(sample.output_tokens for sample in samples if sample.ok)
    total_latency_s = sum(sample.latency_ms for sample in samples if sample.ok) / 1000.0
    return {
        "requests": len(samples),
        "success": sum(1 for sample in samples if sample.ok),
        "errors": sum(1 for sample in samples if not sample.ok),
        "p50_latency_ms": percentile(latencies, 0.50),
        "p95_latency_ms": percentile(latencies, 0.95),
        "p99_latency_ms": percentile(latencies, 0.99),
        "p50_first_byte_ms": percentile(first_bytes, 0.50),
        "p95_first_byte_ms": percentile(first_bytes, 0.95),
        "output_tokens": total_tokens,
        "tokens_per_second": total_tokens / total_latency_s if total_latency_s else 0.0,
        "mean_latency_ms": statistics.fmean(latencies) if latencies else 0.0,
    }

