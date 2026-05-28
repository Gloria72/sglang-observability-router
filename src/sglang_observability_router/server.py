from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .proxy import forward_request
from .routing import Backend, select_backend


class GatewayState:
    def __init__(
        self,
        *,
        short_backend: Backend,
        long_backend: Backend,
        json_backend: Backend,
        timeout_s: float,
        long_prompt_chars: int,
    ) -> None:
        self.short_backend = short_backend
        self.long_backend = long_backend
        self.json_backend = json_backend
        self.timeout_s = timeout_s
        self.long_prompt_chars = long_prompt_chars
        self.requests = 0
        self.errors = 0


def make_handler(state: GatewayState) -> type[BaseHTTPRequestHandler]:
    class GatewayHandler(BaseHTTPRequestHandler):
        server_version = "sglang-observability-router/0.1"

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/healthz":
                self._json(200, {"ok": True, "service": "sglang-observability-router"})
                return
            if self.path == "/metrics":
                self._text(
                    200,
                    "\n".join(
                        [
                            f"sglang_router_requests_total {state.requests}",
                            f"sglang_router_errors_total {state.errors}",
                            "",
                        ]
                    ),
                )
                return
            self._json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path not in {"/v1/chat/completions", "/v1/completions"}:
                self._json(404, {"error": "not found"})
                return

            started = time.perf_counter()
            payload = self._read_json()
            decision = select_backend(
                payload,
                short_backend=state.short_backend,
                long_backend=state.long_backend,
                json_backend=state.json_backend,
                long_prompt_chars=state.long_prompt_chars,
            )
            response = forward_request(
                payload,
                backend=decision.backend,
                path=self.path,
                timeout_s=state.timeout_s,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000
            state.requests += 1
            if response.status >= 400:
                state.errors += 1
            self._send_raw(
                response.status,
                response.body,
                {
                    **response.headers,
                    "x-ai-infra-route": decision.backend.name,
                    "x-ai-infra-route-reason": decision.reason,
                },
            )
            self._log_json(
                {
                    "event": "request",
                    "path": self.path,
                    "route": decision.backend.name,
                    "reason": decision.reason,
                    "prompt_chars": decision.stats.prompt_chars,
                    "prompt_words": decision.stats.prompt_words,
                    "stream": decision.stats.wants_stream,
                    "status": response.status,
                    "upstream_latency_ms": round(response.upstream_latency_ms, 3),
                    "first_byte_ms": round(response.first_byte_ms, 3),
                    "gateway_latency_ms": round(elapsed_ms, 3),
                }
            )

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("content-length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            try:
                value = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                return {}
            return value if isinstance(value, dict) else {}

        def _send_raw(self, status: int, body: bytes, headers: dict[str, str]) -> None:
            self.send_response(status)
            normalized = {key.lower(): value for key, value in headers.items()}
            self.send_header("content-type", normalized.get("content-type", "application/json"))
            self.send_header("content-length", str(len(body)))
            for key, value in normalized.items():
                if key not in {"content-type", "content-length", "transfer-encoding"}:
                    self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, body: dict[str, Any]) -> None:
            self._send_raw(status, json.dumps(body).encode("utf-8"), {"content-type": "application/json"})

        def _text(self, status: int, body: str) -> None:
            self._send_raw(status, body.encode("utf-8"), {"content-type": "text/plain; charset=utf-8"})

        def _log_json(self, record: dict[str, Any]) -> None:
            print(json.dumps(record, sort_keys=True), file=sys.stderr, flush=True)

    return GatewayHandler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OpenAI-compatible routing proxy for SGLang-style serving.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--short-backend", default="mock://short")
    parser.add_argument("--long-backend", default="mock://long")
    parser.add_argument("--json-backend", default="mock://json")
    parser.add_argument("--timeout-s", type=float, default=60.0)
    parser.add_argument("--long-prompt-chars", type=int, default=1200)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    state = GatewayState(
        short_backend=Backend("short", args.short_backend),
        long_backend=Backend("long", args.long_backend),
        json_backend=Backend("json", args.json_backend),
        timeout_s=args.timeout_s,
        long_prompt_chars=args.long_prompt_chars,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"sglang router listening on http://{args.host}:{args.port}", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

