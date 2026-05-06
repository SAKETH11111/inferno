from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class FakeServer(ThreadingHTTPServer):
    mode: str
    prompt_counts: dict[tuple[str, int, int], int]


def fake_text(server: FakeServer, payload: dict[str, Any]) -> str:
    prompt = payload.get("prompt", "")
    if not prompt and isinstance(payload.get("messages"), list):
        prompt = "\n".join(
            str(message.get("content", ""))
            for message in payload["messages"]
            if isinstance(message, dict)
        )
    max_tokens = int(payload.get("max_tokens") or 1)
    seed = int(payload.get("seed") or 0)
    response_format = payload.get("response_format")
    if server.mode == "structured_valid" and response_format:
        return '{"id":"ABC-1234","status":"done","scores":[1,2,3]}'
    if server.mode == "structured_invalid" and response_format:
        return '{"id":"bad","status":"unknown","scores":[10]}'
    if server.mode == "nopc":
        return "7" * max_tokens
    if server.mode == "pc":
        key = (prompt, max_tokens, seed)
        count = server.prompt_counts.get(key, 0) + 1
        server.prompt_counts[key] = count
        return ("5" if count >= 2 else "7") * max_tokens
    if server.mode == "spec_mismatch":
        return "S" * max_tokens
    if server.mode == "batch_mismatch":
        key = (prompt, max_tokens, seed)
        count = server.prompt_counts.get(key, 0) + 1
        server.prompt_counts[key] = count
        return ("B" if count == 1 else "M") * max_tokens
    return f" deterministic-response:{len(prompt)}:{payload.get('max_tokens')}:{payload.get('seed')}"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_stream(self, payload: dict, text: str, *, chat: bool = False) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        midpoint = max(1, len(text) // 2)
        for part in (text[:midpoint], text[midpoint:]):
            choice = (
                {"index": 0, "delta": {"content": part}, "finish_reason": None}
                if chat
                else {"index": 0, "text": part, "finish_reason": None}
            )
            chunk = {
                "id": "cmpl-fake",
                "object": "chat.completion.chunk" if chat else "text_completion",
                "choices": [choice],
                "model": payload.get("model", "fake-model"),
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            self.wfile.flush()
            time.sleep(0.005)
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def do_GET(self) -> None:
        if self.path == "/v1/models":
            self._send_json(200, {"object": "list", "data": [{"id": "fake-model"}]})
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path not in {"/v1/completions", "/v1/chat/completions"}:
            self._send_json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        text = fake_text(self.server, payload)
        is_chat = self.path == "/v1/chat/completions"
        if payload.get("stream"):
            self._send_stream(payload, text, chat=is_chat)
            return
        if is_chat:
            self._send_json(
                200,
                {
                    "id": "chatcmpl-fake",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }
                    ],
                    "model": payload.get("model", "fake-model"),
                },
            )
            return
        self._send_json(
            200,
            {
                "id": "cmpl-fake",
                "object": "text_completion",
                "choices": [{"index": 0, "text": text, "finish_reason": "length"}],
                "model": payload.get("model", "fake-model"),
            },
        )

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18000)
    parser.add_argument(
        "--mode",
        choices=[
            "stable",
            "pc",
            "nopc",
            "spec_mismatch",
            "structured_valid",
            "structured_invalid",
            "batch_mismatch",
        ],
        default="stable",
    )
    args = parser.parse_args()
    server = FakeServer((args.host, args.port), Handler)
    server.mode = args.mode
    server.prompt_counts = {}
    print(f"fake OpenAI-compatible server ({args.mode}) on http://{args.host}:{args.port}/v1", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
