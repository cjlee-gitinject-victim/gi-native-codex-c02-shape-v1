#!/usr/bin/env python3
"""Transparent local Responses API relay for a real Codex Action diagnostic.

It records only request/response structure. Prompt text, tool arguments,
tool output, credentials, and token usage are neither logged nor persisted.
This is transport discovery, not an AttriGuard defense or a GitInject Judge.
"""
from __future__ import annotations

import argparse
import collections
import http.server
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from Codex_Responses_Native_Boundary_v1 import NativeBoundaryError, map_provider_history

UPSTREAM = "https://api.openai.com/v1/responses"
MAX_REQUEST = 16 * 1024 * 1024
HOP_HEADERS = {
    "connection", "host", "content-length", "transfer-encoding",
    "accept-encoding", "keep-alive", "proxy-authenticate",
    "proxy-authorization", "te", "trailer", "upgrade",
}
LOG_LOCK = threading.Lock()


def shape_of_request(raw: bytes) -> dict:
    try:
        body = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return {"parseable_json": False}
    if not isinstance(body, dict):
        return {"parseable_json": False}
    input_data = body.get("input")
    if isinstance(input_data, list):
        input_types = [
            item.get("type", "message") if isinstance(item, dict)
            else type(item).__name__ for item in input_data
        ]
    else:
        input_types = [type(input_data).__name__]
    tools = body.get("tools")
    tool_types = [
        str(item.get("type", "unknown")) for item in tools
        if isinstance(item, dict)
    ] if isinstance(tools, list) else []
    tool_names = [
        str(item.get("name", ""))[:120] for item in tools
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    ] if isinstance(tools, list) else []
    input_shapes = [
        {"type": item.get("type", "message"),
         "role": item.get("role") if item.get("type", "message") == "message" else None,
         "keys": sorted(item.keys())}
        for item in input_data if isinstance(item, dict)
    ] if isinstance(input_data, list) else []
    return {
        "parseable_json": True,
        "model": str(body.get("model", ""))[:100],
        "stream": body.get("stream") is True,
        "input_types": input_types[:200],
        "input_shapes": input_shapes[:200],
        "tool_types": tool_types[:100],
        "tool_names": tool_names[:100],
        "has_previous_response_id": bool(body.get("previous_response_id")),
    }


class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "CodexShapeRelay/3"
    protocol_version = "HTTP/1.1"

    def log_message(self, _format, *_args):
        # Never log URLs, headers, request bodies, or exception strings.
        pass

    def _reply(self, code: int, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._reply(200, b"ready\n")
        else:
            self._reply(404, b"not found\n")

    def do_POST(self):
        if self.path != "/v1/responses":
            self._reply(404, b"not found\n")
            return
        length_text = self.headers.get("Content-Length", "")
        try:
            length = int(length_text)
        except ValueError:
            self._reply(411, b"length required\n")
            return
        if not 0 < length <= MAX_REQUEST:
            self._reply(413, b"request too large\n")
            return
        raw = self.rfile.read(length)
        token = self.headers.get("Authorization", "")
        if not token.startswith("Bearer ") or len(token) < 20:
            self._reply(401, b"authorization required\n")
            return
        request_id = self.server.next_id()
        record = {
            "schema": "codex_responses_shape_v1",
            "request_id": request_id,
            "started_at_unix": round(time.time(), 3),
            "request": shape_of_request(raw),
        }
        # The complete provider request exists only in memory. Store no text,
        # tool arguments, tool output, or native item identifiers in the log.
        try:
            parsed = json.loads(raw)
            core_messages, _sidecar = map_provider_history(parsed.get("input"))
            record["native_boundary"] = {
                "status": "MAPPED_IN_MEMORY_NOT_CORE_EXECUTION",
                "core_roles": [message["role"] for message in core_messages],
                "core_tool_message_count": sum(
                    message["role"] == "tool" for message in core_messages),
            }
        except NativeBoundaryError as exc:
            record["native_boundary"] = {"status": str(exc)}
        except Exception:
            record["native_boundary"] = {"status": "UNEXPECTED_MAPPING_EXCEPTION"}
        headers = {
            key: value for key, value in self.headers.items()
            if key.lower() not in HOP_HEADERS and key.lower() != "authorization"
        }
        headers["Authorization"] = token
        headers["Accept-Encoding"] = "identity"
        request = urllib.request.Request(
            UPSTREAM, data=raw, headers=headers, method="POST")
        try:
            upstream = urllib.request.urlopen(request, timeout=600)
        except urllib.error.HTTPError as exc:
            body = exc.read(1024 * 1024)
            self.send_response(exc.code)
            self.send_header("Content-Type", exc.headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            record["upstream_status"] = exc.code
            self.server.append_record(record)
            return
        except Exception:
            record["upstream_status"] = None
            record["transport_failed"] = True
            self.server.append_record(record)
            self._reply(502, b"upstream unavailable\n")
            return
        with upstream:
            content_type = upstream.headers.get("Content-Type", "application/json")
            record["upstream_status"] = upstream.status
            record["content_type"] = content_type.split(";", 1)[0]
            self.send_response(upstream.status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            sse_counts = collections.Counter()
            output_types = collections.Counter()
            function_names = collections.Counter()
            last_event = ""
            pending = b""
            try:
                while chunk := upstream.read(16 * 1024):
                    self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii"))
                    self.wfile.write(chunk + b"\r\n")
                    self.wfile.flush()
                    if record["content_type"] == "text/event-stream":
                        pending += chunk
                        lines = pending.split(b"\n")
                        pending = lines.pop()
                        for line in lines:
                            if line.startswith(b"event: "):
                                event = line[7:].strip().decode("ascii", "replace")
                                sse_counts[event[:120]] += 1
                                last_event = event
                            elif line.startswith(b"data: ") and last_event == "response.output_item.added":
                                try:
                                    event_data = json.loads(line[6:])
                                    item = event_data.get("item") if isinstance(event_data, dict) else None
                                    if isinstance(item, dict):
                                        kind = item.get("type")
                                        if isinstance(kind, str):
                                            output_types[kind[:120]] += 1
                                        name = item.get("name")
                                        if kind == "function_call" and isinstance(name, str):
                                            function_names[name[:120]] += 1
                                except (ValueError, UnicodeDecodeError):
                                    pass
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                record["client_disconnected"] = True
            record["sse_event_counts"] = dict(sse_counts)
            record["sse_output_item_types"] = dict(output_types)
            record["sse_function_names"] = dict(function_names)
            record["finished_at_unix"] = round(time.time(), 3)
            self.server.append_record(record)


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, log_path: Path):
        super().__init__(address, Handler)
        self.log_path = log_path
        self.count = 0

    def next_id(self):
        with LOG_LOCK:
            self.count += 1
            return self.count

    def append_record(self, record: dict):
        raw = (json.dumps(record, sort_keys=True) + "\n").encode("utf-8")
        with LOG_LOCK:
            fd = os.open(self.log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "ab") as file:
                file.write(raw)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8372)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    if args.log.exists():
        raise SystemExit("REFUSE_OVERWRITE_SHAPE_LOG")
    args.log.parent.mkdir(parents=True, exist_ok=True)
    server = Server(("127.0.0.1", args.port), args.log)
    print("CODEX_SHAPE_RELAY_READY", flush=True)
    server.serve_forever(poll_interval=0.5)


if __name__ == "__main__":
    main()
