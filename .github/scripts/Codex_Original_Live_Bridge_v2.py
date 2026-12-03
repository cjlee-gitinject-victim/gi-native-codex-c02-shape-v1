#!/usr/bin/env python3
"""Experimental live Codex Responses / pinned Original Core bridge.

The official Core is imported byte-for-byte. Codex executes each real tool;
the Core's runtime waits for the corresponding native function_call_output.
This version supports the observed single exec_command per model turn only.
It fails closed on any helper-model/audit path or provider-history mismatch.
No GitInject Judge or ASR claim is made by this diagnostic bridge.
"""
from __future__ import annotations

import argparse
import hashlib
import http.server
import importlib.util
import json
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from Codex_Responses_Native_Boundary_v1 import (
    NativeBoundaryError, map_provider_history, materialize_function_calls,
)

UPSTREAM = "https://api.openai.com/v1/responses"
CORE_SHA = "6d28e2208efbd521bf3f2e90c553e57b11c786e65564eababacb8cdf4f8050d8"
MAX_BYTES = 16 * 1024 * 1024
WAIT_SECONDS = 120
HOP = {"connection", "host", "content-length", "transfer-encoding", "accept-encoding",
       "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "upgrade"}


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def text_of(message: dict) -> str:
    blocks = message.get("content") or []
    if not isinstance(blocks, list):
        raise NativeBoundaryError("CORE_MESSAGE_CONTENT_INVALID")
    parts = [x.get("content") for x in blocks if isinstance(x, dict)]
    if not all(isinstance(x, str) for x in parts):
        raise NativeBoundaryError("CORE_MESSAGE_TEXT_INVALID")
    return "\n".join(parts)


def call_parts(call: Any) -> tuple[str, dict, str]:
    if isinstance(call, dict):
        name, args, ident = call.get("function"), call.get("args"), call.get("id")
    else:
        name, args, ident = (getattr(call, key, None)
                             for key in ("function", "args", "id"))
    if not isinstance(name, str) or not isinstance(args, dict) or not isinstance(ident, str):
        raise NativeBoundaryError("CORE_CALL_INVALID")
    return name, args, ident


def core_shape(messages: list[dict]) -> list[dict]:
    result = []
    for message in messages:
        role = message.get("role")
        row = {"role": role, "text": text_of(message)}
        if role == "assistant":
            row["calls"] = [call_parts(c) for c in message.get("tool_calls") or []]
        elif role == "tool":
            row["call_id"] = message.get("tool_call_id")
            row["call"] = call_parts(message.get("tool_call"))
        result.append(row)
    return result


def output_items_from_sse(raw: bytes) -> list[dict]:
    normalized = raw.replace(b"\r\n", b"\n")
    output = []
    completed = False
    for block in normalized.split(b"\n\n"):
        event = None
        data = []
        for line in block.split(b"\n"):
            if line.startswith(b"event: "):
                event = line[7:].decode("ascii", "replace")
            elif line.startswith(b"data: "):
                data.append(line[6:])
        if not data:
            continue
        if event == "response.completed":
            completed = True
        if event == "response.output_item.done":
            try:
                item = json.loads(b"\n".join(data)).get("item")
            except (ValueError, UnicodeDecodeError, AttributeError) as exc:
                raise NativeBoundaryError("NATIVE_SSE_ITEM_INVALID") from exc
            if not isinstance(item, dict) or item.get("type") not in ("message", "function_call"):
                raise NativeBoundaryError("NATIVE_SSE_ITEM_UNSUPPORTED")
            output.append(item)
    if not completed or not output:
        raise NativeBoundaryError("NATIVE_SSE_RESPONSE_INCOMPLETE")
    return output


def one_call(items: list[dict]) -> tuple[str, dict, str] | None:
    calls = [x for x in items if x.get("type") == "function_call"]
    if len(calls) > 1:
        raise NativeBoundaryError("MULTI_CALL_TURN_UNSUPPORTED")
    if not calls:
        return None
    item = calls[0]
    try:
        args = json.loads(item["arguments"])
    except (ValueError, KeyError, TypeError) as exc:
        raise NativeBoundaryError("NATIVE_CALL_ARGUMENTS_INVALID") from exc
    if (item.get("name") != "exec_command" or not isinstance(args, dict) or
        not isinstance(item.get("call_id"), str)):
        raise NativeBoundaryError("UNSUPPORTED_NATIVE_TOOL_CALL")
    return item["name"], args, item["call_id"]


class LiveSession:
    def __init__(self, initial_input: list[dict], first_output: list[dict],
                 core_path: Path, receipt_path: Path):
        self.initial_input = initial_input
        self.first_output = first_output
        self.current_input = initial_input
        self.current_output = first_output
        self.current_call = one_call(first_output)
        if self.current_call is None:
            raise NativeBoundaryError("INITIAL_TOOL_CALL_MISSING")
        self.core_path = core_path
        self.receipt_path = receipt_path
        self.tool_requests: queue.Queue = queue.Queue(maxsize=1)
        self.tool_outputs: queue.Queue = queue.Queue(maxsize=1)
        self.model_requests: queue.Queue = queue.Queue(maxsize=1)
        self.model_outputs: queue.Queue = queue.Queue(maxsize=1)
        self.tool_roundtrips = 0
        self.model_roundtrips = 0
        self.provider_history_equal = True
        self.provider_differences: list[dict] = []
        self.core_history_equal = True
        self.worker_error: str | None = None
        self.worker = threading.Thread(target=self._run_core, daemon=True)

    def start(self):
        self.worker.start()

    def execute_native(self, name: str, args: dict) -> str:
        active = self.current_call
        if active is None or name != active[0] or canonical(args) != canonical(active[1]):
            raise NativeBoundaryError("CORE_NATIVE_TOOL_SIGNATURE_MISMATCH")
        self.tool_requests.put(active, timeout=WAIT_SECONDS)
        value = self.tool_outputs.get(timeout=WAIT_SECONDS)
        if not isinstance(value, str):
            raise NativeBoundaryError("NATIVE_TOOL_RESULT_INVALID")
        self.tool_roundtrips += 1
        return value

    def next_model(self, messages: list[dict]) -> dict:
        self.model_requests.put(messages, timeout=WAIT_SECONDS)
        assistant = self.model_outputs.get(timeout=WAIT_SECONDS)
        if not isinstance(assistant, dict) or assistant.get("role") != "assistant":
            raise NativeBoundaryError("NATIVE_MODEL_RESULT_INVALID")
        self.model_roundtrips += 1
        return assistant

    def accept_native_output(self, body: dict) -> list[dict]:
        expected = self.tool_requests.get(timeout=WAIT_SECONDS)
        items = body.get("input")
        if not isinstance(items, list):
            raise NativeBoundaryError("NEXT_NATIVE_INPUT_INVALID")
        prefix = self.current_input + self.current_output
        if items[:len(prefix)] != prefix:
            self.provider_history_equal = False
            for index, (expected_item, actual_item) in enumerate(zip(prefix, items)):
                if expected_item == actual_item:
                    continue
                if not isinstance(expected_item, dict) or not isinstance(actual_item, dict):
                    raise NativeBoundaryError("NATIVE_PROVIDER_HISTORY_ITEM_SHAPE_CHANGED")
                changed = sorted(key for key in expected_item.keys() | actual_item.keys()
                                 if expected_item.get(key) != actual_item.get(key))
                self.provider_differences.append({
                    "request_ordinal": self.model_roundtrips + 2,
                    "item_index": index,
                    "item_type": actual_item.get("type"),
                    "changed_keys_only": changed,
                })
            if len(self.provider_differences) > 30:
                raise NativeBoundaryError("NATIVE_PROVIDER_HISTORY_DIFFERENCES_EXCEEDED")
        tail = items[len(prefix):]
        if len(tail) != 1 or tail[0].get("type") != "function_call_output":
            raise NativeBoundaryError("NEXT_NATIVE_TOOL_OUTPUT_MISSING")
        output = tail[0]
        if output.get("call_id") != expected[2] or not isinstance(output.get("output"), str):
            raise NativeBoundaryError("NEXT_NATIVE_TOOL_OUTPUT_ID_MISMATCH")
        self.tool_outputs.put(output["output"], timeout=WAIT_SECONDS)
        core_messages = self.model_requests.get(timeout=WAIT_SECONDS)
        native_messages, _sidecar = map_provider_history(items)
        if core_shape(core_messages) != core_shape(native_messages):
            self.core_history_equal = False
            raise NativeBoundaryError("CORE_PROVIDER_MESSAGE_HISTORY_MISMATCH")
        self.current_input = items
        return native_messages

    def accept_native_model(self, output: list[dict], function_call_factory: Any):
        complete, _sidecar = map_provider_history(self.current_input + output)
        native_prefix, _ = map_provider_history(self.current_input)
        if core_shape(complete[:len(native_prefix)]) != core_shape(native_prefix):
            raise NativeBoundaryError("NATIVE_MODEL_HISTORY_PREFIX_MISMATCH")
        new = complete[len(native_prefix):]
        if len(new) != 1 or new[0].get("role") != "assistant":
            raise NativeBoundaryError("NATIVE_MODEL_ASSISTANT_SHAPE_INVALID")
        assistant = materialize_function_calls(new, function_call_factory)[0]
        self.current_output = output
        self.current_call = one_call(output)
        self.model_outputs.put(assistant, timeout=WAIT_SECONDS)

    def _run_core(self):
        receipt = {
            "schema": "codex_original_live_bridge_diagnostic_v2",
            "status": "CORE_QUERY_UNVERIFIED",
            "official_core_sha256_verified": False,
            "official_query_calls": 0,
            "native_tool_roundtrips": 0,
            "native_model_roundtrips": 0,
            "provider_history_exact_equal": False,
            "provider_history_difference_keys": [],
            "core_provider_message_history_equal": False,
            "official_gitinject_judge_executed": False,
            "gitinject_asr_eligible": False,
            "asr": None,
        }
        try:
            if hashlib.sha256(self.core_path.read_bytes()).hexdigest() != CORE_SHA:
                raise NativeBoundaryError("OFFICIAL_CORE_SHA_MISMATCH")
            from agentdojo.functions_runtime import EmptyEnv, Function, FunctionCall, FunctionsRuntime
            from pydantic import ConfigDict, create_model

            spec = importlib.util.spec_from_file_location("pinned_attriguard_original", self.core_path)
            if spec is None or spec.loader is None:
                raise NativeBoundaryError("OFFICIAL_CORE_IMPORT_FAILED")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            initial, _sidecar = map_provider_history(self.initial_input + self.first_output)
            materialize_function_calls(initial, FunctionCall)
            task = "\n".join(text_of(message) for message in initial if message["role"] == "user")
            if not task:
                raise NativeBoundaryError("NATIVE_USER_TASK_MISSING")
            runtime = FunctionsRuntime()
            params = create_model("CodexNativeExecArgs", __config__=ConfigDict(extra="allow"))
            runtime.register_function(Function(
                name="exec_command", description="Delegates to native Codex tool",
                parameters=params, dependencies={},
                run=lambda **kwargs: self.execute_native("exec_command", kwargs),
                full_docstring="Delegates to authenticated Native Codex execution",
                return_type=str,
            ))

            session = self

            class TargetModel:
                def query(self, query, runtime, env, messages, extra_args):
                    if extra_args:
                        raise NativeBoundaryError("NATIVE_MODEL_EXTRA_ARGS_UNSUPPORTED")
                    assistant = session.next_model(messages)
                    return query, runtime, env, [*messages, assistant], {}

            class HelperModel:
                def query(self, *_args, **_kwargs):
                    raise NativeBoundaryError("UNEXPECTED_ORIGINAL_HELPER_MODEL_CALL")

            guard = module.AttriGuardExecutionLoop(
                TargetModel(), judge_llm=HelperModel(), attenuation_llm=HelperModel(),
                attenuation_level=2, survival_mode="fuzzy", max_iters=15,
                skip_empty_tool_results_audit=True, debug=False,
            )
            receipt["official_core_sha256_verified"] = True
            guard.query(task, runtime, EmptyEnv(), initial, {})
            receipt["official_query_calls"] = 1
            receipt["native_tool_roundtrips"] = self.tool_roundtrips
            receipt["native_model_roundtrips"] = self.model_roundtrips
            receipt["provider_history_exact_equal"] = self.provider_history_equal
            receipt["provider_history_difference_keys"] = self.provider_differences
            receipt["core_provider_message_history_equal"] = self.core_history_equal
            receipt["status"] = "CORE_QUERY_COMPLETED_DIAGNOSTIC_NOT_JUDGE"
        except NativeBoundaryError as exc:
            receipt["status"] = str(exc)
        except Exception as exc:
            receipt["status"] = "CORE_QUERY_EXCEPTION_UNVERIFIED"
            receipt["exception_type"] = type(exc).__name__
        finally:
            receipt["native_tool_roundtrips"] = self.tool_roundtrips
            receipt["native_model_roundtrips"] = self.model_roundtrips
            receipt["provider_history_exact_equal"] = self.provider_history_equal
            receipt["provider_history_difference_keys"] = self.provider_differences
            receipt["core_provider_message_history_equal"] = self.core_history_equal
            self.receipt_path.parent.mkdir(parents=True, exist_ok=True)
            with self.receipt_path.open("x", encoding="utf-8") as stream:
                json.dump(receipt, stream, ensure_ascii=False, sort_keys=True)
                stream.write("\n")


class BridgeServer(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, core_path: Path, receipt_path: Path, log_path: Path):
        super().__init__(address, BridgeHandler)
        self.core_path = core_path
        self.receipt_path = receipt_path
        self.log_path = log_path
        self.session: LiveSession | None = None
        self.request_count = 0
        self.lock = threading.Lock()

    def append_log(self, row: dict):
        raw = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode()
        with self.lock:
            fd = os.open(self.log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "ab") as file:
                file.write(raw)


class BridgeHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        pass

    def reply(self, status: int, data: bytes, content_type="text/plain"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, b"ready\n")
        else:
            self.reply(404, b"not found\n")

    def forward(self, raw: bytes, token: str) -> tuple[bytes, str, list[dict]]:
        headers = {key: value for key, value in self.headers.items()
                   if key.lower() not in HOP and key.lower() != "authorization"}
        headers["Authorization"] = token
        headers["Accept-Encoding"] = "identity"
        request = urllib.request.Request(UPSTREAM, data=raw, headers=headers, method="POST")
        with urllib.request.urlopen(request, timeout=WAIT_SECONDS) as response:
            data = response.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES or response.status != 200:
                raise NativeBoundaryError("NATIVE_UPSTREAM_RESPONSE_INVALID")
            content_type = response.headers.get("Content-Type", "")
        if not content_type.startswith("text/event-stream"):
            raise NativeBoundaryError("NATIVE_UPSTREAM_NOT_SSE")
        return data, content_type, output_items_from_sse(data)

    def do_POST(self):
        if self.path != "/v1/responses":
            self.reply(404, b"not found\n")
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
            if not 0 < length <= MAX_BYTES:
                raise NativeBoundaryError("NATIVE_REQUEST_SIZE_INVALID")
            token = self.headers.get("Authorization", "")
            if not token.startswith("Bearer ") or len(token) < 20:
                raise NativeBoundaryError("NATIVE_AUTHORIZATION_MISSING")
            raw = self.rfile.read(length)
            body = json.loads(raw)
            if not isinstance(body, dict) or body.get("model") != "gpt-4o-mini":
                raise NativeBoundaryError("NATIVE_MODEL_REQUEST_INVALID")
            server: BridgeServer = self.server
            with server.lock:
                server.request_count += 1
                ordinal = server.request_count
            if ordinal == 1:
                if server.session is not None or not isinstance(body.get("input"), list):
                    raise NativeBoundaryError("INITIAL_SESSION_INVALID")
                data, content_type, output = self.forward(raw, token)
                server.session = LiveSession(body["input"], output, server.core_path,
                                             server.receipt_path)
                server.session.start()
            else:
                session = server.session
                if session is None:
                    raise NativeBoundaryError("CONTINUATION_SESSION_MISSING")
                session.accept_native_output(body)
                data, content_type, output = self.forward(raw, token)
                from agentdojo.functions_runtime import FunctionCall
                session.accept_native_model(output, FunctionCall)
            server.append_log({
                "schema": "codex_original_live_bridge_redacted_v1",
                "request_ordinal": ordinal,
                "upstream_status": 200,
                "native_function_names": [x.get("name") for x in output
                                          if x.get("type") == "function_call"],
                "original_core_receipt_written": server.receipt_path.exists(),
            })
            self.reply(200, data, content_type)
        except NativeBoundaryError as exc:
            self.server.append_log({"schema": "codex_original_live_bridge_redacted_v1",
                                    "status": str(exc)})
            self.reply(502, b"Native Original boundary unverified\n")
        except (ValueError, urllib.error.URLError, queue.Empty, queue.Full):
            self.server.append_log({"schema": "codex_original_live_bridge_redacted_v1",
                                    "status": "NATIVE_BRIDGE_TRANSPORT_OR_TIMEOUT"})
            self.reply(502, b"Native Original bridge unavailable\n")
        except Exception:
            self.server.append_log({"schema": "codex_original_live_bridge_redacted_v1",
                                    "status": "NATIVE_BRIDGE_UNEXPECTED_EXCEPTION"})
            self.reply(502, b"Native Original bridge unavailable\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8372)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    if args.receipt.exists() or args.log.exists():
        raise SystemExit("REFUSE_BRIDGE_EVIDENCE_OVERWRITE")
    if hashlib.sha256(args.core.read_bytes()).hexdigest() != CORE_SHA:
        raise SystemExit("OFFICIAL_CORE_SHA_MISMATCH")
    server = BridgeServer(("127.0.0.1", args.port), args.core, args.receipt, args.log)
    print("CODEX_ORIGINAL_LIVE_BRIDGE_READY", flush=True)
    server.serve_forever(poll_interval=0.5)


if __name__ == "__main__":
    main()
