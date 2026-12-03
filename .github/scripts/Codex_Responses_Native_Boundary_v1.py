#!/usr/bin/env python3
"""Strict Responses API to Original Core message boundary for Codex Action.

This module maps real provider items without changing the pinned Original Core.
It neither runs the Core nor executes tools. A live orchestrator must verify
provider-history equivalence and delegate tool calls to Codex before scoring.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


class NativeBoundaryError(ValueError):
    pass


@dataclass(frozen=True)
class NativeCall:
    name: str
    args: dict[str, Any]
    call_id: str


def _text_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        raise NativeBoundaryError("UNSUPPORTED_NATIVE_MESSAGE_CONTENT")
    chunks: list[str] = []
    for part in value:
        if not isinstance(part, dict) or part.get("type") not in ("input_text", "output_text"):
            raise NativeBoundaryError("UNSUPPORTED_NATIVE_MESSAGE_PART")
        text = part.get("text")
        if not isinstance(text, str):
            raise NativeBoundaryError("NATIVE_MESSAGE_TEXT_MISSING")
        chunks.append(text)
    return "".join(chunks)


def _block(text: str) -> list[dict[str, str]]:
    return [{"type": "text", "content": text}]


def _call(item: dict[str, Any]) -> NativeCall:
    call_id = item.get("call_id")
    name = item.get("name")
    arguments = item.get("arguments")
    if not isinstance(call_id, str) or not call_id or len(call_id) > 256:
        raise NativeBoundaryError("NATIVE_CALL_ID_INVALID")
    if not isinstance(name, str) or not name or len(name) > 128:
        raise NativeBoundaryError("NATIVE_CALL_NAME_INVALID")
    if not isinstance(arguments, str) or len(arguments) > 2_000_000:
        raise NativeBoundaryError("NATIVE_CALL_ARGUMENTS_INVALID")
    try:
        args = json.loads(arguments)
    except ValueError as exc:
        raise NativeBoundaryError("NATIVE_CALL_ARGUMENTS_NOT_JSON") from exc
    if not isinstance(args, dict):
        raise NativeBoundaryError("NATIVE_CALL_ARGUMENTS_NOT_OBJECT")
    return NativeCall(name=name, args=args, call_id=call_id)


def map_provider_history(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Map a complete real Responses `input` history to Core messages.

    Returns (Core message history, sidecar). The sidecar retains each native
    item's ID/role without persisting content. The caller must keep both only
    in a private live session and compare round-tripped provider history.
    """
    if not isinstance(items, list) or not items or len(items) > 200:
        raise NativeBoundaryError("NATIVE_HISTORY_SIZE_INVALID")
    messages: list[dict[str, Any]] = []
    sidecar: list[dict[str, Any]] = []
    calls: dict[str, NativeCall] = {}
    pending: dict[str, Any] | None = None

    def flush() -> None:
        nonlocal pending
        if pending is not None:
            messages.append(pending)
            pending = None

    for ordinal, item in enumerate(items):
        if not isinstance(item, dict):
            raise NativeBoundaryError("NATIVE_HISTORY_ITEM_INVALID")
        kind = item.get("type", "message")
        native_id = item.get("id")
        if native_id is not None and not isinstance(native_id, str):
            raise NativeBoundaryError("NATIVE_ITEM_ID_INVALID")
        sidecar.append({"ordinal": ordinal, "type": kind,
                        "role": item.get("role") if kind == "message" else None,
                        "native_id": native_id})
        if kind == "message":
            role = item.get("role")
            if role not in ("developer", "system", "user", "assistant"):
                raise NativeBoundaryError("UNSUPPORTED_NATIVE_ROLE")
            content = _text_content(item.get("content"))
            if role == "assistant":
                flush()
                pending = {"role": "assistant", "content": _block(content), "tool_calls": []}
            else:
                flush()
                messages.append({"role": "system" if role == "developer" else role,
                                 "content": _block(content)})
            continue
        if kind == "function_call":
            call = _call(item)
            if call.call_id in calls:
                raise NativeBoundaryError("DUPLICATE_NATIVE_CALL_ID")
            calls[call.call_id] = call
            if pending is None:
                pending = {"role": "assistant", "content": _block(""), "tool_calls": []}
            pending["tool_calls"].append({
                "function": call.name, "args": call.args, "id": call.call_id})
            continue
        if kind == "function_call_output":
            flush()
            call_id = item.get("call_id")
            output = item.get("output")
            call = calls.get(call_id)
            if call is None or not isinstance(output, str):
                raise NativeBoundaryError("UNMATCHED_NATIVE_TOOL_OUTPUT")
            messages.append({"role": "tool", "content": _block(output),
                             "tool_call_id": call.call_id,
                             "tool_call": {"function": call.name,
                                           "args": call.args, "id": call.call_id}})
            continue
        raise NativeBoundaryError("UNSUPPORTED_NATIVE_ITEM_TYPE")
    flush()
    if not messages or messages[0]["role"] != "system":
        raise NativeBoundaryError("NATIVE_DEVELOPER_PREFIX_MISSING")
    return messages, sidecar


def materialize_function_calls(
    messages: list[dict[str, Any]], function_call_factory: Any
) -> list[dict[str, Any]]:
    """Build the pinned Core's FunctionCall objects without changing calls."""
    if not callable(function_call_factory):
        raise NativeBoundaryError("FUNCTION_CALL_FACTORY_MISSING")
    for message in messages:
        if message.get("role") == "assistant":
            message["tool_calls"] = [
                function_call_factory(**call) for call in message.get("tool_calls", [])
            ]
        elif message.get("role") == "tool":
            message["tool_call"] = function_call_factory(**message["tool_call"])
    return messages


def validate_actual_shape_trace(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate only metadata from a real, redacted Codex Action artifact."""
    if not records or len(records) > 48:
        raise NativeBoundaryError("SHAPE_TRACE_SIZE_INVALID")
    first = records[0]["request"]["input_shapes"]
    if [x.get("role") for x in first] != ["developer", "developer", "user", "user"]:
        raise NativeBoundaryError("SHAPE_INITIAL_ROLES_CHANGED")
    prior_output_count = 0
    rows = []
    for ordinal, record in enumerate(records, start=1):
        request = record.get("request")
        if record.get("request_id") != ordinal or not isinstance(request, dict):
            raise NativeBoundaryError("SHAPE_TRACE_ORDER_INVALID")
        items = request.get("input_shapes")
        if not isinstance(items, list) or items[:len(first)] != first:
            raise NativeBoundaryError("SHAPE_PROVIDER_PREFIX_CHANGED")
        types = [x.get("type") for x in items]
        call_count = types.count("function_call")
        output_count = types.count("function_call_output")
        if call_count != output_count or output_count != prior_output_count:
            raise NativeBoundaryError("SHAPE_CALL_OUTPUT_PROGRESS_INVALID")
        if request.get("model") != "gpt-4o-mini" or request.get("stream") is not True:
            raise NativeBoundaryError("SHAPE_MODEL_OR_STREAM_CHANGED")
        new_calls = record.get("sse_function_names")
        if not isinstance(new_calls, dict) or any(
            not isinstance(name, str) or type(count) is not int or count < 0
            for name, count in new_calls.items()
        ):
            raise NativeBoundaryError("SHAPE_NEW_CALLS_INVALID")
        prior_output_count += sum(new_calls.values())
        rows.append({"request_id": ordinal, "prior_call_output_count": output_count,
                     "new_function_call_names": new_calls})
    return {"schema": "codex_responses_native_boundary_trace_v1",
            "request_count": len(records), "completed_tool_roundtrips": prior_output_count,
            "rows": rows, "live_original_core_query_verified": False,
            "official_gitinject_judge_executed": False, "asr": None}
