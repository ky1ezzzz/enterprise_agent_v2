"""Shared pure-ASGI utilities for headers, client IP extraction, safe JSON body peeking, and responses."""

from __future__ import annotations

import json
import re
from typing import Any

from starlette.types import Message, Receive, Scope, Send

_SAFE_REQ_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_SAFE_USER_ID_RE = re.compile(r"^[A-Za-z0-9_.@:\-]{1,128}$")


def get_header(scope: Scope, name: str) -> str | None:
    target = name.lower().encode("latin-1")
    for k, v in scope.get("headers") or []:
        if k.lower() == target:
            return v.decode("latin-1").strip()
    return None


def get_client_ip(scope: Scope) -> str:
    real_ip = get_header(scope, "x-real-ip")
    if real_ip:
        return real_ip
    xff = get_header(scope, "x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    client = scope.get("client")
    if client and len(client) >= 1:
        return str(client[0])
    return "unknown"


def sanitize_request_id(candidate: str | None) -> str | None:
    if candidate and _SAFE_REQ_ID_RE.fullmatch(candidate):
        return candidate
    return None


def sanitize_user_id(candidate: str | None) -> str | None:
    if candidate and _SAFE_USER_ID_RE.fullmatch(candidate):
        return candidate
    return None


def upsert_header(
    raw_headers: list[tuple[bytes, bytes]],
    name: str,
    value: str,
) -> list[tuple[bytes, bytes]]:
    key_lower = name.lower().encode("latin-1")
    new_headers = [(k, v) for k, v in raw_headers if k.lower() != key_lower]
    new_headers.append((key_lower, value.encode("latin-1")))
    return new_headers


async def peek_json_body(
    scope: Scope,
    receive: Receive,
    *,
    max_bytes: int = 65536,
) -> tuple[dict[str, Any] | None, Receive]:
    """Read a JSON request body once, cache it in scope, and return a replayable ASGI receive."""
    state = scope.setdefault("state", {})
    if "_cached_json_body" in state:
        return state["_cached_json_body"], receive

    method = str(scope.get("method", "")).upper()
    content_type = (get_header(scope, "content-type") or "").lower()
    if method not in ("POST", "PUT", "PATCH") or "application/json" not in content_type:
        state["_cached_json_body"] = None
        return None, receive

    chunks: list[bytes] = []
    total = 0
    more_body = True
    while more_body:
        message = await receive()
        msg_type = message.get("type")
        if msg_type == "http.disconnect":
            break
        if msg_type != "http.request":
            continue
        body_part = message.get("body", b"")
        if body_part:
            total += len(body_part)
            chunks.append(body_part)
            if total > max_bytes:
                break
        more_body = bool(message.get("more_body", False))

    full_bytes = b"".join(chunks)
    parsed: dict[str, Any] | None = None
    if full_bytes and total <= max_bytes:
        try:
            obj = json.loads(full_bytes.decode("utf-8"))
            if isinstance(obj, dict):
                parsed = obj
        except Exception:
            parsed = None

    state["_cached_json_body"] = parsed

    sent = False

    async def replay_receive() -> Message:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": full_bytes, "more_body": more_body}
        return await receive()

    return parsed, replay_receive


async def send_json_response(
    send: Send,
    status_code: int,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    raw_headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json; charset=utf-8"),
        (b"content-length", str(len(body)).encode("latin-1")),
    ]
    for k, v in (headers or {}).items():
        raw_headers = upsert_header(raw_headers, k, v)
    await send({"type": "http.response.start", "status": status_code, "headers": raw_headers})
    await send({"type": "http.response.body", "body": body, "more_body": False})


async def send_sse_error_event(
    send: Send,
    *,
    code: str,
    message: str,
    request_id: str,
) -> None:
    payload = json.dumps(
        {"code": code, "message": message, "request_id": request_id},
        ensure_ascii=False,
    )
    chunk = f"event: error\ndata: {payload}\n\n".encode("utf-8")
    await send({"type": "http.response.body", "body": chunk, "more_body": False})
