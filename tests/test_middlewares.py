"""Comprehensive tests for FastAPI pure ASGI middlewares:
1. Audit Log + Request-ID (sync JSON, SSE, 429 auditing)
2. Per-user Rate Limit (15/min sliding window + max 2 concurrent with SSE release & Redis Lua)
3. Global Timeout (sync & SSE) + Zero-Leak Exception Sanitization
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from app.core.redis_client import RedisClientManager
from app.middleware.audit import AuditLogMiddleware
from app.middleware.context import get_request_id, record_audit_field
from app.middleware.exception_timeout import ExceptionTimeoutMiddleware
from app.middleware.rate_limit import (
    ACQUIRE_LIMIT_LUA,
    InMemoryRateLimiter,
    RedisRateLimiter,
    UserRateLimitMiddleware,
)


def _build_middleware_test_app(
    *,
    audit_path: Path,
    max_rpm: int = 15,
    max_concurrent: int = 2,
    global_timeout: float = 0.25,
    stream_timeout: float = 0.25,
) -> tuple[FastAPI, InMemoryRateLimiter]:
    app = FastAPI()
    limiter = InMemoryRateLimiter(max_rpm=max_rpm, max_concurrent=max_concurrent)

    @app.post("/api/v1/agent/chat")
    async def fake_chat(body: dict[str, Any]) -> dict[str, Any]:
        mode = body.get("mode", "ok")
        record_audit_field(
            intent="sql_chart",
            generated_sql="SELECT region, SUM(amount) FROM sales_orders GROUP BY region LIMIT 200",
            hit_documents=[{"doc_id": "d1", "source_file": "policy.md", "project_names": []}],
        )
        if mode == "slow":
            await asyncio.sleep(float(body.get("delay", 0.15)))
        elif mode == "timeout":
            await asyncio.sleep(1.0)
        elif mode == "crash_sensitive":
            raise RuntimeError(
                "pymysql.err.ProgrammingError: (1146, \"Table 'enterprise_bi.sales_orders' doesn't exist\") "
                "at mysql+pymysql://agent_readonly:supersecret@10.20.30.40:3306/enterprise_bi"
            )
        return {"ok": True, "request_id": get_request_id()}

    @app.post("/api/v1/agent/chat/stream")
    async def fake_stream(body: dict[str, Any]) -> StreamingResponse:
        delay = float(body.get("delay", 0.05))
        timeout_mid = bool(body.get("timeout_mid", False))

        async def gen():
            record_audit_field(intent="knowledge_rag", hit_documents=[{"doc_id": "d2", "source_file": "a.md"}])
            yield "event: status\ndata: {\"stage\":\"running\"}\n\n"
            if timeout_mid:
                await asyncio.sleep(1.0)
            else:
                await asyncio.sleep(delay)
            yield "event: done\ndata: {\"ok\":true}\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream; charset=utf-8")

    # Register in exact production onion order
    app.add_middleware(UserRateLimitMiddleware, limiter=limiter, enabled=True)
    app.add_middleware(
        ExceptionTimeoutMiddleware,
        global_timeout_seconds=global_timeout,
        stream_timeout_seconds=stream_timeout,
    )
    app.add_middleware(AuditLogMiddleware, enabled=True, log_path=audit_path, retention_days=7)
    return app, limiter


@pytest.mark.asyncio
async def test_audit_log_and_request_id_passthrough(tmp_path: Path) -> None:
    audit_file = tmp_path / "audit.jsonl"
    app, _ = _build_middleware_test_app(audit_path=audit_file)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Passthrough Nginx X-Request-ID
        resp = await client.post(
            "/api/v1/agent/chat",
            headers={"X-Request-ID": "nginx_trace_12345", "X-User-ID": "alice"},
            json={"message": "查华东区销售额", "session_id": "sess-99"},
        )
        assert resp.status_code == 200
        assert resp.headers["X-Request-ID"] == "nginx_trace_12345"
        assert resp.json()["request_id"] == "nginx_trace_12345"

        # 2. Auto-generate Request-ID when omitted
        resp2 = await client.post(
            "/api/v1/agent/chat",
            json={"message": "报销上限是多少", "user_id": "bob"},
        )
        assert resp2.status_code == 200
        assert resp2.headers["X-Request-ID"].startswith("req_")

    lines = [json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    rec = lines[0]
    assert rec["request_id"] == "nginx_trace_12345"
    assert rec["user_id"] == "alice"
    assert rec["session_id"] == "sess-99"
    assert rec["raw_query"] == "查华东区销售额"
    assert rec["intent"] == "sql_chart"
    assert "sales_orders" in rec["generated_sql"]
    assert len(rec["hit_documents"]) == 1
    assert rec["latency_ms"] >= 0
    assert lines[1]["user_id"] == "bob"


@pytest.mark.asyncio
async def test_per_user_rpm_rate_limit_and_audit_recording(tmp_path: Path) -> None:
    audit_file = tmp_path / "audit_rpm.jsonl"
    app, _ = _build_middleware_test_app(audit_path=audit_file, max_rpm=15, max_concurrent=2)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # First 15 sequential requests for user 'alice' succeed
        for i in range(15):
            r = await client.post(
                "/api/v1/agent/chat",
                headers={"X-User-ID": "alice"},
                json={"message": f"问题 {i}"},
            )
            assert r.status_code == 200

        # 16th request within the same minute -> 429 RATE_LIMIT_EXCEEDED
        r16 = await client.post(
            "/api/v1/agent/chat",
            headers={"X-User-ID": "alice"},
            json={"message": "第16个问题"},
        )
        assert r16.status_code == 429
        body = r16.json()
        assert body["error"]["code"] == "RATE_LIMIT_EXCEEDED"
        assert "Retry-After" in r16.headers
        assert body["error"]["request_id"] == r16.headers["X-Request-ID"]

        # Independent user 'charlie' is unaffected
        r_charlie = await client.post(
            "/api/v1/agent/chat",
            headers={"X-User-ID": "charlie"},
            json={"message": "其他用户正常提问"},
        )
        assert r_charlie.status_code == 200

    # Verify the 429 request was also recorded in audit.jsonl
    lines = [json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    limited_entries = [x for x in lines if x["status_code"] == 429]
    assert len(limited_entries) == 1
    assert limited_entries[0]["user_id"] == "alice"
    assert limited_entries[0]["rate_limited"] is True
    assert limited_entries[0]["raw_query"] == "第16个问题"


@pytest.mark.asyncio
async def test_per_user_concurrency_limit_and_sse_slot_release(tmp_path: Path) -> None:
    audit_file = tmp_path / "audit_conc.jsonl"
    app, _ = _build_middleware_test_app(
        audit_path=audit_file, max_rpm=15, max_concurrent=2, global_timeout=2.0, stream_timeout=2.0
    )
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Launch 3 concurrent SSE streams for the same user 'dave'
        async def call_stream(idx: int) -> httpx.Response:
            return await client.post(
                "/api/v1/agent/chat/stream",
                headers={"X-User-ID": "dave"},
                json={"message": f"并发流 {idx}", "delay": 0.12},
            )

        t1 = asyncio.create_task(call_stream(1))
        t2 = asyncio.create_task(call_stream(2))
        await asyncio.sleep(0.03)  # Ensure t1 & t2 have acquired both concurrency slots
        r3 = await call_stream(3)
        r1, r2 = await asyncio.gather(t1, t2)

        statuses = sorted([r1.status_code, r2.status_code, r3.status_code])
        assert statuses == [200, 200, 429]
        assert r3.status_code == 429
        assert r3.json()["error"]["code"] == "CONCURRENCY_LIMIT_EXCEEDED"

        # Immediately after streams finish, concurrency slots are released -> next request succeeds!
        r4 = await client.post(
            "/api/v1/agent/chat",
            headers={"X-User-ID": "dave"},
            json={"message": "流结束后的新请求"},
        )
        assert r4.status_code == 200


@pytest.mark.asyncio
async def test_global_timeout_and_zero_leak_exception_sanitization(tmp_path: Path) -> None:
    audit_file = tmp_path / "audit_err.jsonl"
    app, _ = _build_middleware_test_app(
        audit_path=audit_file, global_timeout=0.12, stream_timeout=0.12
    )
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Sync global timeout -> 504 safe JSON
        r_to = await client.post(
            "/api/v1/agent/chat",
            headers={"X-User-ID": "u1"},
            json={"message": "慢查询", "mode": "timeout"},
        )
        assert r_to.status_code == 504
        assert r_to.json()["error"]["code"] == "REQUEST_TIMEOUT"
        assert r_to.json()["error"]["request_id"] == r_to.headers["X-Request-ID"]

        # 2. Mid-SSE timeout -> graceful sanitized SSE error event
        r_sse_to = await client.post(
            "/api/v1/agent/chat/stream",
            headers={"X-User-ID": "u2"},
            json={"message": "流超时", "timeout_mid": True},
        )
        assert r_sse_to.status_code == 200
        assert "event: error" in r_sse_to.text
        assert "REQUEST_TIMEOUT" in r_sse_to.text

        # 3. Unhandled sensitive DB exception -> 500 with ZERO leakage of table name, IP, password, or traceback
        r_err = await client.post(
            "/api/v1/agent/chat",
            headers={"X-User-ID": "u3"},
            json={"message": "触发异常", "mode": "crash_sensitive"},
        )
        assert r_err.status_code == 500
        raw_text = r_err.text
        assert "sales_orders" not in raw_text
        assert "enterprise_bi" not in raw_text
        assert "10.20.30.40" not in raw_text
        assert "supersecret" not in raw_text
        assert "Traceback" not in raw_text
        assert r_err.json()["error"]["code"] == "INTERNAL_ERROR"
        assert r_err.json()["error"]["request_id"] == r_err.headers["X-Request-ID"]


@pytest.mark.asyncio
async def test_redis_rate_limiter_lua_contract_and_fail_open() -> None:
    calls: list[tuple[str, int, tuple[Any, ...]]] = []

    class _FakeRedisClient:
        def __init__(self, fail: bool = False) -> None:
            self.fail = fail
            self.zrem_calls: list[tuple[str, str]] = []

        async def eval(self, script: str, numkeys: int, *args: Any) -> list[Any]:
            if self.fail:
                raise ConnectionError("Redis down")
            calls.append((script, numkeys, args))
            return [1, "OK", 0, 1, 3]

        async def zrem(self, key: str, member: str) -> int:
            self.zrem_calls.append((key, member))
            return 1

    mgr = RedisClientManager(redis_url="redis://localhost:6379/0", key_prefix="test")
    fake_client = _FakeRedisClient()
    mgr._client = fake_client  # type: ignore[assignment]

    limiter = RedisRateLimiter(redis_manager=mgr, max_rpm=15, max_concurrent=2, fail_open=True)
    dec = await limiter.acquire("alice", "req_abc")
    assert dec.allowed is True
    assert dec.active_concurrent == 1
    assert dec.current_rpm == 3
    assert calls[0][0] == ACQUIRE_LIMIT_LUA
    assert calls[0][1] == 2
    assert calls[0][2][0] == "test:ratelimit:inflight:alice"
    assert calls[0][2][1] == "test:ratelimit:rpm:alice"

    await limiter.release("alice", "req_abc")
    assert fake_client.zrem_calls == [("test:ratelimit:inflight:alice", "req_abc")]

    # Fail-open when Redis is unreachable
    mgr._client = _FakeRedisClient(fail=True)  # type: ignore[assignment]
    dec_down = await limiter.acquire("alice", "req_down")
    assert dec_down.allowed is True
    assert dec_down.reason == "FAIL_OPEN"
