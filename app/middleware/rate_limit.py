"""Pure ASGI per-user rate limiter (Redis Lua sliding window + in-flight concurrency lease)."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass
from typing import Protocol

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.exceptions import (
    ConcurrencyLimitExceededError,
    RateLimitExceededError,
)
from app.core.redis_client import RedisClientManager
from app.middleware.asgi_utils import upsert_header
from app.middleware.context import get_request_id, get_user_id, record_audit_field

logger = logging.getLogger(__name__)

# Atomic Redis Lua script: checks BOTH concurrency limit and 60s sliding-window RPM together.
# Neither counter is mutated if either check fails (no wasted RPM quota when concurrency is full,
# and no leaked concurrency slot when RPM is exceeded).
ACQUIRE_LIMIT_LUA = """
local inflight_key = KEYS[1]
local rpm_key = KEYS[2]

local now_ms = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local max_rpm = tonumber(ARGV[3])
local max_concurrent = tonumber(ARGV[4])
local lease_ms = tonumber(ARGV[5])
local req_id = ARGV[6]

-- 1. Purge expired concurrency leases and timestamps outside sliding window
redis.call('ZREMRANGEBYSCORE', inflight_key, '-inf', now_ms)
redis.call('ZREMRANGEBYSCORE', rpm_key, '-inf', now_ms - window_ms)

local active_concurrent = redis.call('ZCARD', inflight_key)
local current_rpm = redis.call('ZCARD', rpm_key)

-- 2. Check concurrency cap first
if active_concurrent >= max_concurrent then
    return {0, 'CONCURRENCY', 5, active_concurrent, current_rpm}
end

-- 3. Check sliding window RPM cap
if current_rpm >= max_rpm then
    local oldest = redis.call('ZRANGE', rpm_key, 0, 0, 'WITHSCORES')
    local retry_sec = 1
    if oldest and #oldest >= 2 then
        local oldest_ms = tonumber(oldest[2])
        local wait_ms = (oldest_ms + window_ms) - now_ms
        if wait_ms > 0 then
            retry_sec = math.ceil(wait_ms / 1000)
        end
    end
    return {0, 'RPM', retry_sec, active_concurrent, current_rpm}
end

-- 4. Both passed: acquire concurrency lease and record RPM hit atomically
redis.call('ZADD', inflight_key, now_ms + lease_ms, req_id)
redis.call('PEXPIRE', inflight_key, lease_ms + 5000)

redis.call('ZADD', rpm_key, now_ms, req_id)
redis.call('PEXPIRE', rpm_key, window_ms + 5000)

return {1, 'OK', 0, active_concurrent + 1, current_rpm + 1}
"""

RATE_LIMITED_PATHS: frozenset[str] = frozenset(
    {
        "/api/v1/agent/chat",
        "/api/v1/agent/chat/stream",
        "/api/v1/sql/query",
        "/api/v1/knowledge/search",
        "/api/v1/search/web",
    }
)


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    reason: str  # OK | RPM | CONCURRENCY | FAIL_OPEN
    retry_after: int
    active_concurrent: int
    current_rpm: int
    max_rpm: int
    max_concurrent: int


class RateLimiterBackend(Protocol):
    async def acquire(self, user_id: str, request_id: str) -> RateLimitDecision:
        ...

    async def release(self, user_id: str, request_id: str) -> None:
        ...


class RedisRateLimiter:
    """Production Redis Lua sliding-window RPM + leased in-flight concurrency limiter."""

    def __init__(
        self,
        *,
        redis_manager: RedisClientManager,
        max_rpm: int = 15,
        window_seconds: int = 60,
        max_concurrent: int = 2,
        lease_seconds: int = 210,
        fail_open: bool = True,
    ) -> None:
        self.redis_manager = redis_manager
        self.max_rpm = max_rpm
        self.window_ms = window_seconds * 1000
        self.max_concurrent = max_concurrent
        self.lease_ms = lease_seconds * 1000
        self.fail_open = fail_open

    def _keys(self, user_id: str) -> tuple[str, str]:
        return (
            self.redis_manager.prefixed_key("ratelimit", "inflight", user_id),
            self.redis_manager.prefixed_key("ratelimit", "rpm", user_id),
        )

    async def acquire(self, user_id: str, request_id: str) -> RateLimitDecision:
        inflight_key, rpm_key = self._keys(user_id)
        now_ms = int(time.time() * 1000)
        try:
            client = self.redis_manager.get_client()
            res = await client.eval(
                ACQUIRE_LIMIT_LUA,
                2,
                inflight_key,
                rpm_key,
                now_ms,
                self.window_ms,
                self.max_rpm,
                self.max_concurrent,
                self.lease_ms,
                request_id,
            )
            allowed = int(res[0]) == 1
            reason = str(res[1])
            retry_after = int(res[2])
            active = int(res[3])
            rpm = int(res[4])
            return RateLimitDecision(
                allowed=allowed,
                reason=reason,
                retry_after=retry_after,
                active_concurrent=active,
                current_rpm=rpm,
                max_rpm=self.max_rpm,
                max_concurrent=self.max_concurrent,
            )
        except Exception as exc:
            logger.warning("Redis rate limiter unavailable (fail_open=%s): %s", self.fail_open, exc)
            if self.fail_open:
                return RateLimitDecision(
                    allowed=True,
                    reason="FAIL_OPEN",
                    retry_after=0,
                    active_concurrent=0,
                    current_rpm=0,
                    max_rpm=self.max_rpm,
                    max_concurrent=self.max_concurrent,
                )
            return RateLimitDecision(
                allowed=False,
                reason="RPM",
                retry_after=5,
                active_concurrent=0,
                current_rpm=self.max_rpm,
                max_rpm=self.max_rpm,
                max_concurrent=self.max_concurrent,
            )

    async def release(self, user_id: str, request_id: str) -> None:
        inflight_key, _ = self._keys(user_id)
        try:
            await self.redis_manager.get_client().zrem(inflight_key, request_id)
        except Exception as exc:
            logger.warning("Failed to release Redis concurrency lease for %s: %s", request_id, exc)


class InMemoryRateLimiter:
    """Exact same sliding-window RPM + leased concurrency semantics for offline tests & single-node dev."""

    def __init__(
        self,
        *,
        max_rpm: int = 15,
        window_seconds: int = 60,
        max_concurrent: int = 2,
        lease_seconds: int = 210,
    ) -> None:
        self.max_rpm = max_rpm
        self.window_ms = window_seconds * 1000
        self.max_concurrent = max_concurrent
        self.lease_ms = lease_seconds * 1000
        self._lock = asyncio.Lock()
        self._inflight: dict[str, dict[str, int]] = {}  # user_id -> {req_id: expire_ms}
        self._rpm: dict[str, list[tuple[str, int]]] = {}  # user_id -> [(req_id, ts_ms)]

    async def acquire(self, user_id: str, request_id: str) -> RateLimitDecision:
        now_ms = int(time.time() * 1000)
        async with self._lock:
            active_map = self._inflight.setdefault(user_id, {})
            # Purge expired concurrency leases
            expired = [rid for rid, exp in active_map.items() if exp <= now_ms]
            for rid in expired:
                active_map.pop(rid, None)

            # Purge entries outside sliding window
            cutoff = now_ms - self.window_ms
            hits = [item for item in self._rpm.get(user_id, []) if item[1] > cutoff]
            self._rpm[user_id] = hits

            if len(active_map) >= self.max_concurrent:
                return RateLimitDecision(
                    allowed=False,
                    reason="CONCURRENCY",
                    retry_after=5,
                    active_concurrent=len(active_map),
                    current_rpm=len(hits),
                    max_rpm=self.max_rpm,
                    max_concurrent=self.max_concurrent,
                )

            if len(hits) >= self.max_rpm:
                oldest_ms = hits[0][1]
                wait_ms = max(1000, (oldest_ms + self.window_ms) - now_ms)
                retry_sec = math.ceil(wait_ms / 1000)
                return RateLimitDecision(
                    allowed=False,
                    reason="RPM",
                    retry_after=retry_sec,
                    active_concurrent=len(active_map),
                    current_rpm=len(hits),
                    max_rpm=self.max_rpm,
                    max_concurrent=self.max_concurrent,
                )

            active_map[request_id] = now_ms + self.lease_ms
            hits.append((request_id, now_ms))
            return RateLimitDecision(
                allowed=True,
                reason="OK",
                retry_after=0,
                active_concurrent=len(active_map),
                current_rpm=len(hits),
                max_rpm=self.max_rpm,
                max_concurrent=self.max_concurrent,
            )

    async def release(self, user_id: str, request_id: str) -> None:
        async with self._lock:
            active_map = self._inflight.get(user_id)
            if active_map:
                active_map.pop(request_id, None)


class UserRateLimitMiddleware:
    """Enforces per-user RPM & in-flight concurrency caps on inference endpoints (SSE-safe)."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        limiter: RateLimiterBackend,
        enabled: bool = True,
        protected_paths: frozenset[str] = RATE_LIMITED_PATHS,
    ) -> None:
        self.app = app
        self.limiter = limiter
        self.enabled = enabled
        self.protected_paths = protected_paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not self.enabled:
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        method = str(scope.get("method", "GET")).upper()
        if method != "POST" or path not in self.protected_paths:
            await self.app(scope, receive, send)
            return

        user_id = get_user_id()
        request_id = get_request_id()
        decision = await self.limiter.acquire(user_id, request_id)

        if not decision.allowed:
            record_audit_field(rate_limited=True)
            headers = {
                "Retry-After": str(decision.retry_after),
                "X-RateLimit-Limit": str(decision.max_rpm),
                "X-RateLimit-Remaining": str(max(0, decision.max_rpm - decision.current_rpm)),
                "X-RateLimit-Concurrent-Limit": str(decision.max_concurrent),
                "X-RateLimit-Concurrent-Active": str(decision.active_concurrent),
            }
            if decision.reason == "CONCURRENCY":
                raise ConcurrencyLimitExceededError(
                    public_message=(
                        f"您当前同时进行的对话已达上限（{decision.max_concurrent} 个），"
                        "请等待上一条回复完成后重试"
                    ),
                    internal_detail=(
                        f"Concurrency limit exceeded for user={user_id}: "
                        f"{decision.active_concurrent}/{decision.max_concurrent}"
                    ),
                    headers=headers,
                )
            raise RateLimitExceededError(
                public_message=(
                    f"您的提问频率已达上限（每分钟最多 {decision.max_rpm} 次），"
                    f"请在 {decision.retry_after} 秒后重试"
                ),
                internal_detail=(
                    f"RPM limit exceeded for user={user_id}: "
                    f"{decision.current_rpm}/{decision.max_rpm}"
                ),
                headers=headers,
            )

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                raw_headers = list(message.get("headers") or [])
                raw_headers = upsert_header(raw_headers, "X-RateLimit-Limit", str(decision.max_rpm))
                raw_headers = upsert_header(
                    raw_headers,
                    "X-RateLimit-Remaining",
                    str(max(0, decision.max_rpm - decision.current_rpm)),
                )
                raw_headers = upsert_header(
                    raw_headers,
                    "X-RateLimit-Concurrent-Active",
                    str(decision.active_concurrent),
                )
                message = {**message, "headers": raw_headers}
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            # Only executes AFTER full response (including complete SSE stream or disconnect) finishes!
            if decision.reason != "FAIL_OPEN":
                await self.limiter.release(user_id, request_id)
