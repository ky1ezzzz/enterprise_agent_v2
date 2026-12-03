"""Async Redis client wrapper with lazy initialization, health check, and graceful shutdown."""

from __future__ import annotations

import logging
from typing import Any

from redis.asyncio import Redis

logger = logging.getLogger(__name__)


class RedisClientManager:
    """Manages an async Redis connection pool shared by rate limiting and session memory."""

    def __init__(
        self,
        *,
        redis_url: str,
        socket_timeout: float = 2.0,
        key_prefix: str = "ent_agent",
    ) -> None:
        self.redis_url = redis_url
        self.socket_timeout = socket_timeout
        self.key_prefix = key_prefix.strip(":")
        self._client: Redis | None = None

    def get_client(self) -> Redis:
        if self._client is None:
            self._client = Redis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_connect_timeout=self.socket_timeout,
                socket_timeout=self.socket_timeout,
                retry_on_timeout=False,
            )
        return self._client

    def prefixed_key(self, *parts: str) -> str:
        clean = [p.strip(":") for p in parts if p and p.strip(":")]
        if self.key_prefix:
            return ":".join([self.key_prefix, *clean])
        return ":".join(clean)

    async def ping(self) -> bool:
        try:
            res = await self.get_client().ping()
            return bool(res)
        except Exception as exc:
            logger.warning("Redis ping failed: %s", exc)
            return False

    async def health_check(self) -> dict[str, Any]:
        try:
            ok = await self.get_client().ping()
            return {"status": "ok" if ok else "error"}
        except Exception as exc:
            return {"status": "error", "detail": str(exc)[:120]}

    async def close(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception as exc:
                logger.warning("Error closing Redis client: %s", exc)
            finally:
                self._client = None
