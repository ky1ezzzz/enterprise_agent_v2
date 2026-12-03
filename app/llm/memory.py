"""Session conversation memory backed by Redis with automatic in-memory fallback."""

from __future__ import annotations

import json
import logging
from collections import deque
from dataclasses import dataclass
from typing import Any

from app.core.redis_client import RedisClientManager

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChatTurn:
    role: str  # user | assistant
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


class SessionMemoryStore:
    """Stores recent N turns per session in Redis (TTL-expiring) or falls back to local memory."""

    def __init__(
        self,
        *,
        backend: str = "redis",
        redis_manager: RedisClientManager | None = None,
        max_turns: int = 10,
        ttl_seconds: int = 3600,
    ) -> None:
        self.backend = backend
        self.redis_manager = redis_manager
        self.max_turns = max_turns
        self.ttl_seconds = ttl_seconds
        self._local: dict[str, deque[dict[str, str]]] = {}

    def _redis_key(self, session_id: str) -> str:
        assert self.redis_manager is not None
        return self.redis_manager.prefixed_key("session", session_id)

    def _use_redis(self) -> bool:
        return self.backend == "redis" and self.redis_manager is not None

    async def get_history(self, session_id: str) -> list[ChatTurn]:
        if not session_id:
            return []
        max_messages = self.max_turns * 2

        if self._use_redis():
            try:
                client = self.redis_manager.get_client()
                raw_items = await client.lrange(self._redis_key(session_id), -max_messages, -1)
                turns: list[ChatTurn] = []
                for item in raw_items:
                    data = json.loads(item)
                    turns.append(ChatTurn(role=data["role"], content=data["content"]))
                return turns
            except Exception as exc:
                logger.warning("Redis get_history failed, falling back to memory: %s", exc)

        items = list(self._local.get(session_id, []))[-max_messages:]
        return [ChatTurn(role=d["role"], content=d["content"]) for d in items]

    async def append_turn(self, session_id: str, user_message: str, assistant_message: str) -> None:
        if not session_id:
            return
        max_messages = self.max_turns * 2
        pair = [
            {"role": "user", "content": user_message[:2000]},
            {"role": "assistant", "content": assistant_message[:4000]},
        ]

        if self._use_redis():
            try:
                client = self.redis_manager.get_client()
                key = self._redis_key(session_id)
                pipe = client.pipeline()
                for msg in pair:
                    pipe.rpush(key, json.dumps(msg, ensure_ascii=False))
                pipe.ltrim(key, -max_messages, -1)
                pipe.expire(key, self.ttl_seconds)
                await pipe.execute()
                return
            except Exception as exc:
                logger.warning("Redis append_turn failed, falling back to memory: %s", exc)

        buf = self._local.setdefault(session_id, deque(maxlen=max_messages))
        buf.extend(pair)

    async def clear(self, session_id: str) -> None:
        if self._use_redis():
            try:
                await self.redis_manager.get_client().delete(self._redis_key(session_id))
            except Exception as exc:
                logger.warning("Redis clear session failed: %s", exc)
        self._local.pop(session_id, None)

    @staticmethod
    def format_history_text(turns: list[ChatTurn], max_chars: int = 2000) -> str:
        if not turns:
            return "（无历史对话）"
        lines: list[str] = []
        for t in turns:
            prefix = "用户" if t.role == "user" else "助手"
            lines.append(f"{prefix}：{t.content}")
        joined = "\n".join(lines)
        return joined[-max_chars:] if len(joined) > max_chars else joined
