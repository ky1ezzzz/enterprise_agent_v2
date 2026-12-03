"""Domain exception hierarchy and public error sanitization utilities."""

from __future__ import annotations

import re
from typing import Any

# Patterns that must never leak to clients
_SENSITIVE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Connection strings / DSNs with credentials
    re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s'\"`]+", re.IGNORECASE),
    # IPv4 / localhost with optional port
    re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?\b"),
    re.compile(r"\blocalhost:\d{1,5}\b", re.IGNORECASE),
    # Database table / column / schema leak messages
    re.compile(
        r"(?:Table|Unknown column|Unknown database|Duplicate entry)\s+['\"`][^'\"`]+['\"`]",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:pymysql|sqlalchemy|mysql|qdrant|redis)\.[A-Za-z0-9_.]+\b", re.IGNORECASE),
    # Traceback or absolute file paths (Windows & POSIX)
    re.compile(r"Traceback\s*\(most recent call last\)", re.IGNORECASE),
    re.compile(r'File\s+"[^"]+",\s+line\s+\d+', re.IGNORECASE),
    re.compile(r"(?:[A-Za-z]:\\|/(?:home|usr|var|etc|app|opt)/)[^\s'\"`]+"),
)


def contains_sensitive_info(text: str) -> bool:
    """Return True if text appears to contain internal IPs, DSNs, tables, paths, or stack traces."""
    return any(pattern.search(text) for pattern in _SENSITIVE_PATTERNS)


def sanitize_public_message(
    message: str | None,
    fallback: str = "系统内部处理异常，请稍后重试",
) -> str:
    """Ensure error messages returned to clients never expose internal infrastructure details."""
    if not message or not message.strip():
        return fallback
    cleaned = message.strip()
    if contains_sensitive_info(cleaned):
        return fallback
    if len(cleaned) > 240:
        return cleaned[:240] + "..."
    return cleaned


class AppBaseError(Exception):
    """Base application error carrying a safe client-facing message."""

    status_code: int = 500
    code: str = "INTERNAL_ERROR"
    default_public_message: str = "系统内部处理异常，请稍后重试"

    def __init__(
        self,
        public_message: str | None = None,
        *,
        code: str | None = None,
        status_code: int | None = None,
        internal_detail: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.code = code or self.code
        self.status_code = status_code or self.status_code
        self.public_message = sanitize_public_message(
            public_message or self.default_public_message,
            fallback=self.default_public_message,
        )
        self.internal_detail = internal_detail or public_message or self.code
        self.headers = dict(headers) if headers else {}
        super().__init__(self.internal_detail)

    def to_public_dict(self, request_id: str) -> dict[str, Any]:
        return {
            "error": {
                "code": self.code,
                "message": self.public_message,
                "request_id": request_id,
            }
        }


class BadRequestError(AppBaseError):
    status_code = 400
    code = "BAD_REQUEST"
    default_public_message = "请求参数不合法，请检查后重试"


class SqlValidationError(AppBaseError):
    status_code = 400
    code = "SQL_VALIDATION_ERROR"
    default_public_message = "生成的查询不符合只读安全规范，已拦截"


class SqlExecutionError(AppBaseError):
    status_code = 502
    code = "SQL_EXECUTION_ERROR"
    default_public_message = "数据查询执行失败，请调整问题后重试"


class VectorStoreError(AppBaseError):
    status_code = 502
    code = "VECTOR_STORE_ERROR"
    default_public_message = "企业知识库检索服务暂时不可用，请稍后重试"


class SearchServiceError(AppBaseError):
    status_code = 502
    code = "SEARCH_SERVICE_ERROR"
    default_public_message = "检索服务暂时不可用，请稍后重试"


class RateLimitExceededError(AppBaseError):
    status_code = 429
    code = "RATE_LIMIT_EXCEEDED"
    default_public_message = "请求过于频繁，请稍后再试"


class ConcurrencyLimitExceededError(AppBaseError):
    status_code = 429
    code = "CONCURRENCY_LIMIT_EXCEEDED"
    default_public_message = "您当前同时进行的对话已达上限，请等待上一条回复完成后再试"


class RequestTimeoutError(AppBaseError):
    status_code = 504
    code = "REQUEST_TIMEOUT"
    default_public_message = "请求处理超时，请缩小查询范围或稍后重试"
