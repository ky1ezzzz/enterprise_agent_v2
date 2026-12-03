"""Structured application logging with automatic Request-ID and User-ID injection."""

from __future__ import annotations

import logging
import sys

from app.middleware.context import get_request_id, get_user_id


class RequestContextLogFilter(logging.Filter):
    """Inject request_id and user_id from ContextVars into every LogRecord."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = get_request_id()
        record.user_id = get_user_id()
        return True


def setup_logging(level: str = "INFO") -> None:
    """Configure root logger once with request context fields."""
    root = logging.getLogger()
    log_level = getattr(logging, level.upper(), logging.INFO)
    root.setLevel(log_level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | req=%(request_id)s | user=%(user_id)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(formatter)
        handler.addFilter(RequestContextLogFilter())
        root.addHandler(handler)
    else:
        for handler in root.handlers:
            handler.setFormatter(formatter)
            if not any(isinstance(f, RequestContextLogFilter) for f in handler.filters):
                handler.addFilter(RequestContextLogFilter())

    # Reduce noise from verbose third-party loggers
    for noisy in ("httpx", "httpcore", "urllib3", "qdrant_client"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
