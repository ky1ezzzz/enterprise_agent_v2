"""Aggregates all API v1 routers (strictly read/query endpoints, zero document ingestion routes)."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import agent, health, knowledge, search, sql

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(agent.router)
api_router.include_router(sql.router)
api_router.include_router(knowledge.router)
api_router.include_router(search.router)
