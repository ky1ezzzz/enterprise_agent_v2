"""Main Enterprise Agent orchestrator supporting sync JSON, SSE streaming, and fault-isolated hybrid execution."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.router import SemanticRouter
from app.llm.memory import SessionMemoryStore
from app.middleware.context import get_request_id, record_audit_field
from app.schemas.agent import AgentChatRequest, AgentChatResponse, IntentDecision
from app.schemas.rag import KnowledgeSearchResponse
from app.schemas.search import WebSearchResponse
from app.schemas.sql import SqlQueryResponse
from app.services.rag.knowledge_service import KnowledgeRagService
from app.services.search.web_search_service import WebSearchService
from app.services.sql.text_to_sql import TextToSqlService

logger = logging.getLogger(__name__)

_GENERAL_SYSTEM_PROMPT = """你是企业级 AI 助手，具备以下三大核心能力：
1. 自然语言查数并自动生成可视化图表（MySQL BI 数据分析）；
2. 企业内部知识库精准问答（规章制度、指标口径、分项目方案防串台检索）；
3. 实时行业资讯与内网/外部检索（自动脱敏企业敏感项目名）。

请用专业、简洁、友好的中文回复用户。如果用户提问存在歧义，礼貌引导其明确项目名或指标范围。"""

_HYBRID_SYNTHESIS_PROMPT = """你是企业综合分析助手。请整合下方来自多个数据通道的真实结果，给出结构清晰、结论明确的中文综合回答。
引用编号规则（严禁混淆来源）：
- 来自企业数据库统计的数值标注 `[S]`；
- 来自企业内部知识库文档的内容保留 `[K 1]`、`[K 2]` 标注；
- 来自实时联网/内网搜索的内容保留 `[W 1]`、`[W 2]` 标注。
如果某一路通道查询失败或无数据，请客观说明，不得编造数据。"""


def format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class EnterpriseAgentOrchestrator:
    """Coordinates semantic routing, parallel hybrid sub-tasks, memory, and SSE/JSON output."""

    def __init__(
        self,
        *,
        router: SemanticRouter,
        sql_service: TextToSqlService,
        rag_service: KnowledgeRagService,
        web_service: WebSearchService,
        llm: BaseChatModel,
        memory: SessionMemoryStore,
    ) -> None:
        self.router = router
        self.sql_service = sql_service
        self.rag_service = rag_service
        self.web_service = web_service
        self.llm = llm
        self.memory = memory

    async def _run_general_chat(self, message: str, history_text: str) -> str:
        messages = [
            SystemMessage(content=_GENERAL_SYSTEM_PROMPT),
            HumanMessage(content=f"### 对话历史\n{history_text}\n\n### 用户消息\n{message}"),
        ]
        resp = await self.llm.ainvoke(messages)
        return str(resp.content).strip()

    async def _synthesize_hybrid(
        self,
        *,
        message: str,
        sql_res: SqlQueryResponse | None,
        rag_res: KnowledgeSearchResponse | None,
        web_res: WebSearchResponse | None,
        warnings: list[str],
    ) -> str:
        sections: list[str] = []
        if sql_res is not None:
            sections.append(
                f"### [S] 数据库查询结论\n"
                f"SQL: {sql_res.sql}\n"
                f"返回行数: {sql_res.row_count}\n"
                f"数据摘要: {json.dumps(sql_res.rows[:10], ensure_ascii=False)}\n"
                f"业务洞察: {sql_res.insight}"
            )
        if rag_res is not None:
            cite_lines = "\n".join(
                f"[K {c.index}] ({c.source_file} | 项目: {c.project_names or ['通用']}): {c.snippet}"
                for c in rag_res.citations
            )
            sections.append(
                f"### [K] 企业知识库结论\n回答：{rag_res.answer}\n引用片段：\n{cite_lines or '无'}"
            )
        if web_res is not None:
            web_lines = "\n".join(
                f"[W {c.index}] {c.title} ({c.url}): {c.snippet}"
                for c in web_res.citations
            )
            sections.append(
                f"### [W] 实时搜索结论\n回答：{web_res.answer}\n引用来源：\n{web_lines or '无'}"
            )
        if warnings:
            sections.append("### 部分通道异常提示\n" + "\n".join(f"- {w}" for w in warnings))

        if not sections:
            return "很抱歉，本次多路查询均未能获取到有效数据，请稍后重试。"

        messages = [
            SystemMessage(content=_HYBRID_SYNTHESIS_PROMPT),
            HumanMessage(content=f"### 用户原问题\n{message}\n\n" + "\n\n".join(sections)),
        ]
        resp = await self.llm.ainvoke(messages)
        return str(resp.content).strip()

    async def _execute_intent(
        self,
        req: AgentChatRequest,
        decision: IntentDecision,
        history_text: str,
    ) -> tuple[
        str,
        SqlQueryResponse | None,
        KnowledgeSearchResponse | None,
        WebSearchResponse | None,
        list[str],
    ]:
        sql_res: SqlQueryResponse | None = None
        rag_res: KnowledgeSearchResponse | None = None
        web_res: WebSearchResponse | None = None
        warnings: list[str] = []

        query = decision.rewritten_query or req.message
        intent = decision.intent

        if intent == "sql_chart":
            sql_res = await self.sql_service.query_and_chart(query, history_text=history_text)
            answer = sql_res.insight or f"查询完成，共返回 {sql_res.row_count} 行数据。"
            return answer, sql_res, None, None, warnings

        if intent == "knowledge_rag":
            rag_res = await self.rag_service.search_and_answer(
                query,
                explicit_projects=req.project_filter,
                router_projects=decision.mentioned_projects,
                history_text=history_text,
            )
            return rag_res.answer, None, rag_res, None, warnings

        if intent == "web_search":
            web_res = await self.web_service.search_and_answer(
                query,
                history_text=history_text,
            )
            return web_res.answer, None, None, web_res, warnings

        if intent == "hybrid":
            sub = decision.sub_queries
            task_names: list[str] = []
            coros: list[Any] = []

            if sub.sql:
                task_names.append("sql")
                coros.append(self.sql_service.query_and_chart(sub.sql, history_text=history_text))
            if sub.knowledge:
                task_names.append("knowledge")
                coros.append(
                    self.rag_service.search_and_answer(
                        sub.knowledge,
                        explicit_projects=req.project_filter,
                        router_projects=decision.mentioned_projects,
                        history_text=history_text,
                    )
                )
            if sub.web and self.web_service.enabled:
                task_names.append("web")
                coros.append(self.web_service.search_and_answer(sub.web, history_text=history_text))

            results = await asyncio.gather(*coros, return_exceptions=True)
            for name, res in zip(task_names, results, strict=True):
                if isinstance(res, Exception):
                    logger.warning("Hybrid sub-task '%s' failed: %s", name, res)
                    label = {"sql": "数据库查询", "knowledge": "知识库检索", "web": "实时搜索"}[name]
                    warnings.append(f"{label}通道暂时不可用，已基于其余通道结果为您汇总。")
                elif name == "sql":
                    sql_res = res
                elif name == "knowledge":
                    rag_res = res
                elif name == "web":
                    web_res = res

            answer = await self._synthesize_hybrid(
                message=req.message,
                sql_res=sql_res,
                rag_res=rag_res,
                web_res=web_res,
                warnings=warnings,
            )
            return answer, sql_res, rag_res, web_res, warnings

        # general_chat
        answer = await self._run_general_chat(req.message, history_text)
        return answer, None, None, None, warnings

    async def chat(self, req: AgentChatRequest) -> AgentChatResponse:
        request_id = get_request_id()
        record_audit_field(raw_query=req.message, session_id=req.session_id)

        turns = await self.memory.get_history(req.session_id)
        history_text = self.memory.format_history_text(turns)

        decision = await self.router.route(
            req.message,
            history_text=history_text,
            explicit_projects=req.project_filter,
        )
        record_audit_field(intent=decision.intent)

        answer, sql_res, rag_res, web_res, warnings = await self._execute_intent(
            req, decision, history_text
        )

        if sql_res is not None:
            sql_res.request_id = request_id
        if rag_res is not None:
            rag_res.request_id = request_id
        if web_res is not None:
            web_res.request_id = request_id

        await self.memory.append_turn(req.session_id, req.message, answer)

        return AgentChatResponse(
            request_id=request_id,
            session_id=req.session_id,
            intent=decision.intent,
            intent_decision=decision,
            answer=answer,
            sql_result=sql_res,
            rag_result=rag_res,
            web_result=web_res,
            citations=rag_res.citations if rag_res else [],
            web_citations=web_res.citations if web_res else [],
            warnings=warnings,
        )

    async def stream_chat(self, req: AgentChatRequest) -> AsyncIterator[str]:
        """SSE event stream sharing the exact same routing & orchestration logic as sync chat."""
        request_id = get_request_id()
        record_audit_field(raw_query=req.message, session_id=req.session_id)

        yield format_sse("status", {"stage": "routing", "message": "正在识别意图...", "request_id": request_id})

        turns = await self.memory.get_history(req.session_id)
        history_text = self.memory.format_history_text(turns)

        decision = await self.router.route(
            req.message,
            history_text=history_text,
            explicit_projects=req.project_filter,
        )
        record_audit_field(intent=decision.intent)

        yield format_sse(
            "intent",
            {
                "intent": decision.intent,
                "decision": decision.model_dump(),
                "request_id": request_id,
            },
        )
        yield format_sse("status", {"stage": "executing", "message": f"正在执行 {decision.intent} 通道..."})

        answer, sql_res, rag_res, web_res, warnings = await self._execute_intent(
            req, decision, history_text
        )

        if sql_res is not None:
            sql_res.request_id = request_id
            yield format_sse("sql_result", sql_res.model_dump())

        if rag_res is not None:
            rag_res.request_id = request_id
            yield format_sse(
                "citations",
                {
                    "resolved_projects": rag_res.resolved_projects,
                    "scope_fallback": rag_res.scope_fallback,
                    "rerank_fallback": rag_res.rerank_fallback,
                    "citations": [c.model_dump() for c in rag_res.citations],
                },
            )

        if web_res is not None:
            web_res.request_id = request_id
            yield format_sse(
                "web_results",
                {
                    "provider": web_res.provider,
                    "sanitized_query": web_res.sanitized_query,
                    "sanitized_terms": web_res.sanitized_terms,
                    "citations": [c.model_dump() for c in web_res.citations],
                },
            )

        # Stream answer tokens smoothly in small chunks for responsive UI rendering
        chunk_size = 24
        for idx in range(0, len(answer), chunk_size):
            yield format_sse("token", {"delta": answer[idx : idx + chunk_size]})
            await asyncio.sleep(0)

        await self.memory.append_turn(req.session_id, req.message, answer)

        yield format_sse(
            "done",
            {
                "request_id": request_id,
                "session_id": req.session_id,
                "intent": decision.intent,
                "warnings": warnings,
            },
        )
