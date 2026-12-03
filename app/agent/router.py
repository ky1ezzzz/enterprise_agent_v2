"""Semantic intent router dispatching queries across 5 enterprise intents."""

from __future__ import annotations

import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.core.project_registry import ProjectRegistry
from app.schemas.agent import IntentDecision, SubQueries

logger = logging.getLogger(__name__)

_ROUTER_SYSTEM_PROMPT = """你是企业 AI Agent 的语义识别路由器。请根据用户当前问题、对话历史和企业项目名单，准确判断意图并输出结构化 `IntentDecision`。

5 类意图定义：
1. `sql_chart`：需要查询企业 MySQL BI 数据库（销售额/订单/部门预算/员工/报销记录/产品销量等统计、对比、趋势、占比）并生成图表。
2. `knowledge_rag`：需要查询企业内部知识库文档（规章制度、差旅报销标准、BI 指标口径、数据安全规范、具体项目实施方案/预算/工期/负责人/架构）。
3. `web_search`：需要查询外部实时资讯、行业动态、最新法规政策、竞品新闻、或外部公开技术趋势（当启用了实时检索能力时）。
4. `hybrid`：同时涉及上述 2~3 类需求（例如既要查 MySQL 销售数据画图，又要对比公司制度/指标口径或结合行业外部资讯），必须在 `sub_queries` 中拆分出对应的 `sql` / `knowledge` / `web` 子问题。
5. `general_chat`：打招呼、询问助手能力、一般性闲聊、或缺乏明确目标需要引导澄清的问题。

附加规则：
- 若用户提到某个项目名称或简称/别名，请尽量将其映射为企业项目名单中的正式项目名填入 `mentioned_projects`。
- 将指代消解后的清晰问题写入 `rewritten_query`。
- 当前实时联网/内网搜索能力状态：{web_status}（若为 disabled，严禁选择 `web_search` 或填充 `sub_queries.web`）。"""


class SemanticRouter:
    """Classifies user intent with OpenAI-compatible structured output + registry awareness."""

    def __init__(
        self,
        *,
        llm: BaseChatModel,
        registry: ProjectRegistry,
        web_search_enabled: bool = True,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.web_search_enabled = web_search_enabled

    async def route(
        self,
        message: str,
        *,
        history_text: str = "",
        explicit_projects: list[str] | None = None,
    ) -> IntentDecision:
        projects = self.registry.list_projects()
        project_summary = "\n".join(
            f"- {p['name']} (编号: {p['code'] or '-'}, 别名: {', '.join(p['aliases'])})"
            for p in projects
        ) or "（暂无配置项目）"
        web_status = "enabled" if self.web_search_enabled else "disabled"

        try:
            structured_llm = self.llm.with_structured_output(IntentDecision)
            messages = [
                SystemMessage(content=_ROUTER_SYSTEM_PROMPT.format(web_status=web_status)),
                HumanMessage(
                    content=(
                        f"### 企业项目名单\n{project_summary}\n\n"
                        f"### 最近对话历史\n{history_text or '（无）'}\n\n"
                        f"### 用户当前提问\n{message}"
                    )
                ),
            ]
            raw = await structured_llm.ainvoke(messages)
            decision = raw if isinstance(raw, IntentDecision) else IntentDecision.model_validate(raw)
        except Exception as exc:
            logger.warning("Semantic router LLM call failed, falling back to heuristic: %s", exc)
            decision = self._heuristic_route(message)

        return self._postprocess(decision, message, explicit_projects)

    def _postprocess(
        self,
        decision: IntentDecision,
        message: str,
        explicit_projects: list[str] | None,
    ) -> IntentDecision:
        rewritten = decision.rewritten_query.strip() or message.strip()
        mentioned = list(decision.mentioned_projects)
        # Supplement with deterministic ProjectRegistry matching
        for pname in self.registry.match_query(message):
            if pname not in mentioned:
                mentioned.append(pname)
        if explicit_projects:
            for p in explicit_projects:
                if p not in mentioned:
                    mentioned.append(p)

        sub = decision.sub_queries.model_copy()
        intent = decision.intent

        # Enforce WEB_SEARCH_PROVIDER=none guard
        if not self.web_search_enabled:
            if intent == "web_search":
                intent = "knowledge_rag" if mentioned else "general_chat"
            sub.web = None
            if intent == "hybrid":
                active = [k for k in ("sql", "knowledge") if getattr(sub, k)]
                if len(active) == 1:
                    intent = "sql_chart" if active[0] == "sql" else "knowledge_rag"
                elif len(active) == 0:
                    intent = "general_chat"

        if intent == "hybrid" and not any([sub.sql, sub.knowledge, sub.web]):
            sub = SubQueries(sql=rewritten, knowledge=rewritten)

        return IntentDecision(
            intent=intent,
            rewritten_query=rewritten,
            sub_queries=sub,
            mentioned_projects=mentioned,
            confidence=decision.confidence,
            reason=decision.reason,
        )

    def _heuristic_route(self, message: str) -> IntentDecision:
        lower = message.lower()
        sql_kw = ("统计", "销售额", "订单", "预算", "趋势", "对比图", "柱状图", "折线图", "饼图", "占比", "排名", "多少元", "总额", "图表")
        rag_kw = ("制度", "报销", "规范", "标准", "实施方案", "工期", "项目经理", "口径", "架构", "文档", "sla")
        web_kw = ("最新", "新闻", "行业动态", "政策", "趋势报告", "网上", "联网", "搜索一下", "外部")

        has_sql = any(k in lower for k in sql_kw)
        has_rag = any(k in lower for k in rag_kw) or bool(self.registry.match_query(message))
        has_web = self.web_search_enabled and any(k in lower for k in web_kw)

        hits = sum([has_sql, has_rag, has_web])
        if hits >= 2:
            return IntentDecision(
                intent="hybrid",
                rewritten_query=message,
                sub_queries=SubQueries(
                    sql=message if has_sql else None,
                    knowledge=message if has_rag else None,
                    web=message if has_web else None,
                ),
                reason="heuristic_fallback",
            )
        if has_sql:
            return IntentDecision(intent="sql_chart", rewritten_query=message, reason="heuristic_fallback")
        if has_rag:
            return IntentDecision(intent="knowledge_rag", rewritten_query=message, reason="heuristic_fallback")
        if has_web:
            return IntentDecision(intent="web_search", rewritten_query=message, reason="heuristic_fallback")
        return IntentDecision(intent="general_chat", rewritten_query=message, reason="heuristic_fallback")
