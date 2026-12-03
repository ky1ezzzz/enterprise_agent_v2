"""Enterprise Knowledge Base Hybrid RAG service with 5-layer project disambiguation."""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.middleware.context import record_audit_field
from app.schemas.rag import KnowledgeSearchResponse, RagCitation
from app.services.rag.reranker import OllamaReranker
from app.services.rag.scope_resolver import ScopeResolver
from app.services.rag.vector_store import QdrantHybridStore, RetrievedChunk

logger = logging.getLogger(__name__)

_RAG_SYSTEM_PROMPT = """你是企业内部知识库问答助手。请严格依据下方检索到的知识库片段回答用户问题。

严格规则：
1. 只依据提供的参考资料作答，严禁编造未出现的数字、流程、人名或金额；资料未覆盖时请明确告知“当前知识库未找到相关明确信息”。
2. 每条参考资料均带有【所属项目】与【文档来源】身份头，回答具体项目问题时**必须逐条核对【所属项目】**，绝不可将 A 项目的工期/预算/负责人混用到 B 项目！
3. 在关键结论或数据后使用 `[K 1]`、`[K 2]` 格式标注引用编号。
4. 若问题涉及多个项目对比，请使用清晰的对比列表或 Markdown 表格分别列出各项目信息并各自标注来源编号。"""


class KnowledgeRagService:
    """Reusable hybrid RAG service called by both FastAPI endpoints and offline RAGAS evaluation."""

    def __init__(
        self,
        *,
        store: QdrantHybridStore,
        scope_resolver: ScopeResolver,
        reranker: OllamaReranker,
        llm: BaseChatModel | None = None,
        default_search_mode: Literal["hybrid", "dense", "sparse"] = "hybrid",
        dense_top_k: int = 20,
        sparse_top_k: int = 20,
        fusion_top_k: int = 15,
        rerank_top_n: int = 5,
        max_chunks_per_doc: int = 3,
    ) -> None:
        self.store = store
        self.scope_resolver = scope_resolver
        self.reranker = reranker
        self.llm = llm
        self.default_search_mode = default_search_mode
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k
        self.fusion_top_k = fusion_top_k
        self.rerank_top_n = rerank_top_n
        self.max_chunks_per_doc = max_chunks_per_doc

    def _apply_doc_diversity_cap(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        counts: dict[str, int] = defaultdict(int)
        filtered: list[RetrievedChunk] = []
        for ch in chunks:
            doc_id = str(ch.metadata.get("doc_id") or ch.metadata.get("source_file") or ch.point_id)
            if counts[doc_id] >= self.max_chunks_per_doc:
                continue
            counts[doc_id] += 1
            filtered.append(ch)
        return filtered

    def _retrieve_candidates(
        self,
        *,
        query: str,
        mode: Literal["hybrid", "dense", "sparse"],
        project_names: list[str],
        scope_mode: str,
        doc_type: str | None,
    ) -> tuple[list[RetrievedChunk], bool]:
        """Recall candidates with single-project hard filter or multi-project quota merge."""
        if scope_mode == "single_project" and project_names:
            hits = self.store.search(
                query,
                mode=mode,
                dense_top_k=self.dense_top_k,
                sparse_top_k=self.sparse_top_k,
                limit=self.fusion_top_k,
                project_names=project_names,
                doc_type=doc_type,
            )
            if hits:
                return hits, False
            # 0-hit fallback to full corpus
            logger.info("Project-filtered search returned 0 hits for %s; falling back to global", project_names)
            fallback_hits = self.store.search(
                query,
                mode=mode,
                dense_top_k=self.dense_top_k,
                sparse_top_k=self.sparse_top_k,
                limit=self.fusion_top_k,
                project_names=None,
                doc_type=doc_type,
            )
            return fallback_hits, True

        if scope_mode == "multi_project" and len(project_names) > 1:
            per_project_quota = max(3, self.fusion_top_k // len(project_names))
            merged: list[RetrievedChunk] = []
            seen_ids: set[str] = set()
            for pname in project_names:
                sub_hits = self.store.search(
                    query,
                    mode=mode,
                    dense_top_k=self.dense_top_k,
                    sparse_top_k=self.sparse_top_k,
                    limit=per_project_quota,
                    project_names=[pname],
                    doc_type=doc_type,
                )
                for h in sub_hits:
                    if h.point_id not in seen_ids:
                        seen_ids.add(h.point_id)
                        merged.append(h)
            if merged:
                return merged, False
            # Fallback if none of the projects had indexed chunks
            fallback_hits = self.store.search(
                query,
                mode=mode,
                dense_top_k=self.dense_top_k,
                sparse_top_k=self.sparse_top_k,
                limit=self.fusion_top_k,
                project_names=None,
                doc_type=doc_type,
            )
            return fallback_hits, True

        hits = self.store.search(
            query,
            mode=mode,
            dense_top_k=self.dense_top_k,
            sparse_top_k=self.sparse_top_k,
            limit=self.fusion_top_k,
            project_names=None,
            doc_type=doc_type,
        )
        return hits, False

    async def search_and_answer(
        self,
        query: str,
        *,
        explicit_projects: list[str] | None = None,
        router_projects: list[str] | None = None,
        doc_type: str | None = None,
        search_mode: Literal["hybrid", "dense", "sparse"] | None = None,
        use_rerank: bool = True,
        top_n: int | None = None,
        generate_answer: bool = True,
        history_text: str = "",
    ) -> KnowledgeSearchResponse:
        mode = search_mode or self.default_search_mode
        limit = top_n or self.rerank_top_n

        scope = self.scope_resolver.resolve(
            query,
            explicit_projects=explicit_projects,
            router_projects=router_projects,
        )

        candidates, scope_fallback = await asyncio.to_thread(
            self._retrieve_candidates,
            query=query,
            mode=mode,
            project_names=scope.project_names,
            scope_mode=scope.mode,
            doc_type=doc_type,
        )
        candidates = self._apply_doc_diversity_cap(candidates)

        rerank_provider_used = "none"
        rerank_fallback = False
        final_pairs: list[tuple[RetrievedChunk, float | None]] = []

        if candidates:
            if use_rerank and self.reranker.provider != "none":
                # Keep multi-project diversity balanced: if multi_project, ensure we keep enough slots
                effective_top_n = max(limit, len(scope.project_names) * 2) if scope.mode == "multi_project" else limit
                outcome = await self.reranker.rerank_texts(
                    query,
                    [c.content for c in candidates],
                    top_n=effective_top_n,
                )
                rerank_provider_used = outcome.provider_used
                rerank_fallback = outcome.fallback
                for idx, rscore in outcome.items[:effective_top_n]:
                    final_pairs.append((candidates[idx], None if outcome.fallback else rscore))
            else:
                for ch in candidates[:limit]:
                    final_pairs.append((ch, None))

        citations: list[RagCitation] = []
        contexts: list[str] = []
        audit_docs: list[dict[str, object]] = []

        for i, (ch, rscore) in enumerate(final_pairs, start=1):
            meta = ch.metadata
            pnames = list(meta.get("project_names") or [])
            citations.append(
                RagCitation(
                    index=i,
                    doc_id=str(meta.get("doc_id", "")),
                    file_name=str(meta.get("file_name", "")),
                    source_file=str(meta.get("source_file", "")),
                    project_names=pnames,
                    section_path=str(meta.get("section_path", "")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    score=round(ch.score, 4),
                    rerank_score=round(rscore, 4) if rscore is not None else None,
                    snippet=ch.content[:260],
                )
            )
            contexts.append(ch.content)
            audit_docs.append(
                {
                    "doc_id": str(meta.get("doc_id", "")),
                    "source_file": str(meta.get("source_file", "")),
                    "project_names": pnames,
                    "chunk_index": int(meta.get("chunk_index", 0)),
                    "score": round(ch.score, 4),
                    "rerank_score": round(rscore, 4) if rscore is not None else None,
                }
            )

        record_audit_field(hit_documents=audit_docs)

        answer = ""
        if generate_answer:
            if not final_pairs:
                answer = "当前企业知识库中未检索到与该问题直接相关的文档片段，请补充关键词或确认文档是否已离线入库。"
            elif self.llm is None:
                answer = f"已检索到 {len(citations)} 条相关知识库片段（未配置生成 LLM）。"
            else:
                context_blocks = [f"[K {c.index}]\n{ctx}" for c, ctx in zip(citations, contexts, strict=True)]
                fallback_note = (
                    f"\n（提示：针对限定项目 {scope.project_names} 未直接命中，以下结果来自全库回退检索，请谨慎核对项目归属。）"
                    if scope_fallback
                    else ""
                )
                messages = [
                    SystemMessage(content=_RAG_SYSTEM_PROMPT),
                    HumanMessage(
                        content=(
                            f"### 对话历史\n{history_text or '（无）'}\n\n"
                            f"### 识别到的目标项目\n{scope.project_names or '无特定项目限定（全库）'}{fallback_note}\n\n"
                            f"### 参考知识库片段\n" + "\n\n".join(context_blocks) + "\n\n"
                            f"### 用户问题\n{query}"
                        )
                    ),
                ]
                resp = await self.llm.ainvoke(messages)
                answer = str(resp.content).strip()

        return KnowledgeSearchResponse(
            query=query,
            answer=answer,
            resolved_projects=scope.project_names,
            scope_fallback=scope_fallback,
            search_mode=mode,
            rerank_provider=rerank_provider_used,
            rerank_fallback=rerank_fallback,
            citations=citations,
            contexts=contexts,
        )
