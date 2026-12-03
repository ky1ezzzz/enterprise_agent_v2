"""Offline CLI for running RAGAS evaluation and retrieval mode ablation comparison."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from qdrant_client import QdrantClient

from app.core.config import get_settings
from app.core.logging import setup_logging
from app.core.project_registry import ProjectRegistry
from app.evaluation.ragas_runner import RagasEvaluator, load_eval_dataset
from app.llm.factory import create_chat_model, create_embeddings
from app.services.rag.knowledge_service import KnowledgeRagService
from app.services.rag.reranker import OllamaReranker
from app.services.rag.scope_resolver import ScopeResolver
from app.services.rag.sparse_encoder import ChineseBM25SparseEncoder
from app.services.rag.vector_store import QdrantHybridStore

logger = logging.getLogger(__name__)


async def _run_async(args: argparse.Namespace) -> int:
    settings = get_settings()
    setup_logging(settings.log_level)

    samples = load_eval_dataset(args.dataset)
    if args.limit and args.limit > 0:
        samples = samples[: args.limit]

    if settings.qdrant_mode == "local":
        client = QdrantClient(path=settings.qdrant_local_path)
    else:
        client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)

    embeddings = create_embeddings(settings)
    llm = create_chat_model(settings)
    judge_llm = create_chat_model(settings, model=settings.ragas_llm_model or settings.openai_model)

    registry = ProjectRegistry(
        yaml_path=settings.project_registry_path,
        fuzzy_threshold=settings.project_fuzzy_threshold,
    )
    store = QdrantHybridStore(
        client=client,
        collection_name=settings.qdrant_collection_name,
        embeddings=embeddings,
        sparse_encoder=ChineseBM25SparseEncoder(title_boost=settings.rag_title_boost),
    )
    reranker = OllamaReranker(
        provider=settings.rerank_provider,
        ollama_base_url=settings.ollama_base_url,
        model=settings.ollama_rerank_model,
        http_url=settings.rerank_http_url,
        http_api_key=settings.rerank_http_api_key,
        concurrency=settings.rerank_concurrency,
        timeout_seconds=settings.rerank_timeout_seconds,
        top_n=settings.rag_rerank_top_n,
    )
    rag_service = KnowledgeRagService(
        store=store,
        scope_resolver=ScopeResolver(registry),
        reranker=reranker,
        llm=llm,
        default_search_mode=settings.rag_search_mode,
        dense_top_k=settings.rag_dense_top_k,
        sparse_top_k=settings.rag_sparse_top_k,
        fusion_top_k=settings.rag_fusion_top_k,
        rerank_top_n=settings.rag_rerank_top_n,
        max_chunks_per_doc=settings.rag_max_chunks_per_doc,
    )

    evaluator = RagasEvaluator(rag_service=rag_service)
    reports, json_path, md_path = await evaluator.run(
        samples,
        compare_modes=args.compare_modes,
        output_dir=args.output_dir,
        judge_llm=judge_llm,
        judge_embeddings=embeddings,
    )
    for rep in reports:
        logger.info("Mode [%s] metrics: %s", rep.mode_label, rep.metrics)
    logger.info("Saved RAGAS reports to %s and %s", json_path, md_path)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="企业知识库 RAGAS 离线评测工具")
    parser.add_argument("--dataset", default="./data/eval/rag_eval_dataset.jsonl", help="黄金评测集 JSONL 路径")
    parser.add_argument("--output-dir", default="./reports/ragas", help="评测报告输出目录")
    parser.add_argument("--compare-modes", action="store_true", help="对比 dense / hybrid / hybrid+rerank 三种模式")
    parser.add_argument("--limit", type=int, default=0, help="仅评测前 N 条样本（调试用）")
    args = parser.parse_args()
    return asyncio.run(_run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
