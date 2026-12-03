"""Offline CLI for document type detection, Docling conversion, project matching & Qdrant ingestion."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Ensure project root is importable when running as `python scripts/ingest_docs.py`
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from qdrant_client import QdrantClient

from app.core.config import get_settings
from app.core.logging import setup_logging
from app.core.project_registry import ProjectRegistry
from app.ingestion.chunker import ContextualMarkdownChunker
from app.ingestion.docling_converter import DoclingMarkdownConverter
from app.ingestion.pipeline import OfflineIngestionPipeline
from app.llm.factory import create_chat_model, create_embeddings
from app.services.rag.sparse_encoder import ChineseBM25SparseEncoder
from app.services.rag.vector_store import QdrantHybridStore

logger = logging.getLogger(__name__)


def _build_llm_matcher(settings) -> object:
    llm = create_chat_model(settings)

    def _match(filename: str, rel_path: str, excerpt: str, candidates: list[str]) -> list[str]:
        prompt = (
            "你是企业文档分类助手。请根据文件名、相对路径和正文开头，从候选项目列表中选出文档所属项目。\n"
            f"候选项目：{json.dumps(candidates, ensure_ascii=False)}\n"
            f"文件名：{filename}\n"
            f"相对路径：{rel_path}\n"
            f"正文开头：\n{excerpt}\n\n"
            '仅输出 JSON 数组，例如 ["项目名"]；若不属于任何特定项目输出 []。'
        )
        resp = llm.invoke(prompt)
        content = str(resp.content).strip()
        start, end = content.find("["), content.rfind("]")
        if start != -1 and end != -1 and end > start:
            parsed = json.loads(content[start : end + 1])
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        return []

    return _match


def main() -> int:
    parser = argparse.ArgumentParser(
        description="企业知识库离线入库工具（Docling 转 Markdown + 项目识别 + Qdrant 双向量入库）"
    )
    parser.add_argument("--input-dir", default="./data/knowledge_docs", help="待入库文档目录")
    parser.add_argument(
        "--export-md-dir",
        default="./data/parsed_md",
        help="Docling 转换后的 Markdown 缓存目录（留空则不缓存）",
    )
    parser.add_argument(
        "--report-csv",
        default="./reports/ingest/project_match_report.csv",
        help="项目识别核对报表输出路径",
    )
    parser.add_argument("--recreate", action="store_true", help="重建 Qdrant 集合（切换 Embedding 模型时必选）")
    parser.add_argument("--llm-match", action="store_true", help="启用第 5 级 LLM 兜底项目识别")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(settings.log_level)
    if settings.hf_endpoint:
        os.environ.setdefault("HF_ENDPOINT", settings.hf_endpoint)

    if settings.qdrant_mode == "local":
        client = QdrantClient(path=settings.qdrant_local_path)
    else:
        client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)

    embeddings = create_embeddings(settings)
    sparse_encoder = ChineseBM25SparseEncoder(title_boost=settings.rag_title_boost)
    store = QdrantHybridStore(
        client=client,
        collection_name=settings.qdrant_collection_name,
        embeddings=embeddings,
        sparse_encoder=sparse_encoder,
    )
    registry = ProjectRegistry(
        yaml_path=settings.project_registry_path,
        fuzzy_threshold=settings.project_fuzzy_threshold,
    )
    converter = DoclingMarkdownConverter(export_md_dir=args.export_md_dir or None)
    chunker = ContextualMarkdownChunker()
    llm_matcher = _build_llm_matcher(settings) if args.llm_match else None

    pipeline = OfflineIngestionPipeline(
        store=store,
        registry=registry,
        converter=converter,
        chunker=chunker,
        llm_matcher=llm_matcher,
    )
    summary = pipeline.ingest_directory(
        input_dir=args.input_dir,
        recreate=args.recreate,
        report_csv_path=args.report_csv,
    )
    logger.info(
        "Ingestion finished: total=%d, ingested=%d, skipped=%d, failed=%d, chunks=%d, report=%s",
        summary.total_files,
        summary.ingested_files,
        summary.skipped_files,
        summary.failed_files,
        summary.total_chunks,
        summary.report_path,
    )
    return 0 if summary.failed_files == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
