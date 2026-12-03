"""Tests for offline RAGAS evaluation runner, project_isolation_rate, and --compare-modes reporting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.core.project_registry import ProjectRegistry
from app.evaluation.ragas_runner import (
    RagasEvaluator,
    compute_project_isolation_rate,
    load_eval_dataset,
)
from app.ingestion.pipeline import OfflineIngestionPipeline
from app.schemas.rag import KnowledgeSearchResponse, RagCitation
from app.services.rag.knowledge_service import KnowledgeRagService
from app.services.rag.reranker import OllamaReranker
from app.services.rag.scope_resolver import ScopeResolver
from app.services.rag.vector_store import QdrantHybridStore
from tests.conftest import FakeChatModel, ROOT_DIR


def test_project_isolation_rate_calculation() -> None:
    samples = load_eval_dataset(ROOT_DIR / "data" / "eval" / "rag_eval_dataset.jsonl")
    assert len(samples) == 14

    # Pick 2 project samples: one passes, one leaks wrong project
    proj_samples = [s for s in samples if s.expected_projects][:2]
    resp_ok = KnowledgeSearchResponse(
        query=proj_samples[0].question,
        citations=[
            RagCitation(
                index=1,
                doc_id="d1",
                file_name="f1.md",
                source_file="projects/f1.md",
                project_names=proj_samples[0].expected_projects,
            )
        ],
    )
    resp_leak = KnowledgeSearchResponse(
        query=proj_samples[1].question,
        citations=[
            RagCitation(
                index=1,
                doc_id="d2",
                file_name="f2.md",
                source_file="projects/f2.md",
                project_names=["华南农商行智慧风控项目"],  # wrong sibling project!
            )
        ],
    )
    rate, flags = compute_project_isolation_rate(proj_samples, [resp_ok, resp_leak])
    assert flags == [True, False]
    assert rate == 0.5


@pytest.mark.asyncio
async def test_ragas_compare_modes_generates_json_and_md_reports(
    memory_hybrid_store: QdrantHybridStore,
    project_registry: ProjectRegistry,
    tmp_path: Path,
) -> None:
    pipeline = OfflineIngestionPipeline(store=memory_hybrid_store, registry=project_registry)
    pipeline.ingest_directory(ROOT_DIR / "data" / "knowledge_docs", recreate=True, report_csv_path=None)

    rag = KnowledgeRagService(
        store=memory_hybrid_store,
        scope_resolver=ScopeResolver(project_registry),
        reranker=OllamaReranker(provider="none"),
        llm=FakeChatModel(text_reply="根据 [K 1] 回答。"),
    )

    def mock_ragas(records: list[dict[str, object]]) -> dict[str, float]:
        assert len(records) == 5
        return {
            "llm_context_precision_with_reference": 0.88,
            "context_recall": 0.91,
            "faithfulness": 0.95,
            "answer_relevancy": 0.90,
        }

    samples = load_eval_dataset(ROOT_DIR / "data" / "eval" / "rag_eval_dataset.jsonl")
    # Include both policy and project isolation samples
    subset = [samples[0], samples[8], samples[10], samples[12], samples[13]]

    evaluator = RagasEvaluator(rag_service=rag, ragas_eval_fn=mock_ragas)
    reports, json_path, md_path = await evaluator.run(
        subset,
        compare_modes=True,
        output_dir=tmp_path / "ragas_out",
    )

    assert [r.mode_label for r in reports] == ["dense", "hybrid", "hybrid+rerank"]
    # Project isolation rate must be 1.0 across all 4 project samples!
    for rep in reports:
        assert rep.metrics["project_isolation_rate"] == 1.0

    assert json_path.exists()
    assert md_path.exists()
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(parsed["modes"]) == 3
    md_text = md_path.read_text(encoding="utf-8")
    assert "project_isolation_rate" in md_text
    assert "`hybrid+rerank`" in md_text
