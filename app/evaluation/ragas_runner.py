"""Offline RAGAS evaluation runner with project_isolation_rate and retrieval mode comparison."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from app.schemas.rag import KnowledgeSearchResponse
from app.services.rag.knowledge_service import KnowledgeRagService

logger = logging.getLogger(__name__)


@dataclass
class EvalSample:
    id: str
    category: str
    question: str
    ground_truth: str
    expected_projects: list[str] = field(default_factory=list)


@dataclass
class ModeEvalReport:
    mode_label: str
    search_mode: Literal["dense", "hybrid", "sparse"]
    use_rerank: bool
    sample_count: int
    metrics: dict[str, float]
    per_sample: list[dict[str, Any]] = field(default_factory=list)


def load_eval_dataset(path: str | Path) -> list[EvalSample]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {p}")
    samples: list[EvalSample] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        samples.append(
            EvalSample(
                id=str(obj.get("id", len(samples) + 1)),
                category=str(obj.get("category", "general")),
                question=str(obj["question"]),
                ground_truth=str(obj["ground_truth"]),
                expected_projects=list(obj.get("expected_projects", []) or []),
            )
        )
    return samples


def compute_project_isolation_rate(
    samples: list[EvalSample],
    responses: list[KnowledgeSearchResponse],
) -> tuple[float, list[bool | None]]:
    """Deterministic zero-LLM metric checking that project-scoped queries don't leak sibling project chunks.

    - For single expected project [P]: passes iff retrieved citations exist and EVERY cited chunk
      either belongs to P or is a non-project general doc (no chunks from other projects!).
    - For multi expected projects [P1, P2]: passes iff ALL expected projects appear in cited chunks
      and no unrelated project leaks in.
    - For non-project samples (expected_projects=[]): excluded from denominator (marked None).
    """
    flags: list[bool | None] = []
    applicable = 0
    passed = 0

    for sample, resp in zip(samples, responses, strict=True):
        if not sample.expected_projects:
            flags.append(None)
            continue
        applicable += 1
        expected_set = set(sample.expected_projects)
        cited_projects: set[str] = set()
        leaked = False

        for cite in resp.citations:
            for pname in cite.project_names:
                cited_projects.add(pname)
                if pname not in expected_set:
                    leaked = True

        ok = bool(resp.citations) and (not leaked) and expected_set.issubset(cited_projects)
        flags.append(ok)
        if ok:
            passed += 1

    rate = round(passed / applicable, 4) if applicable > 0 else 1.0
    return rate, flags


class RagasEvaluator:
    """Runs KnowledgeRagService on golden samples and computes RAGAS + project_isolation_rate."""

    def __init__(
        self,
        *,
        rag_service: KnowledgeRagService,
        ragas_eval_fn: Callable[[list[dict[str, Any]]], dict[str, float]] | None = None,
    ) -> None:
        self.rag_service = rag_service
        self._ragas_eval_fn = ragas_eval_fn

    def _run_ragas_metrics(
        self,
        records: list[dict[str, Any]],
        *,
        judge_llm: Any = None,
        judge_embeddings: Any = None,
    ) -> dict[str, float]:
        if self._ragas_eval_fn is not None:
            return self._ragas_eval_fn(records)

        try:
            from ragas import EvaluationDataset, SingleTurnSample, evaluate
            from ragas.embeddings import LangchainEmbeddingsWrapper
            from ragas.llms import LangchainLLMWrapper
            from ragas.metrics import (
                Faithfulness,
                LLMContextPrecisionWithReference,
                LLMContextRecall,
                ResponseRelevancy,
            )
        except ImportError as exc:
            raise RuntimeError(
                "RAGAS 未安装，请先运行 `uv sync --extra eval` 安装评测可选依赖"
            ) from exc

        dataset = EvaluationDataset(
            samples=[
                SingleTurnSample(
                    user_input=r["user_input"],
                    response=r["response"],
                    retrieved_contexts=r["retrieved_contexts"],
                    reference=r["reference"],
                )
                for r in records
            ]
        )
        wrapped_llm = LangchainLLMWrapper(judge_llm) if judge_llm is not None else None
        wrapped_emb = (
            LangchainEmbeddingsWrapper(judge_embeddings) if judge_embeddings is not None else None
        )
        metrics = [
            LLMContextPrecisionWithReference(llm=wrapped_llm),
            LLMContextRecall(llm=wrapped_llm),
            Faithfulness(llm=wrapped_llm),
            ResponseRelevancy(llm=wrapped_llm, embeddings=wrapped_emb),
        ]
        result = evaluate(dataset=dataset, metrics=metrics, llm=wrapped_llm, embeddings=wrapped_emb)
        df = result.to_pandas()
        summary: dict[str, float] = {}
        for col in df.columns:
            if col in ("user_input", "response", "retrieved_contexts", "reference"):
                continue
            vals = [float(v) for v in df[col].dropna().tolist()]
            if vals:
                summary[str(col)] = round(sum(vals) / len(vals), 4)
        return summary

    async def evaluate_mode(
        self,
        samples: list[EvalSample],
        *,
        mode_label: str,
        search_mode: Literal["dense", "hybrid", "sparse"],
        use_rerank: bool,
        judge_llm: Any = None,
        judge_embeddings: Any = None,
    ) -> ModeEvalReport:
        responses: list[KnowledgeSearchResponse] = []
        ragas_records: list[dict[str, Any]] = []

        for sample in samples:
            resp = await self.rag_service.search_and_answer(
                sample.question,
                search_mode=search_mode,
                use_rerank=use_rerank,
                generate_answer=True,
            )
            responses.append(resp)
            ragas_records.append(
                {
                    "user_input": sample.question,
                    "response": resp.answer,
                    "retrieved_contexts": resp.contexts or ["（未检索到文档）"],
                    "reference": sample.ground_truth,
                }
            )

        isolation_rate, isolation_flags = compute_project_isolation_rate(samples, responses)
        ragas_scores = self._run_ragas_metrics(
            ragas_records,
            judge_llm=judge_llm,
            judge_embeddings=judge_embeddings,
        )
        all_metrics = {**ragas_scores, "project_isolation_rate": isolation_rate}

        per_sample: list[dict[str, Any]] = []
        for s, resp, iso_ok in zip(samples, responses, isolation_flags, strict=True):
            per_sample.append(
                {
                    "id": s.id,
                    "category": s.category,
                    "question": s.question,
                    "expected_projects": s.expected_projects,
                    "resolved_projects": resp.resolved_projects,
                    "cited_files": [c.source_file for c in resp.citations],
                    "project_isolation_passed": iso_ok,
                    "answer_preview": resp.answer[:200],
                }
            )

        return ModeEvalReport(
            mode_label=mode_label,
            search_mode=search_mode,
            use_rerank=use_rerank,
            sample_count=len(samples),
            metrics=all_metrics,
            per_sample=per_sample,
        )

    async def run(
        self,
        samples: list[EvalSample],
        *,
        compare_modes: bool = False,
        output_dir: str | Path = "./reports/ragas",
        judge_llm: Any = None,
        judge_embeddings: Any = None,
    ) -> tuple[list[ModeEvalReport], Path, Path]:
        if compare_modes:
            plans: list[tuple[str, Literal["dense", "hybrid", "sparse"], bool]] = [
                ("dense", "dense", False),
                ("hybrid", "hybrid", False),
                ("hybrid+rerank", "hybrid", True),
            ]
        else:
            plans = [("hybrid+rerank", "hybrid", True)]

        reports: list[ModeEvalReport] = []
        for label, smode, rerank in plans:
            rep = await self.evaluate_mode(
                samples,
                mode_label=label,
                search_mode=smode,
                use_rerank=rerank,
                judge_llm=judge_llm,
                judge_embeddings=judge_embeddings,
            )
            reports.append(rep)

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        json_path = out_dir / f"ragas_report_{ts}.json"
        md_path = out_dir / f"ragas_report_{ts}.md"

        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "sample_count": len(samples),
            "modes": [
                {
                    "mode": r.mode_label,
                    "search_mode": r.search_mode,
                    "use_rerank": r.use_rerank,
                    "metrics": r.metrics,
                    "per_sample": r.per_sample,
                }
                for r in reports
            ],
        }
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        md_path.write_text(self._render_markdown(reports), encoding="utf-8")
        return reports, json_path, md_path

    @staticmethod
    def _render_markdown(reports: list[ModeEvalReport]) -> str:
        metric_keys: list[str] = []
        for r in reports:
            for k in r.metrics:
                if k not in metric_keys:
                    metric_keys.append(k)

        lines = [
            "# 企业知识库 RAGAS 检索评测报告",
            "",
            f"- 评测样本数：{reports[0].sample_count if reports else 0}",
            f"- 评测模式：{', '.join(r.mode_label for r in reports)}",
            "",
            "## 指标汇总对比",
            "",
            "| 检索模式 | " + " | ".join(metric_keys) + " |",
            "| :--- | " + " | ".join([":---:" for _ in metric_keys]) + " |",
        ]
        for r in reports:
            vals = [f"{r.metrics.get(k, 0.0):.4f}" for k in metric_keys]
            lines.append(f"| `{r.mode_label}` | " + " | ".join(vals) + " |")

        lines.extend(["", "## 项目防串台抽检明细", ""])
        if reports:
            latest = reports[-1]
            lines.append("| 样本 ID | 类别 | 期望项目 | 识别项目 | 命中文档 | 防串台通过 |")
            lines.append("| :--- | :--- | :--- | :--- | :--- | :---: |")
            for item in latest.per_sample:
                if not item["expected_projects"]:
                    continue
                passed = "✅" if item["project_isolation_passed"] else "❌"
                lines.append(
                    f"| {item['id']} | {item['category']} | "
                    f"{', '.join(item['expected_projects'])} | "
                    f"{', '.join(item['resolved_projects']) or '-'} | "
                    f"{', '.join(item['cited_files'][:3]) or '-'} | {passed} |"
                )
        return "\n".join(lines) + "\n"
