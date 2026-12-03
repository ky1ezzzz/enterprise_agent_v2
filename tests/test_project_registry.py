"""Tests for ProjectRegistry (filename -> parent dir path deepest-first -> fuzzy -> body -> LLM -> hot reload)."""

from __future__ import annotations

import os
import time
from pathlib import Path

from app.core.project_registry import ProjectRegistry


def test_priority1_filename_alias_match(project_registry: ProjectRegistry, tmp_path: Path) -> None:
    doc = tmp_path / "projects" / "华东行风控-实施方案(终版).md"
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text("# 实施方案\n本项目工期 8 个月。", encoding="utf-8")

    res = project_registry.match_document(doc, base_dir=tmp_path, markdown_text=doc.read_text(encoding="utf-8"))
    assert res.project_names == ["华东银行智慧风控项目"]
    assert res.source == "filename"
    assert res.confidence == 1.0


def test_priority2_parent_dir_path_deepest_first(project_registry: ProjectRegistry, tmp_path: Path) -> None:
    # Outer directory mentions project A, inner directory mentions project B -> deepest parent MUST win!
    doc = tmp_path / "华东行风控归档" / "华南农商行风控" / "2025交付" / "实施方案_v2.md"
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text("# 实施方案\n本项目工期 5 个月。", encoding="utf-8")

    res = project_registry.match_document(doc, base_dir=tmp_path, markdown_text=doc.read_text(encoding="utf-8"))
    assert res.project_names == ["华南农商行智慧风控项目"]
    assert res.source == "path"
    assert res.confidence == 0.95


def test_priority3_fuzzy_filename_and_path(project_registry: ProjectRegistry, tmp_path: Path) -> None:
    # Slight typo in directory name triggers fuzzy_path
    doc = tmp_path / "北方能源数据中台一期" / "架构说明.md"
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text("# 架构说明\n内容", encoding="utf-8")

    res = project_registry.match_document(doc, base_dir=tmp_path, markdown_text=doc.read_text(encoding="utf-8"))
    assert res.project_names == ["北方能源数据中台项目"]
    assert res.source in ("path", "fuzzy_path")


def test_priority4_body_keywords_and_ambiguous_detection(project_registry: ProjectRegistry, tmp_path: Path) -> None:
    doc = tmp_path / "misc" / "会议纪要_0315.md"
    doc.parent.mkdir(parents=True, exist_ok=True)
    body = "# 华东银行专项沟通\n本次会议讨论华东银行风控规则与上海总行风控上线进度。"
    doc.write_text(body, encoding="utf-8")

    res = project_registry.match_document(doc, base_dir=tmp_path, markdown_text=body)
    assert res.project_names == ["华东银行智慧风控项目"]
    assert res.source == "body"
    assert 0.75 <= res.confidence <= 0.90

    # Ambiguous mention of two projects equally -> returns empty + ambiguous
    ambig_body = "会议提及华东银行与华南农商行双方进度。"
    ambig = project_registry.match_document(doc, base_dir=tmp_path, markdown_text=ambig_body)
    assert ambig.project_names == []
    assert ambig.source == "ambiguous"


def test_priority5_optional_llm_matcher(project_registry: ProjectRegistry, tmp_path: Path) -> None:
    doc = tmp_path / "misc" / "附件1.md"
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text("无明显关键词正文。", encoding="utf-8")

    def fake_llm(fname: str, rel: str, excerpt: str, candidates: list[str]) -> list[str]:
        return ["北方能源数据中台项目"]

    res = project_registry.match_document(doc, base_dir=tmp_path, markdown_text="无明显关键词", llm_matcher=fake_llm)
    assert res.project_names == ["北方能源数据中台项目"]
    assert res.source == "llm"
    assert res.confidence == 0.60


def test_yaml_hot_reload_on_mtime_change(tmp_path: Path) -> None:
    cfg = tmp_path / "projects.yaml"
    cfg.write_text("projects:\n  - name: 项目甲\n    aliases: [甲项目]\n", encoding="utf-8")
    reg = ProjectRegistry(cfg)
    assert reg.match_query("甲项目预算") == ["项目甲"]

    # Update file and bump mtime explicitly
    cfg.write_text(
        "projects:\n  - name: 项目甲\n    aliases: [甲项目]\n  - name: 项目乙\n    aliases: [乙项目]\n",
        encoding="utf-8",
    )
    future = time.time() + 5
    os.utime(cfg, (future, future))
    assert reg.match_query("乙项目进度") == ["项目乙"]
