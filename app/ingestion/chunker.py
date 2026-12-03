"""Markdown header-aware chunking with contextual identity headers to prevent project confusion."""

from __future__ import annotations

from typing import Any

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from app.ingestion.metadata_parser import DocumentMetadata


class ContextualMarkdownChunker:
    """Splits Markdown by headings then Chinese-aware separators, prepending a contextual identity header."""

    def __init__(
        self,
        *,
        chunk_size: int = 750,
        chunk_overlap: int = 120,
    ) -> None:
        self.header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "h1"),
                ("##", "h2"),
                ("###", "h3"),
            ],
            strip_headers=False,
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        )

    @staticmethod
    def _build_context_header(meta: DocumentMetadata, section_path: str) -> str:
        project_label = "、".join(meta.project_names) if meta.project_names else "企业通用知识"
        return (
            f"【文档来源】{meta.file_name}\n"
            f"【所属项目】{project_label}\n"
            f"【文档路径】{meta.source_file}\n"
            f"【所属章节】{section_path or '正文'}\n"
            f"---\n"
        )

    def chunk(self, markdown_text: str, meta: DocumentMetadata) -> list[dict[str, Any]]:
        if not markdown_text or not markdown_text.strip():
            return []

        header_docs = self.header_splitter.split_text(markdown_text)
        if not header_docs:
            header_docs = []

        chunks: list[dict[str, Any]] = []
        chunk_idx = 0
        base_payload = meta.to_payload()

        for hdoc in header_docs:
            h_meta = hdoc.metadata or {}
            sections = [str(h_meta[k]).strip() for k in ("h1", "h2", "h3") if h_meta.get(k)]
            section_path = " > ".join(sections) if sections else "正文"
            sub_texts = self.text_splitter.split_text(hdoc.page_content)

            for sub in sub_texts:
                body = sub.strip()
                if not body:
                    continue
                header = self._build_context_header(meta, section_path)
                chunks.append(
                    {
                        "content": f"{header}{body}",
                        "metadata": {
                            **base_payload,
                            "section_path": section_path,
                            "chunk_index": chunk_idx,
                        },
                    }
                )
                chunk_idx += 1

        return chunks
