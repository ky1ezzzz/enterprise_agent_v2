"""Qdrant dual-vector (Dense + Sparse/IDF) hybrid search repository."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient, models

from app.core.exceptions import VectorStoreError
from app.services.rag.sparse_encoder import ChineseBM25SparseEncoder

logger = logging.getLogger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


@dataclass
class RetrievedChunk:
    point_id: str
    content: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


def build_point_id(doc_id: str, chunk_index: int) -> str:
    """Deterministic UUIDv5 point ID for idempotent ingestion."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"enterprise_agent:{doc_id}:{chunk_index}"))


class QdrantHybridStore:
    """Manages Qdrant collection with named dense (COSINE) + sparse (IDF) vectors and RRF fusion."""

    def __init__(
        self,
        *,
        client: QdrantClient,
        collection_name: str,
        embeddings: Embeddings,
        sparse_encoder: ChineseBM25SparseEncoder | None = None,
    ) -> None:
        self.client = client
        self.collection_name = collection_name
        self.embeddings = embeddings
        self.sparse_encoder = sparse_encoder or ChineseBM25SparseEncoder()
        self._dense_dim: int | None = None

    def _detect_embedding_dim(self) -> int:
        if self._dense_dim is None:
            probe = self.embeddings.embed_query("dimension probe")
            self._dense_dim = len(probe)
        return self._dense_dim

    def ensure_collection(self, *, recreate: bool = False) -> int:
        """Create collection if missing and validate vector dimension compatibility."""
        dim = self._detect_embedding_dim()
        exists = self.client.collection_exists(self.collection_name)

        if exists and recreate:
            logger.info("Recreating Qdrant collection '%s' (dim=%d)", self.collection_name, dim)
            self.client.delete_collection(self.collection_name)
            exists = False

        if exists:
            info = self.client.get_collection(self.collection_name)
            vectors_cfg = info.config.params.vectors
            existing_dim: int | None = None
            if isinstance(vectors_cfg, dict) and DENSE_VECTOR_NAME in vectors_cfg:
                existing_dim = vectors_cfg[DENSE_VECTOR_NAME].size
            if existing_dim is not None and existing_dim != dim:
                raise VectorStoreError(
                    public_message="向量集合维度与当前 Embedding 模型不匹配，请使用 --recreate 重建索引",
                    internal_detail=(
                        f"Collection '{self.collection_name}' dim={existing_dim}, "
                        f"current embedding dim={dim}"
                    ),
                )
            return dim

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
        # Create payload indexes only when running against remote Qdrant server
        is_local = getattr(self.client, "_client", None).__class__.__name__ == "QdrantLocal"
        if not is_local:
            for field_name, schema in (
                ("project_names", models.PayloadSchemaType.KEYWORD),
                ("doc_id", models.PayloadSchemaType.KEYWORD),
                ("doc_type", models.PayloadSchemaType.KEYWORD),
                ("file_type", models.PayloadSchemaType.KEYWORD),
            ):
                try:
                    self.client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name=field_name,
                        field_schema=schema,
                    )
                except Exception:
                    pass
        return dim

    def delete_document_points(self, doc_id: str) -> None:
        """Remove stale chunks for a document before re-ingesting an updated version."""
        if not self.client.collection_exists(self.collection_name):
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_id",
                            match=models.MatchValue(value=doc_id),
                        )
                    ]
                )
            ),
        )

    def upsert_chunks(self, chunks: list[dict[str, Any]]) -> int:
        """Embed and upsert chunks with both dense and BM25 sparse vectors."""
        if not chunks:
            return 0
        self.ensure_collection(recreate=False)

        texts = [c["content"] for c in chunks]
        dense_vectors = self.embeddings.embed_documents(texts)

        points: list[models.PointStruct] = []
        for chunk, dense_vec in zip(chunks, dense_vectors, strict=True):
            meta = dict(chunk.get("metadata", {}))
            boosted_terms: list[str] = []
            if meta.get("file_name"):
                boosted_terms.append(str(meta["file_name"]))
            if meta.get("source_file"):
                boosted_terms.append(str(meta["source_file"]))
            for pname in meta.get("project_names", []) or []:
                boosted_terms.append(str(pname))
            if meta.get("section_path"):
                boosted_terms.append(str(meta["section_path"]))

            indices, values = self.sparse_encoder.encode_document(
                chunk["content"],
                boosted_terms=boosted_terms,
            )
            point_id = build_point_id(str(meta["doc_id"]), int(meta["chunk_index"]))
            payload = {**meta, "content": chunk["content"]}

            vectors: dict[str, Any] = {DENSE_VECTOR_NAME: dense_vec}
            if indices:
                vectors[SPARSE_VECTOR_NAME] = models.SparseVector(indices=indices, values=values)

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vectors,
                    payload=payload,
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points, wait=True)
        return len(points)

    @staticmethod
    def _build_filter(
        *,
        project_names: list[str] | None = None,
        doc_type: str | None = None,
    ) -> models.Filter | None:
        conditions: list[models.Condition] = []
        if project_names:
            conditions.append(
                models.FieldCondition(
                    key="project_names",
                    match=models.MatchAny(any=project_names),
                )
            )
        if doc_type:
            conditions.append(
                models.FieldCondition(
                    key="doc_type",
                    match=models.MatchValue(value=doc_type),
                )
            )
        return models.Filter(must=conditions) if conditions else None

    def search(
        self,
        query: str,
        *,
        mode: Literal["hybrid", "dense", "sparse"] = "hybrid",
        dense_top_k: int = 20,
        sparse_top_k: int = 20,
        limit: int = 15,
        project_names: list[str] | None = None,
        doc_type: str | None = None,
    ) -> list[RetrievedChunk]:
        """Execute hybrid (Prefetch + RRF), dense-only, or sparse-only retrieval."""
        if not self.client.collection_exists(self.collection_name):
            return []

        q_filter = self._build_filter(project_names=project_names, doc_type=doc_type)

        try:
            if mode == "dense":
                dense_vec = self.embeddings.embed_query(query)
                res = self.client.query_points(
                    collection_name=self.collection_name,
                    query=dense_vec,
                    using=DENSE_VECTOR_NAME,
                    query_filter=q_filter,
                    limit=limit,
                    with_payload=True,
                )
            elif mode == "sparse":
                indices, values = self.sparse_encoder.encode_query(query)
                if not indices:
                    return []
                res = self.client.query_points(
                    collection_name=self.collection_name,
                    query=models.SparseVector(indices=indices, values=values),
                    using=SPARSE_VECTOR_NAME,
                    query_filter=q_filter,
                    limit=limit,
                    with_payload=True,
                )
            else:
                dense_vec = self.embeddings.embed_query(query)
                indices, values = self.sparse_encoder.encode_query(query)
                prefetches: list[models.Prefetch] = [
                    models.Prefetch(
                        query=dense_vec,
                        using=DENSE_VECTOR_NAME,
                        filter=q_filter,
                        limit=dense_top_k,
                    )
                ]
                if indices:
                    prefetches.append(
                        models.Prefetch(
                            query=models.SparseVector(indices=indices, values=values),
                            using=SPARSE_VECTOR_NAME,
                            filter=q_filter,
                            limit=sparse_top_k,
                        )
                    )
                res = self.client.query_points(
                    collection_name=self.collection_name,
                    prefetch=prefetches,
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=limit,
                    with_payload=True,
                )
        except Exception as exc:
            raise VectorStoreError(
                internal_detail=f"Qdrant search failed: {exc}",
            ) from exc

        results: list[RetrievedChunk] = []
        for point in res.points:
            payload = dict(point.payload or {})
            content = str(payload.pop("content", ""))
            results.append(
                RetrievedChunk(
                    point_id=str(point.id),
                    content=content,
                    score=float(point.score or 0.0),
                    metadata=payload,
                )
            )
        return results

    def health_check(self) -> dict[str, Any]:
        try:
            collections = self.client.get_collections()
            names = [c.name for c in collections.collections]
            return {
                "status": "ok",
                "collection_exists": self.collection_name in names,
            }
        except Exception as exc:
            return {"status": "error", "detail": str(exc)[:120]}
