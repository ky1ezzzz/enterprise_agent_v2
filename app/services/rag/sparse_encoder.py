"""Chinese BM25-style sparse vector encoder using jieba + deterministic 32-bit hashing."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

import jieba

# Suppress verbose jieba startup logs
jieba.setLogLevel(20)

_TOKEN_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9_.-]+")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一个", "上", "也",
        "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好", "自己", "这", "那",
        "与", "及", "等", "为", "以", "对", "中", "按", "将", "或", "之", "于", "而", "但", "并",
        "请问", "一下", "什么", "哪些", "如何", "怎么", "多少", "可以", "需要", "进行", "相关",
        "the", "a", "an", "of", "to", "in", "for", "on", "and", "or", "is", "are", "be",
    }
)


def _hash_token(token: str) -> int:
    """Deterministic unsigned 31-bit integer index for Qdrant SparseVector."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") & 0x7FFFFFFF


class ChineseBM25SparseEncoder:
    """Generates BM25 TF-saturated sparse vectors paired with Qdrant Modifier.IDF."""

    def __init__(
        self,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        avg_doc_len: float = 220.0,
        title_boost: float = 2.5,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.avg_doc_len = avg_doc_len
        self.title_boost = title_boost

    def tokenize(self, text: str) -> list[str]:
        if not text:
            return []
        tokens: list[str] = []
        for raw in jieba.cut_for_search(text):
            tok = raw.strip().lower()
            if not tok or tok in _STOPWORDS:
                continue
            if not _TOKEN_RE.fullmatch(tok):
                continue
            if len(tok) == 1 and tok.isascii():
                continue
            tokens.append(tok)
        return tokens

    def encode_document(
        self,
        text: str,
        *,
        boosted_terms: list[str] | None = None,
    ) -> tuple[list[int], list[float]]:
        """Encode a document chunk with BM25 TF saturation + title/project term boosting."""
        body_tokens = self.tokenize(text)
        boost_tokens: list[str] = []
        for item in boosted_terms or []:
            boost_tokens.extend(self.tokenize(item))

        if not body_tokens and not boost_tokens:
            return [], []

        doc_len = max(len(body_tokens), 1)
        counts: dict[str, float] = Counter(body_tokens)
        for tok in boost_tokens:
            counts[tok] = counts.get(tok, 0.0) + self.title_boost

        idx_weights: dict[int, float] = {}
        norm = 1.0 - self.b + self.b * (doc_len / self.avg_doc_len)
        for tok, tf in counts.items():
            weight = (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)
            idx = _hash_token(tok)
            idx_weights[idx] = idx_weights.get(idx, 0.0) + round(weight, 6)

        sorted_items = sorted(idx_weights.items(), key=lambda x: x[0])
        return [i for i, _ in sorted_items], [v for _, v in sorted_items]

    def encode_query(self, query: str) -> tuple[list[int], list[float]]:
        """Encode query into sparse vector (sublinear TF weights; Qdrant applies IDF)."""
        tokens = self.tokenize(query)
        if not tokens:
            return [], []
        counts = Counter(tokens)
        idx_weights: dict[int, float] = {}
        for tok, tf in counts.items():
            weight = 1.0 + math.log(tf)
            idx = _hash_token(tok)
            idx_weights[idx] = idx_weights.get(idx, 0.0) + round(weight, 6)
        sorted_items = sorted(idx_weights.items(), key=lambda x: x[0])
        return [i for i, _ in sorted_items], [v for _, v in sorted_items]
