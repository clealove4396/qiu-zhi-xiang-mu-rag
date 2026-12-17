from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Protocol

import numpy as np

from .tokenization import tokenize

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class HashingEmbedder:
    """离线确定性基线：字符/词特征做带符号哈希，再 L2 归一化。

    它不是语义模型，但零下载、可测试、结果可复现，适合作为项目的离线基线。
    """

    def __init__(self, dimension: int = 768, char_ngram_sizes: tuple[int, ...] = (3, 4)) -> None:
        if dimension <= 0:
            raise ValueError("dimension 必须大于 0")
        self.dimension = dimension
        self.char_ngram_sizes = char_ngram_sizes
        self.name = f"hashing-{dimension}"

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        features: Counter[str] = Counter()
        for token in tokenize(text):
            features[f"t:{token}"] += 1.0

        compact = re.sub(r"\s+", "", text.lower())
        for n in self.char_ngram_sizes:
            for i in range(max(0, len(compact) - n + 1)):
                gram = compact[i : i + n]
                if CJK_RE.search(gram) or len(gram) <= 4:
                    features[f"g{n}:{gram}"] += 0.5

        for feature, weight in features.items():
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "little")
            idx = value % self.dimension
            sign = 1.0 if ((value >> 63) & 1) else -1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.stack([self._embed_one(text) for text in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed_one(text)


class SentenceTransformerEmbedder:
    """真实语义向量：默认 BAAI/bge-small-zh-v1.5（需要 .[ml]）。"""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        query_instruction: str = QUERY_INSTRUCTION,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - 可选依赖
            raise RuntimeError(
                "使用 bge 向量模型需要安装可选依赖：pip install -e '.[ml]'"
            ) from exc
        self.model_name = model_name
        self.query_instruction = query_instruction
        self.model = SentenceTransformer(model_name)
        self.name = f"bge:{model_name}"

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        vector = self.model.encode(
            [self.query_instruction + text],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return np.asarray(vector, dtype=np.float32)


def make_embedder(kind: str = "hash", dimension: int = 768) -> Embedder:
    kind = kind.strip().lower()
    if kind in {"hash", "hashing"}:
        return HashingEmbedder(dimension=dimension)
    if kind in {"bge", "sentence-transformer", "sentence_transformers"}:
        return SentenceTransformerEmbedder()
    raise ValueError(f"未知 embedder：{kind}（可选 hash / bge）")
