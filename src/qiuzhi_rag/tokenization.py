from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

CJK_RANGE = r"\u3400-\u4dbf\u4e00-\u9fff"
TOKEN_RE = re.compile(rf"[a-zA-Z0-9_]+|[{CJK_RANGE}]+")
CJK_RE = re.compile(rf"^[{CJK_RANGE}]+$")


def tokenize(text: str) -> list[str]:
    """轻量中英文分词：拉丁词按词切，连续汉字产出单字 + 二元组。

    不依赖 jieba。单字提高召回，二元组保留局部搭配，适合演示和离线基线。
    """

    tokens: list[str] = []
    for match in TOKEN_RE.finditer(text.lower()):
        piece = match.group(0)
        if CJK_RE.match(piece):
            chars = list(piece)
            tokens.extend(chars)
            tokens.extend(chars[i] + chars[i + 1] for i in range(len(chars) - 1))
        else:
            tokens.append(piece)
    return tokens


@dataclass
class BM25Index:
    """不依赖第三方库的 BM25 Okapi 实现。"""

    tokenized_docs: list[list[str]]
    k1: float = 1.5
    b: float = 0.75

    def __post_init__(self) -> None:
        self.n_docs = len(self.tokenized_docs)
        self.doc_lengths = [len(doc) for doc in self.tokenized_docs]
        self.avgdl = (sum(self.doc_lengths) / self.n_docs) if self.n_docs else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.idf: dict[str, float] = {}

        doc_freq: Counter[str] = Counter()
        for doc_idx, tokens in enumerate(self.tokenized_docs):
            counts = Counter(tokens)
            for token, tf in counts.items():
                self.postings.setdefault(token, []).append((doc_idx, tf))
                doc_freq[token] += 1

        for token, df in doc_freq.items():
            self.idf[token] = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def scores(self, query_tokens: list[str]) -> list[float]:
        result = [0.0] * self.n_docs
        if not self.n_docs or not self.avgdl:
            return result

        for token in query_tokens:
            postings = self.postings.get(token)
            if not postings:
                continue
            idf = self.idf[token]
            for doc_idx, tf in postings:
                length_ratio = self.doc_lengths[doc_idx] / self.avgdl
                denom = tf + self.k1 * (1.0 - self.b + self.b * length_ratio)
                result[doc_idx] += idf * (tf * (self.k1 + 1.0)) / denom
        return result
