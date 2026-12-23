"""语义匹配：BM25 + TF-IDF 余弦双路召回，RRF（Reciprocal Rank Fusion）融合。

设计口径（诚实标注）：
- 无外部 embedding 模型依赖：中文用字二元组（bigram）+ 英文/数字词切分，
  属于词面语义（lexical-semantic）匹配，不是神经语义向量；同义词靠
  core.LEXICON 别名归一化补充（如“检索增强”→RAG 词元）。
- BM25 擅长精确术语命中与词频饱和，TF-IDF 余弦擅长整体主题相似，
  两路排名用 RRF 融合（k=60，信息检索常用常数），避免量纲不一致。
- 用途：JD 职责句 → 简历原子事实召回（证据定位），以及 JD-简历
  整体语义分（四维打分的 semantic 维可切换为混合召回版）。
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .core import LEXICON, _alias_hit

_TOKEN_RE = re.compile(r"[a-z][a-z0-9+#./-]*|\d+(?:\.\d+)?%?|[\u4e00-\u9fff]+")
_STOP = {
    "的",
    "了",
    "与",
    "和",
    "及",
    "或",
    "在",
    "是",
    "为",
    "等",
    "中",
    "对",
    "要求",
    "负责",
    "参与",
    "具备",
    "熟悉",
    "掌握",
    "相关",
    "经验",
    "能力",
}


def tokenize(text: str) -> list[str]:
    """切词：英文/数字整词 + 中文 bigram + 技能别名归一化词元。"""
    t = (text or "").lower()
    tokens: list[str] = []
    for m in _TOKEN_RE.finditer(t):
        w = m.group(0)
        if re.fullmatch(r"[\u4e00-\u9fff]+", w):
            if len(w) == 1:
                if w not in _STOP:
                    tokens.append(w)
            else:
                tokens += [w[i : i + 2] for i in range(len(w) - 1) if w[i : i + 2] not in _STOP]
        elif len(w) >= 2 or w in {"c", "r"}:
            tokens.append(w.strip("./-"))
    # 技能归一化：命中任一别名即加 canonical 词元，让“检索增强”与“RAG”互通
    for canon, aliases in LEXICON.items():
        if any(_alias_hit(a, t) for a in aliases):
            tokens.append(f"skill:{canon.lower()}")
    return [x for x in tokens if x]


class HybridRetriever:
    """对一组文档建 BM25 + TF-IDF 索引，RRF 融合两路排名。"""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(d) for d in docs]
        self.doc_tf = [Counter(toks) for toks in self.doc_tokens]
        self.doc_len = [max(len(toks), 1) for toks in self.doc_tokens]
        self.avg_len = sum(self.doc_len) / len(self.doc_len) if docs else 1.0
        n = len(docs)
        df: Counter[str] = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        # BM25 idf（+0.5 平滑）与 TF-IDF idf（log 平滑）分别计算
        self.bm25_idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.tfidf_idf = {w: math.log((n + 1) / (c + 1)) + 1.0 for w, c in df.items()}
        self.doc_vec = [self._tfidf_vec(tf) for tf in self.doc_tf]
        self.doc_norm = [math.sqrt(sum(v * v for v in vec.values())) or 1.0 for vec in self.doc_vec]

    def _tfidf_vec(self, tf: Counter[str]) -> dict[str, float]:
        return {w: (1 + math.log(c)) * self.tfidf_idf.get(w, 1.0) for w, c in tf.items()}

    def bm25_scores(self, query: str) -> list[float]:
        q = tokenize(query)
        scores = [0.0] * len(self.docs)
        for w in q:
            idf = self.bm25_idf.get(w)
            if idf is None:
                continue
            for i, tf in enumerate(self.doc_tf):
                f = tf.get(w, 0)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avg_len)
                scores[i] += idf * f * (self.k1 + 1) / denom
        return scores

    def tfidf_scores(self, query: str) -> list[float]:
        qv = self._tfidf_vec(Counter(tokenize(query)))
        qnorm = math.sqrt(sum(v * v for v in qv.values())) or 1.0
        out = []
        for i, vec in enumerate(self.doc_vec):
            dot = sum(qv[w] * vec.get(w, 0.0) for w in qv)
            out.append(dot / (qnorm * self.doc_norm[i]))
        return out

    @staticmethod
    def _ranks(scores: list[float]) -> dict[int, int]:
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        return {idx: r + 1 for r, idx in enumerate(order) if scores[idx] > 0}

    def search(self, query: str, top_k: int = 3, mode: str = "hybrid") -> list[dict]:
        """mode: bm25 | tfidf | hybrid(RRF)。返回 [{index, doc, score, ...}]。"""
        bm = self.bm25_scores(query)
        tf = self.tfidf_scores(query)
        if mode == "bm25":
            fused = bm
        elif mode == "tfidf":
            fused = tf
        else:
            rb, rt = self._ranks(bm), self._ranks(tf)
            fused = [0.0] * len(self.docs)
            for i in range(len(self.docs)):
                if i in rb:
                    fused[i] += 1.0 / (60 + rb[i])
                if i in rt:
                    fused[i] += 1.0 / (60 + rt[i])
        order = sorted(range(len(self.docs)), key=lambda i: -fused[i])
        return [
            {
                "index": i,
                "doc": self.docs[i],
                "score": round(fused[i], 6),
                "bm25": round(bm[i], 4),
                "tfidf": round(tf[i], 4),
            }
            for i in order[:top_k]
            if fused[i] > 0
        ]


def semantic_similarity(jd_text: str, resume_text: str, mode: str = "hybrid") -> float:
    """JD 全文对简历全文的语义相似度，归一化到 [0,1]。

    hybrid 用两路分数的调和式归一：bm25 经 x/(x+8) 饱和映射后与
    tfidf 余弦取均值；单路模式直接返回对应归一化分数，供消融对比。
    """
    if not (jd_text or "").strip() or not (resume_text or "").strip():
        return 0.0
    r = HybridRetriever([resume_text])
    bm = r.bm25_scores(jd_text)[0]
    tf = r.tfidf_scores(jd_text)[0]
    bm_norm = bm / (bm + 8.0) if bm > 0 else 0.0
    if mode == "bm25":
        return round(bm_norm, 4)
    if mode == "tfidf":
        return round(max(tf, 0.0), 4)
    return round((bm_norm + max(tf, 0.0)) / 2, 4)


def evidence_recall(
    jd_sentences: list[str], fact_texts: list[str], top_k: int = 2, mode: str = "hybrid"
) -> list[dict]:
    """每条 JD 职责句召回最相关简历事实（证据定位）。"""
    if not fact_texts:
        return [{"query": q, "hits": []} for q in jd_sentences]
    r = HybridRetriever(fact_texts)
    return [{"query": q, "hits": r.search(q, top_k=top_k, mode=mode)} for q in jd_sentences]
