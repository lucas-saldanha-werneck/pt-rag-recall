"""Retrievers, fusion and metrics. Standard library only."""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

# Small Portuguese stopword list (function words only).
STOP = set(
    "a o as os um uma de do da dos das em no na nos nas por para com sem e ou que "
    "se ao aos à às é são ser ter tem deve devem pode podem como qual quais quando "
    "onde quanto quantos quantas quem meu minha mais ate até depois antes sobre eu "
    "foi vai ja já isso esse essa".split()
)


def fold(text: str) -> str:
    """Lowercase and strip accents."""
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def tokens_raw(text: str) -> list[str]:
    """Naive tokens: lowercase, split on non-letters, keep accents."""
    return re.findall(r"[^\W\d_]+|\d+", text.lower())


def stem(word: str) -> str:
    """Very light Portuguese suffix stripping (plural and a few common endings)."""
    for suf in ("mente", "coes", "cao", "oes", "ais", "eis", "res", "s"):
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            return word[: -len(suf)]
    return word


def tokens_norm(text: str) -> list[str]:
    """Normalized tokens: accent folding, stopwords removed, light stemming."""
    out = []
    for t in re.findall(r"[a-z]+|\d+", fold(text)):
        if t in STOP or fold(t) in STOP:
            continue
        out.append(stem(t))
    return out


class BM25:
    def __init__(self, docs: dict[str, str], tokenizer, k1: float = 1.5, b: float = 0.75):
        self.tok = tokenizer
        self.k1, self.b = k1, b
        self.tf = {i: Counter(tokenizer(t)) for i, t in docs.items()}
        self.len = {i: sum(c.values()) for i, c in self.tf.items()}
        self.avg = sum(self.len.values()) / max(len(self.len), 1)
        df = Counter()
        for c in self.tf.values():
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def scores(self, query: str) -> dict[str, float]:
        q = self.tok(query)
        res = {}
        for i, tf in self.tf.items():
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
                s += self.idf[t] * f * (self.k1 + 1) / denom
            res[i] = s
        return res


class CharNgram:
    """Cosine over TF-IDF of character 3-grams on folded text.
    A cheap, offline stand-in for a dense retriever (it is NOT an embedding model)."""

    def __init__(self, docs: dict[str, str], n: int = 3):
        self.n = n
        self.vec = {i: self._tf(t) for i, t in docs.items()}
        df = Counter()
        for v in self.vec.values():
            df.update(v.keys())
        N = len(docs)
        self.idf = {g: math.log(1 + N / d) for g, d in df.items()}
        self.norm = {i: self._norm(v) for i, v in self.vec.items()}

    def _tf(self, text: str) -> Counter:
        words = [w for w in re.findall(r"[a-z]+|\d+", fold(text)) if w not in STOP]
        c = Counter()
        for w in words:
            w = f" {w} "
            for k in range(len(w) - self.n + 1):
                c[w[k : k + self.n]] += 1
        return c

    def _norm(self, v: Counter) -> float:
        return math.sqrt(sum((f * self.idf.get(g, 0)) ** 2 for g, f in v.items())) or 1.0

    def scores(self, query: str) -> dict[str, float]:
        q = self._tf(query)
        qn = self._norm(q)
        out = {}
        for i, v in self.vec.items():
            dot = sum(f * self.idf.get(g, 0) * v[g] * self.idf[g] for g, f in q.items() if g in v)
            out[i] = dot / (qn * self.norm[i])
        return out


def rank(scores: dict[str, float], keep_zero: bool = False) -> list[str]:
    """Ids by score, highest first. Ties break by id so results are deterministic.
    Score-0 documents are dropped by default: they are not matches, and when they
    stay in, their id order leaks into fusion as fake rank signal."""
    items = [(i, s) for i, s in scores.items() if keep_zero or s > 0]
    return [i for i, _ in sorted(items, key=lambda kv: (-kv[1], kv[0]))]


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion."""
    s: dict[str, float] = {}
    for r in rankings:
        for pos, i in enumerate(r, start=1):
            s[i] = s.get(i, 0.0) + 1.0 / (k + pos)
    return rank(s)


def recall_at_k(ranked: list[str], expected: list[str], k: int) -> float:
    if not expected:
        raise ValueError("expected must not be empty")
    return len(set(ranked[:k]) & set(expected)) / len(set(expected))


def reciprocal_rank(ranked: list[str], expected: list[str]) -> float:
    for pos, i in enumerate(ranked, start=1):
        if i in expected:
            return 1.0 / pos
    return 0.0


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{n}: invalid JSON ({e.msg})") from e
    return rows


def build_retrievers(docs: dict[str, str]) -> dict:
    """name -> function(query) -> ranked id list."""
    raw = BM25(docs, tokens_raw)
    norm = BM25(docs, tokens_norm)
    chars = CharNgram(docs)
    return {
        "bm25-raw": lambda q: rank(raw.scores(q)),
        "bm25-norm": lambda q: rank(norm.scores(q)),
        "char-ngram": lambda q: rank(chars.scores(q)),
        "hybrid-rrf": lambda q: rrf([rank(norm.scores(q)), rank(chars.scores(q))]),
        # Same fusion, but score-0 documents stay in the lists (the common bug).
        "hybrid-rrf-keep-zeros": lambda q: rrf(
            [rank(norm.scores(q), True), rank(chars.scores(q), True)]
        ),
    }


def evaluate(docs: dict[str, str], golden: list[dict], ks=(1, 3, 5)) -> dict:
    ids = set(docs)
    for g in golden:
        missing = [e for e in g["expected"] if e not in ids]
        if missing:
            raise ValueError(f"golden question {g['q']!r} expects unknown ids {missing}")
    result = {}
    for name, fn in build_retrievers(docs).items():
        per_q = []
        for g in golden:
            r = fn(g["q"])
            per_q.append(
                {
                    "q": g["q"],
                    "expected": g["expected"],
                    "top3": r[:3],
                    "rr": reciprocal_rank(r, g["expected"]),
                    **{f"recall@{k}": recall_at_k(r, g["expected"], k) for k in ks},
                }
            )
        n = len(per_q)
        result[name] = {
            "mrr": sum(p["rr"] for p in per_q) / n,
            **{f"recall@{k}": sum(p[f"recall@{k}"] for p in per_q) / n for k in ks},
            "questions": per_q,
        }
    return result
