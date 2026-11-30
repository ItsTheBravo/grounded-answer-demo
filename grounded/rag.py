"""Document retrieval (RAG) with a citation guard.

The structured side of this repo answers exact figures from a database-like source with deterministic retrieval, on
purpose: a figure must never be paraphrased. Free text such as policies is different: the right chunk has to be found by
meaning-ish similarity, so this module adds a vector index. The embedder is pluggable; the default is a TF-IDF vector with
cosine similarity, which needs only numpy and runs offline. `SentenceTransformerEmbedder` is a drop-in for real embeddings.

An answer must cite chunk ids, may use only figures from the cited chunks, and every sentence must be supported by them.
Anything else falls back to quoting the best chunk verbatim, with its id.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .corpus import Chunk
from .facts import numbers_in
from .guard import OPINION, Verdict

WORD = re.compile(r"[a-z][a-z'-]+")
STOP = frozenset("a an and are as at be but by can do does for from has have how i if in is it its my no not of on or our "
                 "so than that the their then there these they this to was we what when where which who why will with you your".split())
CITE = re.compile(r"\[([a-z0-9-]+\.\d+)\]")
MIN_SCORE = 0.12            # below this the handbook is treated as not answering the question
SUPPORT = 0.6               # share of a sentence's content words that must appear in the cited chunks


def words(text: str) -> list[str]:
    return [w for w in WORD.findall(text.lower()) if w not in STOP]


class Embedder(Protocol):
    def fit(self, texts: list[str]) -> None: ...
    def embed(self, texts: list[str]) -> np.ndarray: ...


class TfidfEmbedder:
    """Sparse-as-dense TF-IDF vectors over the corpus vocabulary, L2-normalised (so a dot product is cosine similarity)."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0)

    def fit(self, texts: list[str]) -> None:
        docs = [set(words(t)) for t in texts]
        self.vocab = {w: i for i, w in enumerate(sorted(set().union(*docs)))}
        df = np.zeros(len(self.vocab))
        for d in docs:
            for w in d:
                df[self.vocab[w]] += 1
        self.idf = np.log((1 + len(docs)) / (1 + df)) + 1

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), len(self.vocab)))
        for row, text in enumerate(texts):
            for w, n in Counter(words(text)).items():
                if w in self.vocab:
                    out[row, self.vocab[w]] = (1 + math.log(n)) * self.idf[self.vocab[w]]
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class SentenceTransformerEmbedder:
    """Real embeddings: `pip install sentence-transformers`. Not exercised by the tests (it downloads a model)."""

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)

    def fit(self, texts: list[str]) -> None:
        pass

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True))


class Index:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None) -> None:
        self.chunks = chunks
        self.embedder = embedder or TfidfEmbedder()
        self.embedder.fit([c.text for c in chunks])
        self.matrix = self.embedder.embed([c.text for c in chunks])

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        scores = self.matrix @ self.embedder.embed([query])[0]
        order = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in order]


# ---- models: draft an answer that cites chunk ids ---------------------------------------------------------------
@dataclass
class RagDraft:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class ExtractiveStub:
    """Stands in for a good model: the single best-matching sentence of the top chunk, cited."""
    name = "extractive-stub"

    def draft(self, question: str, hits: list[tuple[Chunk, float]], feedback=None) -> RagDraft:
        chunk = hits[0][0]
        q = set(words(question))
        sentences = re.split(r"(?<=[.!?])\s+", chunk.text)
        best = max(sentences, key=lambda s: len(q & set(words(s))))
        return RagDraft(f"{best} [{chunk.chunk_id}]", len(question.split()) + len(chunk.text.split()), len(best.split()))


class HallucinatingStub(ExtractiveStub):
    name = "hallucinating-stub"

    def draft(self, question, hits, feedback=None):
        good = super().draft(question, hits, feedback)
        return RagDraft(good.text.replace("]", "] Exceptions are allowed for up to 7 days."), good.input_tokens, good.output_tokens)


class UncitedStub(ExtractiveStub):
    name = "uncited-stub"

    def draft(self, question, hits, feedback=None):
        good = super().draft(question, hits, feedback)
        return RagDraft(CITE.sub("", good.text).strip(), good.input_tokens, good.output_tokens)


class AnthropicRagModel:
    """The real model: needs `pip install anthropic` and ANTHROPIC_API_KEY. Not exercised by the tests."""

    SYSTEM = ("Answer the question using ONLY the numbered excerpts. After every sentence cite the excerpt id in square "
              "brackets, like [photo-standards.1]. Use no figure, name or claim that is not in the excerpts. If they do not "
              "answer the question, say so. Be brief.")

    def __init__(self, model: str | None = None, client=None) -> None:
        import os
        self.name = model or os.environ.get("GROUNDED_MODEL", "claude-haiku-5-5")
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client = client

    def draft(self, question, hits, feedback=None) -> RagDraft:
        context = "\n".join(f"[{c.chunk_id}] {c.text}" for c, _ in hits)
        user = f"Excerpts:\n{context}\n\nQuestion: {question}"
        if feedback:
            user += "\n\nYour previous answer was rejected for: " + "; ".join(feedback) + ". Answer again."
        message = self.client.messages.create(model=self.name, max_tokens=300, system=self.SYSTEM,
                                              messages=[{"role": "user", "content": user}])
        text = "".join(b.text for b in message.content if getattr(b, "type", "") == "text").strip()
        return RagDraft(text, message.usage.input_tokens, message.usage.output_tokens)


# ---- the citation guard -----------------------------------------------------------------------------------------
def check(draft: str, hits: list[tuple[Chunk, float]]) -> Verdict:
    problems: list[str] = []
    by_id = {c.chunk_id: c for c, _ in hits}
    cited = CITE.findall(draft)
    if not cited:
        problems.append("no citation")
    for cid in cited:
        if cid not in by_id:
            problems.append(f"cites {cid}, which was not retrieved")
    sources = [by_id[c] for c in cited if c in by_id]
    source_text = " ".join(c.text for c in sources)
    source_numbers = numbers_in(source_text)
    for number in sorted(numbers_in(CITE.sub("", draft)) - source_numbers):
        problems.append(f"figure {number} is not in the cited text")
    for m in OPINION.finditer(CITE.sub("", draft)):
        if m.group(0).lower() not in source_text.lower():          # a source may itself say "must"; a model may not add it
            problems.append(f"opinion or advice: '{m.group(0)}'")
    support_words = set(words(source_text))
    for sentence in re.split(r"(?<=[.!?])\s+", CITE.sub("", draft).strip()):
        content = words(sentence)
        if content and sources:
            share = sum(w in support_words for w in content) / len(content)
            if share < SUPPORT:
                problems.append(f"unsupported sentence: '{sentence[:60]}' ({share:.0%} of its words are in the cited text)")
    return Verdict(not problems, problems)


@dataclass
class RagAnswer:
    text: str
    status: str                   # "ok" | "fallback" | "no_answer"
    citations: list[str] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    attempts: int = 0
    problems: list[list[str]] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


NO_ANSWER = "The handbook does not answer that. Ask your regional manager."


class RagAssistant:
    def __init__(self, index: Index, model=None, k: int = 3, retries: int = 1, min_score: float = MIN_SCORE) -> None:
        self.index, self.model, self.k, self.retries, self.min_score = index, model or ExtractiveStub(), k, retries, min_score

    def answer(self, question: str) -> RagAnswer:
        hits = [(c, s) for c, s in self.index.search(question, self.k) if s >= self.min_score]
        if not hits:
            return RagAnswer(NO_ANSWER, "no_answer")
        result = RagAnswer("", "fallback", [c.chunk_id for c, _ in hits], [round(s, 3) for _, s in hits])
        feedback = None
        for _ in range(1 + self.retries):
            draft = self.model.draft(question, hits, feedback)
            result.attempts += 1
            result.input_tokens += draft.input_tokens
            result.output_tokens += draft.output_tokens
            verdict = check(draft.text, hits)
            if verdict.ok:
                result.text, result.status = draft.text, "ok"
                return result
            result.problems.append(verdict.problems)
            feedback = verdict.problems
        best = hits[0][0]
        result.text = f"{best.text} [{best.chunk_id}]"       # the source, verbatim, with its id
        return result
