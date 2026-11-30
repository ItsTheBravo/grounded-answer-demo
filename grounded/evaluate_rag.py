"""Evaluation of the document-retrieval side: does the right chunk come back, and do bad drafts get caught?

    py -m grounded.evaluate_rag

Retrieval: recall@1, recall@3 and mean reciprocal rank over answerable questions; for unanswerable ones, how often the
assistant correctly says the handbook does not answer. Answers: how often the final answer cites the right chunk and
passes the citation guard, and how often a model's draft was rejected and replaced by the verbatim source.
"""
from __future__ import annotations

import json

from .corpus import QA, chunks
from .rag import (CITE, MIN_SCORE, ExtractiveStub, HallucinatingStub, Index, RagAssistant, UncitedStub, check,
                  AnthropicRagModel)


def evaluate(index: Index, model, k: int = 3, embedder: str = "tfidf", min_score: float | None = None) -> dict:
    answerable = [(q, c) for q, c in QA if c]
    unanswerable = [q for q, c in QA if not c]
    ranks = []
    for q, expected in answerable:
        ids = [c.chunk_id for c, _ in index.search(q, k)]
        ranks.append(ids.index(expected) + 1 if expected in ids else 0)
    assistant = RagAssistant(index, model, k, **({} if min_score is None else {"min_score": min_score}))
    right = grounded = fallbacks = 0
    for q, expected in answerable:
        a = assistant.answer(q)
        right += expected in CITE.findall(a.text)
        hits = [(c, s) for c, s in index.search(q, k)]
        grounded += check(a.text, hits).ok
        fallbacks += a.status == "fallback"
    correct_none = sum(assistant.answer(q).status == "no_answer" for q in unanswerable)
    n = len(answerable)
    return {
        "embedder": embedder,
        "min_score": min_score if min_score is not None else MIN_SCORE,
        "model": model.name,
        "questions": len(QA),
        "recall@1": round(sum(r == 1 for r in ranks) / n, 3),
        f"recall@{k}": round(sum(r > 0 for r in ranks) / n, 3),
        "mrr": round(sum(1 / r for r in ranks if r) / n, 3),
        "right_source_cited": round(right / n, 3),
        "final_answers_grounded": round(grounded / n, 3),
        "fallback_rate": round(fallbacks / n, 3),
        "unanswerable_refused": round(correct_none / len(unanswerable), 3),
    }


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--anthropic", action="store_true")
    parser.add_argument("--embedder", choices=["tfidf", "sentence-transformers"], default="tfidf",
                        help="sentence-transformers needs `pip install sentence-transformers` and downloads a small model on first use")
    parser.add_argument("--min-score", type=float, help="similarity below which the handbook is treated as not answering")
    args = parser.parse_args()
    # dense embeddings score unrelated text higher than TF-IDF does, so each embedder has its own threshold; the 0.34 for
    # MiniLM was chosen by looking at this 26-question set, so treat the refusal figure as indicative, not as a held-out result
    min_score = args.min_score if args.min_score is not None else (0.34 if args.embedder == "sentence-transformers" else None)
    from .rag import SentenceTransformerEmbedder, TfidfEmbedder
    index = Index(chunks(), SentenceTransformerEmbedder() if args.embedder == "sentence-transformers" else TfidfEmbedder())
    models = [ExtractiveStub(), HallucinatingStub(), UncitedStub()]
    if args.anthropic:
        models.append(AnthropicRagModel())
    for model in models:
        print(json.dumps(evaluate(index, model, embedder=args.embedder, min_score=min_score)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
