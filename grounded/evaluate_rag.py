"""Evaluation of the document-retrieval side: does the right chunk come back, and do bad drafts get caught?

    py -m grounded.evaluate_rag

Retrieval: recall@1, recall@3 and mean reciprocal rank over answerable questions; for unanswerable ones, how often the
assistant correctly says the handbook does not answer. Answers: how often the final answer cites the right chunk and
passes the citation guard, and how often a model's draft was rejected and replaced by the verbatim source.
"""
from __future__ import annotations

import json

from .corpus import QA, chunks
from .rag import (CITE, ExtractiveStub, HallucinatingStub, Index, RagAssistant, UncitedStub, check,
                  AnthropicRagModel)


def evaluate(index: Index, model, k: int = 3) -> dict:
    answerable = [(q, c) for q, c in QA if c]
    unanswerable = [q for q, c in QA if not c]
    ranks = []
    for q, expected in answerable:
        ids = [c.chunk_id for c, _ in index.search(q, k)]
        ranks.append(ids.index(expected) + 1 if expected in ids else 0)
    assistant = RagAssistant(index, model, k)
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
    args = parser.parse_args()
    index = Index(chunks())
    models = [ExtractiveStub(), HallucinatingStub(), UncitedStub()]
    if args.anthropic:
        models.append(AnthropicRagModel())
    for model in models:
        print(json.dumps(evaluate(index, model)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
