"""Evaluation harness: run a model over a question set and score it.

Metrics: grounded (final answer passes the guard), exact (final answer contains every expected figure), refusal accuracy
(unanswerable questions refused, answerable ones not), fallback rate (how often the model's drafts were rejected), mean
attempts, tokens and estimated cost. The cases are generated from the data, so the expected figures are never typed by hand.

    py -m grounded.evaluate                     # offline, all stub models
    py -m grounded.evaluate --anthropic         # also the real model (needs ANTHROPIC_API_KEY)
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

from .assistant import Assistant
from .data import Dataset, generate
from .facts import build_facts, numbers_in
from .guard import check
from .models import AdviceStub, AnthropicModel, InventingStub, LyingStub, Model, StubbornLiar, StubModel
from .retrieve import retrieve


@dataclass
class Case:
    question: str
    expect_refusal: bool
    expected_numbers: set[str]


def build_cases(data: Dataset) -> list[Case]:
    facts = build_facts(data)
    cases: list[Case] = []
    for store in data.stores:
        for template in ("What is the distribution at {n}?", "What is missing at {n}?", "When was {n} last visited?"):
            q = template.format(n=store.name)
            wanted = retrieve(q, data, facts)
            cases.append(Case(q, False, set().union(*(f.numbers for f in wanted))))
    for region in ("North", "South", "East", "West"):
        wanted = [f for f in facts if f.fact_id == f"region.{region}"]
        cases.append(Case(f"How is region {region} doing?", False, wanted[0].numbers))
    for q in ("What is the weather in Alderford tomorrow?".replace("Alderford", "Paris"), "Who won the match?",
              "How is Atlantis doing?", "Tell me a joke"):
        cases.append(Case(q, True, set()))
    return cases


def evaluate(model: Model, cases: list[Case], data: Dataset | None = None) -> dict:
    data = data or generate()
    assistant = Assistant(model, data)
    rows = [(case, assistant.answer(case.question)) for case in cases]
    answerable = [(c, a) for c, a in rows if not c.expect_refusal]
    unanswerable = [(c, a) for c, a in rows if c.expect_refusal]
    facts = build_facts(data)

    def grounded(case: Case, answer) -> bool:
        return check(answer.text, [f for f in retrieve(case.question, data, facts)]).ok

    n = max(1, len(answerable))
    return {
        "model": model.name,
        "cases": len(rows),
        "grounded": round(sum(grounded(c, a) for c, a in answerable) / n, 3),
        "exact": round(sum(c.expected_numbers <= numbers_in(a.text) for c, a in answerable) / n, 3),
        "refusal_accuracy": round((sum(a.status == "refused" for _, a in unanswerable)
                                   + sum(a.status != "refused" for _, a in answerable)) / len(rows), 3),
        "fallback_rate": round(sum(a.status == "fallback" for _, a in answerable) / n, 3),
        "mean_attempts": round(sum(a.attempts for _, a in answerable) / n, 2),
        "tokens": sum(a.input_tokens + a.output_tokens for _, a in rows),
        "est_cost_usd": round(sum(a.cost_usd for _, a in rows), 6),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--anthropic", action="store_true", help="also evaluate the real model")
    args = parser.parse_args()
    data = generate()
    cases = build_cases(data)
    models: list[Model] = [StubModel(), LyingStub(), StubbornLiar(), AdviceStub(), InventingStub()]
    if args.anthropic:
        models.append(AnthropicModel())
    for model in models:
        print(json.dumps(evaluate(model, cases, data)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
