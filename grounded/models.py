"""Model adapters. The assistant only needs `draft(question, facts, feedback) -> Draft`.

- StubModel: deterministic, offline. Stands in for a good model so tests and the evaluation run anywhere.
- LyingStub / AdviceStub / InventingStub: deliberately bad models, to prove the guard catches each failure.
- AnthropicModel: the real adapter (needs `pip install anthropic` and ANTHROPIC_API_KEY). Not exercised by the tests.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Protocol

from .facts import Fact

SYSTEM = (
    "You answer questions about store figures for field reps. Use ONLY the facts provided. Quote every figure exactly as "
    "written. Do not add figures, store names, advice, opinion or comparison that is not in the facts. If the facts do not "
    "answer the question, say so in one sentence. Keep it under 60 words."
)


@dataclass
class Draft:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class Model(Protocol):
    name: str

    def draft(self, question: str, facts: list[Fact], feedback: list[str] | None = None) -> Draft: ...


def _tokens(text: str) -> int:
    return max(1, round(len(text.split()) * 1.3))


class StubModel:
    name = "stub"

    def draft(self, question, facts, feedback=None):
        text = " ".join(f.text for f in facts)
        return Draft(text, _tokens(question) + sum(_tokens(f.text) for f in facts), _tokens(text))


class LyingStub(StubModel):
    """Changes the first figure it finds: the failure the guard exists for. Behaves once it is told what was wrong."""
    name = "lying-stub"

    def draft(self, question, facts, feedback=None):
        good = super().draft(question, facts, feedback)
        if feedback:
            return good
        bad = re.sub(r"\d+(?:\.\d+)?", lambda m: str(float(m.group(0)) + 1).rstrip("0").rstrip("."), good.text, count=1)
        return Draft(bad, good.input_tokens, good.output_tokens)


class StubbornLiar(LyingStub):
    """Lies even after feedback, so the assistant has to fall back to fixed text."""
    name = "stubborn-liar"

    def draft(self, question, facts, feedback=None):
        return super().draft(question, facts, None)


class AdviceStub(StubModel):
    name = "advice-stub"

    def draft(self, question, facts, feedback=None):
        good = super().draft(question, facts, feedback)
        return Draft(good.text + " You should hopefully fix this soon.", good.input_tokens, good.output_tokens)


class InventingStub(StubModel):
    name = "inventing-stub"

    def draft(self, question, facts, feedback=None):
        good = super().draft(question, facts, feedback)
        return Draft(good.text + " Dunmore is doing better.", good.input_tokens, good.output_tokens)


class AnthropicModel:
    def __init__(self, model: str | None = None, client=None):
        self.name = model or os.environ.get("GROUNDED_MODEL", "claude-haiku-5-5")
        if client is None:
            import anthropic  # imported here so the rest of the package needs no extra dependency
            client = anthropic.Anthropic()
        self.client = client

    def draft(self, question, facts, feedback=None):
        facts_block = "\n".join(f"[{f.fact_id}] {f.text}" for f in facts)
        user = f"Facts:\n{facts_block}\n\nQuestion: {question}"
        if feedback:
            user += "\n\nYour previous answer was rejected for: " + "; ".join(feedback) + ". Answer again using only the facts."
        message = self.client.messages.create(model=self.name, max_tokens=300, system=SYSTEM,
                                              messages=[{"role": "user", "content": user}])
        text = "".join(block.text for block in message.content if getattr(block, "type", "") == "text")
        return Draft(text.strip(), message.usage.input_tokens, message.usage.output_tokens)
