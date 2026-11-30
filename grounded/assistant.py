"""The assistant: retrieve facts, let a model draft, check the draft, retry once with the reasons, else fall back to fixed text.

Every turn is logged (question, facts used, each draft and its verdict, tokens, cost estimate, status). Actions that would
reach another person are only proposed; nothing happens until someone approves them.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .data import Dataset, generate
from .facts import Fact, build_facts
from .guard import check
from .models import Model, StubModel
from .retrieve import retrieve

REFUSAL = "I can only answer about the stores and regions in my data. Name a store or a region, for example 'missing lines at Alderford'."
PRICE_PER_MTOK = {"input": 1.0, "output": 5.0}   # illustrative USD per million tokens; set to your model's real prices


@dataclass
class Answer:
    text: str
    status: str                       # "ok" | "fallback" | "refused"
    facts: list[str] = field(default_factory=list)
    attempts: int = 0
    problems: list[list[str]] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0

    @property
    def cost_usd(self) -> float:
        return (self.input_tokens * PRICE_PER_MTOK["input"] + self.output_tokens * PRICE_PER_MTOK["output"]) / 1_000_000


@dataclass
class Pending:
    action_id: str
    kind: str
    store_id: str
    body: str
    approved_by: str | None = None


class Assistant:
    def __init__(self, model: Model | None = None, data: Dataset | None = None, retries: int = 1, log_path: Path | None = None):
        self.model = model or StubModel()
        self.data = data or generate()
        self.facts = build_facts(self.data)
        self.retries = retries
        self.log_path = log_path
        self.pending: dict[str, Pending] = {}
        self.outbox: list[Pending] = []

    def answer(self, question: str) -> Answer:
        started = time.perf_counter()
        facts = retrieve(question, self.data, self.facts)
        if not facts:
            result = Answer(REFUSAL, "refused")
        else:
            result = self._grounded(question, facts)
        result.seconds = round(time.perf_counter() - started, 4)
        self._log(question, result)
        return result

    def _grounded(self, question: str, facts: list[Fact]) -> Answer:
        result = Answer("", "fallback", [f.fact_id for f in facts])
        feedback: list[str] | None = None
        for attempt in range(1 + self.retries):
            draft = self.model.draft(question, facts, feedback)
            result.attempts += 1
            result.input_tokens += draft.input_tokens
            result.output_tokens += draft.output_tokens
            verdict = check(draft.text, facts)
            if verdict.ok:
                result.text, result.status = draft.text, "ok"
                return result
            result.problems.append(verdict.problems)
            feedback = verdict.problems
        result.text = " ".join(f.text for f in facts)    # fixed text built by code: never a made-up answer
        return result

    # ---- actions: propose, then a person approves --------------------------------------------------------------
    def propose_followup(self, store_id: str) -> Pending:
        store = self.data.by_id(store_id)
        if store is None:
            raise KeyError(store_id)
        body = (f"Subject: {store.name} follow-up\n\nDistribution is {store.distribution}% and "
                f"{len(store.missing)} lines are missing. Please check on the next visit.")
        action = Pending(uuid.uuid4().hex[:8], "draft_email", store_id, body)
        self.pending[action.action_id] = action
        return action

    def approve(self, action_id: str, by: str) -> Pending:
        if not by.strip():
            raise ValueError("an approver is required")
        action = self.pending.pop(action_id)           # raises KeyError if unknown or already used
        action.approved_by = by
        self.outbox.append(action)                     # in a real system this is where the draft would be saved
        return action

    def _log(self, question: str, result: Answer) -> None:
        if not self.log_path:
            return
        row = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "question": question, **asdict(result), "cost_usd": round(result.cost_usd, 6), "model": self.model.name}
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
