"""Retrieval: pick the facts a question needs. Deterministic and explainable: no embeddings, so a miss is easy to debug."""
from __future__ import annotations

import re

from .data import Dataset
from .facts import Fact

TOPICS = {
    "missing": re.compile(r"\b(missing|gap|gaps|lines|out of stock|range)\b", re.I),
    "distribution": re.compile(r"\b(distribution|percent|%|target|how (?:is|are) .* doing)\b", re.I),
    "visit": re.compile(r"\b(visit|visited|last seen|calls?)\b", re.I),
}


def retrieve(question: str, data: Dataset, facts: list[Fact]) -> list[Fact]:
    """Facts for the store (or region) named in the question, narrowed by topic. Nothing named means nothing returned."""
    q = question.lower()
    store = next((s for s in data.stores if s.name.lower() in q or re.search(rf"\b{s.store_id.lower()}\b", q)), None)
    if store:
        wanted = [k for k, rx in TOPICS.items() if rx.search(question)] or list(TOPICS)
        return [f for f in facts if f.fact_id.startswith(store.store_id + ".") and f.kind in wanted]
    region = re.search(r"\bregion\s+(north|south|east|west)\b|\b(north|south|east|west)\b", q)
    if region:
        name = (region.group(1) or region.group(2)).capitalize()
        return [f for f in facts if f.fact_id == f"region.{name}"]
    return []
