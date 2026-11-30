"""Facts: the only things the assistant may say. Each is one sentence built by code from the data, with an id."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .data import TARGET, Dataset

NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> set[str]:
    """Every number in a text, normalised ("1,204" -> "1204", "87.0" -> "87")."""
    out = set()
    for raw in NUMBER.findall(text):
        value = float(raw.replace(",", ""))
        out.add(str(int(value)) if value == int(value) else str(value))
    return out


@dataclass(frozen=True)
class Fact:
    fact_id: str
    text: str
    entities: frozenset[str]
    kind: str          # "distribution" | "missing" | "visit" | "region"

    @property
    def numbers(self) -> set[str]:
        return numbers_in(self.text)


def build_facts(data: Dataset) -> list[Fact]:
    facts: list[Fact] = []
    for s in data.stores:
        status = "above" if s.distribution >= TARGET else "below"
        facts.append(Fact(f"{s.store_id}.distribution",
                          f"Distribution at {s.name} is {s.distribution}%, {status} the {TARGET:g}% target.",
                          frozenset({s.name}), "distribution"))
        missing = (f"{s.name} is missing {len(s.missing)} lines: {', '.join(s.missing)}." if s.missing
                   else f"{s.name} has no missing lines.")
        facts.append(Fact(f"{s.store_id}.missing", missing, frozenset({s.name}), "missing"))
        facts.append(Fact(f"{s.store_id}.visit",
                          f"{s.name} was last visited on {s.last_visit.isoformat()}, with {s.visits_4w} visits in the last 4 weeks.",
                          frozenset({s.name}), "visit"))
    for region in sorted({s.region for s in data.stores}):
        members = [s for s in data.stores if s.region == region]
        average = round(sum(s.distribution for s in members) / len(members), 1)
        facts.append(Fact(f"region.{region}", f"Region {region} averages {average}% distribution across {len(members)} stores.",
                          frozenset({f"Region {region}"}), "region"))
    return facts
