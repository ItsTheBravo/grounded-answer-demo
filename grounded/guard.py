"""The grounding guard. A draft is accepted only if every figure and every store it mentions comes from the facts it was
given, and it contains no advice or opinion. This is the lesson of the podcast-writer experiment: a model can keep every
figure and still change the meaning, so the model never gets to reword a fact it was not given.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .data import NAMES
from .facts import Fact, numbers_in

OPINION = re.compile(r"\b(should|recommend\w*|concern\w*|worr\w*|hopefully|best|worst|great|poor|excellent|unfortunately|"
                     r"i think|i believe|probably|likely|suggest\w*|must)\b", re.I)
MAX_WORDS = 90


@dataclass
class Verdict:
    ok: bool
    problems: list[str] = field(default_factory=list)


def check(draft: str, facts: list[Fact]) -> Verdict:
    problems: list[str] = []
    if not draft.strip():
        return Verdict(False, ["empty answer"])
    allowed_numbers = set().union(*(f.numbers for f in facts)) if facts else set()
    for number in sorted(numbers_in(draft) - allowed_numbers):
        problems.append(f"figure {number} is not in the facts")
    allowed_entities = set().union(*(f.entities for f in facts)) if facts else set()
    for name in NAMES:
        if name.lower() in draft.lower() and name not in allowed_entities:
            problems.append(f"store {name} is not in the facts")
    for match in OPINION.finditer(draft):
        problems.append(f"opinion or advice: '{match.group(0)}'")
    if len(draft.split()) > MAX_WORDS:
        problems.append(f"too long ({len(draft.split())} words)")
    # every fact the answer relies on should be reflected: at least one of its figures must appear
    with_numbers = [f for f in facts if f.numbers]
    if with_numbers and not any(f.numbers & numbers_in(draft) for f in with_numbers):
        problems.append("answer uses none of the supplied figures")
    return Verdict(not problems, problems)
