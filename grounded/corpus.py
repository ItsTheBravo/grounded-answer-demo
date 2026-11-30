"""A small invented handbook for the document-retrieval (RAG) side of the demo. Nothing here is real policy.

Each document is split into chunks by paragraph. Ids look like `photo-standards.2`, so an answer can cite exactly where a
sentence came from.
"""
from __future__ import annotations

from dataclasses import dataclass

DOCS = {
    "visit-frequency": [
        "Stores are visited on a fixed call frequency: twice weekly, weekly, fortnightly, three-weekly or monthly.",
        "A store is overdue when its last completed visit is older than twice its call frequency. A weekly store is overdue after 14 days.",
        "A missed visit must be rebooked within 3 working days. Visits missed twice in a row are escalated to the regional manager.",
    ],
    "photo-standards": [
        "Every audit needs at least 2 photos of the main fixture, taken from the front at shelf height, one wide and one close.",
        "Photos must show the whole fixture, be in focus and be taken during the visit. A photo reused from an earlier visit is rejected.",
        "Photos are kept for 90 days and then deleted. Staff and customers must not be identifiable in a photo.",
    ],
    "cooler-tiers": [
        "The expected range depends on the cooler size. Tier 1 covers coolers up to 8 ft and must hold 14 lines.",
        "Tier 2 covers 12 ft coolers and must hold the 14 Tier 1 lines plus 11 more. Tier 3 covers 16 ft and larger and must hold all 31 lines.",
        "A store with no cooler size recorded is treated as Tier 1 until the size is captured.",
    ],
    "escalation": [
        "Problems are raised in the visit note first. Anything affecting safety, pricing errors or a refused audit is escalated the same day.",
        "Escalate by message to the regional manager. If there is no reply within 4 working hours, call the area office.",
        "Do not discuss figures with store staff until the regional manager has confirmed them.",
    ],
    "data-protection": [
        "Reps see only the stores on their own route. Another rep's stores are not shown, even when a name matches.",
        "Question logs keep the question text, the store asked about and a timestamp for 12 months, and are used only to improve the assistant.",
        "Names of store staff must not be typed into notes. Use the role instead, for example store manager.",
    ],
    "rebooking": [
        "To rebook a visit, choose the next free day on the route in the planning sheet and add a reason.",
        "A rebooked visit keeps its original call frequency. Rebooking more than twice in a period needs the regional manager's approval.",
    ],
    "offers": [
        "Offers are agreed per retailer group and published on the first working day of each period.",
        "Reps may only quote an offer that appears on the current close sheet. If a store asks about an offer that is not listed, say you will check.",
    ],
    "kpi-bonus": [
        "The quarterly bonus has four parts: Tier 1 availability, Tier 2 availability, space share and relay resets.",
        "The pass lines are 95 per cent for Tier 1 and 85 per cent for Tier 2. Space share must be at least 25 per cent of main-cooler facings.",
        "A store counts towards the bonus only when its audit is complete and no older than 4 weeks.",
    ],
    "new-starters": [
        "New starters shadow a colleague for their first 5 visits before covering a route alone.",
        "Access to the assistant is granted by the regional manager on the first day. Reps get a short guide and a practice route of invented stores.",
    ],
    "vehicle-and-safety": [
        "Report any accident or near miss within 24 hours. Do not use a phone while driving; plan the route before leaving.",
        "Lone workers check in by message at the start and end of each day.",
    ],
}


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc: str
    text: str


def chunks() -> list[Chunk]:
    return [Chunk(f"{doc}.{i}", doc, text) for doc, paragraphs in DOCS.items() for i, text in enumerate(paragraphs, start=1)]


# (question, the chunk that answers it); None means the handbook does not answer it
QA = [
    ("When is a weekly store overdue?", "visit-frequency.2"),
    ("How soon must a missed visit be rebooked?", "visit-frequency.3"),
    ("How many photos does an audit need?", "photo-standards.1"),
    ("How long are photos kept?", "photo-standards.3"),
    ("Can I reuse a photo from last visit?", "photo-standards.2"),
    ("How many lines must a Tier 1 cooler hold?", "cooler-tiers.1"),
    ("What does a 16 ft cooler need to hold?", "cooler-tiers.2"),
    ("What tier is a store with no cooler size?", "cooler-tiers.3"),
    ("Who do I escalate a pricing error to?", "escalation.2"),
    ("What if the regional manager does not reply?", "escalation.2"),
    ("Can I talk figures with the store staff?", "escalation.3"),
    ("Which stores can I see?", "data-protection.1"),
    ("How long are question logs kept?", "data-protection.2"),
    ("Should I put staff names in notes?", "data-protection.3"),
    ("How do I rebook a visit?", "rebooking.1"),
    ("How many times can I rebook a visit?", "rebooking.2"),
    ("Which offers can I quote?", "offers.2"),
    ("When are offers published?", "offers.1"),
    ("What are the bonus pass lines?", "kpi-bonus.2"),
    ("How old can an audit be to count for the bonus?", "kpi-bonus.3"),
    ("How many visits do new starters shadow?", "new-starters.1"),
    ("When must I report an accident?", "vehicle-and-safety.1"),
    ("How do lone workers check in?", "vehicle-and-safety.2"),
    ("What is the company holiday allowance?", None),
    ("Who won the football match?", None),
    ("What is the expenses limit for lunch?", None),
]
