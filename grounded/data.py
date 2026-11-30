"""Synthetic store data. Everything here is invented: store names, figures, dates. Seeded, so runs are repeatable."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta

NAMES = ["Alderford", "Beechmont", "Cedarvale", "Dunmore", "Elmstead", "Firthbridge", "Gorsefield", "Hazelwick",
         "Ironbridge", "Juniper Cross", "Kestrel Hill", "Larchmoor", "Maplegrove", "Northwold", "Oakham", "Pinecliff",
         "Quarry Bay", "Rowanside", "Stonebridge", "Thornbury"]
REGIONS = ["North", "South", "East", "West"]
LINES = ["Line A", "Line B", "Line C", "Line D", "Line E", "Line F"]
TARGET = 90.0


@dataclass(frozen=True)
class Store:
    store_id: str
    name: str
    region: str
    distribution: float          # per cent of the expected range found at the last audit
    missing: tuple[str, ...]     # expected lines not found
    last_visit: date
    visits_4w: int


@dataclass
class Dataset:
    stores: list[Store] = field(default_factory=list)

    def by_name(self, name: str) -> Store | None:
        return next((s for s in self.stores if s.name.lower() == name.lower()), None)

    def by_id(self, store_id: str) -> Store | None:
        return next((s for s in self.stores if s.store_id.lower() == store_id.lower()), None)


def generate(seed: int = 7, today: date = date(2026, 11, 30)) -> Dataset:
    rng = random.Random(seed)
    stores = []
    for i, name in enumerate(NAMES, start=1):
        missing = tuple(sorted(rng.sample(LINES, rng.choice([0, 0, 1, 2, 3]))))
        distribution = round(100 * (len(LINES) - len(missing)) / len(LINES) - rng.uniform(0, 6), 1)
        stores.append(Store(f"S{i:03d}", name, REGIONS[i % len(REGIONS)], max(distribution, 0.0), missing,
                            today - timedelta(days=rng.randint(1, 20)), rng.randint(1, 8)))
    return Dataset(stores)
