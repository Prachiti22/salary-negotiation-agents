"""Draw negotiation scenarios (job, city, private values c and b)."""
from __future__ import annotations

import numpy as np

from . import config
from .agents import Scenario


def sample_scenarios(jobs: list[dict], n: int, seed: int = 0) -> list[Scenario]:
    """jobs: dicts with occupation, area, median (e.g. Document.metadata from the RAG store).
    The same seed gives the same scenarios, so all four setups face identical draws."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        j = jobs[rng.integers(len(jobs))]
        m = j["median"]
        out.append(Scenario(
            occupation=j["occupation"], area=j["area"], market_median=m,
            c=round(rng.uniform(config.VALUE_LOW * m, config.VALUE_HIGH * m), -2),
            b=round(rng.uniform(config.VALUE_LOW * m, config.VALUE_HIGH * m), -2),
            id=f"s{i:03d}"))
    return out
