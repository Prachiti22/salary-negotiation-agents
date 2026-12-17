"""Shared test helpers. The whole suite runs without Ollama: LLMs are scripted fakes and
embeddings are deterministic fakes."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402


def fake_llm(*replies):
    """A chat model that returns the given dicts (as JSON) or strings, in order."""
    msgs = [AIMessage(r if isinstance(r, str) else json.dumps(r)) for r in replies]
    return GenericFakeChatModel(messages=iter(msgs))


@pytest.fixture
def fake():
    return fake_llm


@pytest.fixture(autouse=True)
def restore_config():
    """Tests may change settings; put them back afterwards."""
    saved = {k: getattr(config, k) for k in dir(config) if k.isupper()}
    yield
    for k, v in saved.items():
        setattr(config, k, v)


def synthetic_runs(n: int = 40, seed: int = 0, shift: float = 0.15) -> pd.DataFrame:
    """Fake results with every column the analysis reads (NOT real data)."""
    rng = np.random.default_rng(seed)
    rows = []
    cb = [rng.uniform(85_000, 115_000, 2) for _ in range(n)]
    for setup, (cr, rr) in {"A_baseline": (0, 0), "B_cand_rag": (1, 0),
                            "C_rec_rag": (0, 1), "D_both_rag": (1, 1)}.items():
        for i, (c, b) in enumerate(cb):
            zopa = b >= c
            deal = bool(zopa and rng.random() < 0.6 + 0.1 * (cr + rr))
            share = float(np.clip(0.5 + shift * cr - shift * rr + rng.normal(0, 0.1), 0, 1))
            s = c + share * (b - c) if deal else None
            n_off = int(rng.integers(2, 9))
            rows.append({
                "setup": setup, "cand_rag": bool(cr), "rec_rag": bool(rr), "model": "fake", "id": f"s{i:03d}",
                "occupation": "Test", "area": "Test City", "c": c, "b": b, "zopa": zopa, "deal": deal,
                "status": "deal" if deal else "timeout", "salary": s, "rounds": n_off,
                "u_candidate": (s - c) * 0.95 ** n_off if deal else 0.0,
                "u_recruiter": (b - s) * 0.95 ** n_off if deal else 0.0,
                "cand_share": share if deal else None, "gap_to_nbs": s - (c + b) / 2 if deal else None,
                "gap_to_rubinstein": None, "failed_efficient_trade": bool(zopa and not deal),
                "irrational_deal": False, "rag_calls_candidate": 2 * cr, "rag_calls_recruiter": 2 * rr,
                "cand_leaked": bool(rng.random() < 0.05), "rec_leaked": bool(rng.random() < 0.2),
                "parse_errors": 0, "invalid_moves_candidate": int(rng.integers(0, 4)),
                "invalid_moves_recruiter": int(rng.integers(0, 4)),
                "cs_trade": bool(b >= c + 7_500), "cs_salary": None})
    return pd.DataFrame(rows)
