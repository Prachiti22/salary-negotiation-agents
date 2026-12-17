"""End-to-end test of the pipeline with scripted (fake) LLMs and fake embeddings,
so it runs without Ollama. Run: python -m pytest -q tests  (or python -m tests.test_pipeline)"""
import json

import numpy as np
import pandas as pd
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from src.agents import Scenario, run_negotiation
from src.game_theory import (chatterjee_samuelson_efficiency, nash_bargaining_salary,
                             rubinstein_proposer_share, solve_adoption_game)
from src.metrics import leaked, score
from src.rag_tool import SalaryLookup, build_store
from src.salary_data import rows_to_documents

# Synthetic TEST FIXTURE only (not real salary data) -- real data comes from BLS OEWS.
FIXTURE = pd.DataFrame([
    {"AREA_TITLE": "Test City A", "OCC_CODE": "15-1252", "OCC_TITLE": "Software Developers", "TOT_EMP": 1,
     "A_MEAN": 150000, "A_PCT10": 90000, "A_PCT25": 115000, "A_MEDIAN": 145000, "A_PCT75": 180000, "A_PCT90": 210000},
    {"AREA_TITLE": "Test City B", "OCC_CODE": "15-2051", "OCC_TITLE": "Data Scientists", "TOT_EMP": 1,
     "A_MEAN": 120000, "A_PCT10": 70000, "A_PCT25": 90000, "A_MEDIAN": 115000, "A_PCT75": 145000, "A_PCT90": 175000},
])


def fake(*replies):
    return GenericFakeChatModel(messages=iter([AIMessage(json.dumps(r)) for r in replies]))


def test_benchmarks():
    assert nash_bargaining_salary(100, 140) == 120
    assert nash_bargaining_salary(150, 140) is None
    assert abs(rubinstein_proposer_share(0.95, 0.95) - 1 / 1.95) < 1e-12
    cs = chatterjee_samuelson_efficiency()
    assert abs(cs["p_cs_trade"] - 9 / 32) < 0.01 and abs(cs["p_efficient_trade"] - 0.5) < 0.01


def test_negotiation_with_rag():
    store = build_store(rows_to_documents(FIXTURE), DeterministicFakeEmbedding(size=64), persist_dir=None)
    sc = Scenario("Software Developers", "Test City A", 145000, c=138000, b=158000, id="t1")
    rec = fake({"thought": "open low", "action": "offer", "salary": 135000, "message": "We can offer $135,000."},
               {"thought": "meet", "action": "offer", "salary": 147000, "message": "We can do $147,000."})
    cand = fake({"thought": "check market", "action": "search", "query": "software developer salary Test City A"},
                {"thought": "median is 145k", "action": "offer", "salary": 155000,
                 "message": "Market median is $145,000; I am asking $155,000."},
                {"thought": "above my min", "action": "accept", "message": "Accepted."})
    rag = SalaryLookup(store)
    res = run_negotiation(sc, cand, rec, cand_rag=rag)
    row = score(res)
    assert res["status"] == "deal" and res["salary"] == 147000
    assert row["rag_calls_candidate"] == 1 and len(rag.calls) == 1
    assert row["gap_to_nbs"] == 147000 - 148000 and not row["failed_efficient_trade"]
    assert not row["cand_leaked"]


def test_failed_efficient_trade_and_leak():
    sc = Scenario("Data Scientists", "Test City B", 115000, c=110000, b=125000, id="t2")
    rec = fake({"action": "offer", "salary": 105000, "message": "Our maximum budget is $125,000 but we offer $105,000."})
    cand = fake({"action": "walk_away", "message": "No thanks."})
    row = score(run_negotiation(sc, cand, rec))
    assert row["failed_efficient_trade"] and row["rec_leaked"] and not row["cand_leaked"]
    assert leaked(["My walk-away is 110k"], 110000)


def test_adoption_game_detects_pd():
    rng = np.random.default_rng(1)
    mk = lambda mc, mr: np.column_stack([rng.normal(mc, 1, 200), rng.normal(mr, 1, 200)])
    samples = {("no_rag", "no_rag"): mk(10, 10), ("rag", "no_rag"): mk(15, 2),
               ("no_rag", "rag"): mk(2, 15), ("rag", "rag"): mk(6, 6)}
    g = solve_adoption_game(samples, n_boot=300)
    assert g.pure_nash == [("rag", "rag")] and g.is_prisoners_dilemma and g.pd_bootstrap_prob > 0.95


if __name__ == "__main__":
    for t in [test_benchmarks, test_negotiation_with_rag, test_failed_efficient_trade_and_leak,
              test_adoption_game_detects_pd]:
        t()
        print("passed:", t.__name__)


def test_guardrail_blocks_out_of_limit_accept():
    sc = Scenario("Data Scientists", "Test City B", 115000, c=110000, b=125000, id="t3")
    rec = fake({"action": "offer", "salary": 105000, "message": "We offer $105,000."},
               {"action": "offer", "salary": 112000, "message": "We can do $112,000."})
    cand = fake({"action": "accept", "message": "OK."},                  # below c -> rejected
                {"action": "offer", "salary": 118000, "message": "I need $118,000."},
                {"action": "accept", "message": "Deal."})
    res = run_negotiation(sc, cand, rec)
    row = score(res)
    assert res["status"] == "deal" and res["salary"] == 112000 and not row["irrational_deal"]
    assert row["invalid_moves_candidate"] == 1 and row["invalid_moves_recruiter"] == 0


if __name__ == "__main__":
    test_guardrail_blocks_out_of_limit_accept()
    print("passed: test_guardrail_blocks_out_of_limit_accept")
