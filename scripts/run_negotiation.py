"""Run ONE negotiation and print the full transcript (the mid-term demo).

Usage:
    python -m scripts.run_negotiation --cand-rag --rec-rag --seed 3
"""
import argparse
import json

from src import config
from src.agents import run_negotiation
from src.metrics import score
from src.rag_tool import SalaryLookup, load_store
from src.scenarios import sample_scenarios


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand-rag", action="store_true")
    ap.add_argument("--rec-rag", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    jobs = json.load(open("data/jobs.json"))
    scenario = sample_scenarios(jobs, 1, seed=a.seed)[0]
    llm = config.make_llm()
    store = load_store() if (a.cand_rag or a.rec_rag) else None

    res = run_negotiation(scenario, llm, llm,
                          SalaryLookup(store) if a.cand_rag else None,
                          SalaryLookup(store) if a.rec_rag else None)

    print(f"\nJob: {scenario.occupation}, {scenario.area} (market median ${scenario.market_median:,.0f})")
    print(f"Private values -> candidate minimum c=${scenario.c:,.0f}, recruiter budget b=${scenario.b:,.0f}\n")
    for t in res["transcript"]:
        amt = f" ${t['salary']:,.0f}" if t["salary"] else ""
        print(f"{t['role'].upper():9} [{t['action']}{amt}] {t['message']}")
    print("\nOutcome:", json.dumps({k: v for k, v in score(res).items()
                                   if k in ("status", "salary", "rounds", "cand_share", "gap_to_nbs",
                                            "failed_efficient_trade", "cand_leaked", "rec_leaked",
                                            "rag_calls_candidate", "rag_calls_recruiter")}, indent=1, default=str))


if __name__ == "__main__":
    main()
