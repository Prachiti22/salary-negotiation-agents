"""Run the four setups on identical scenarios. Safe to stop and restart: finished
negotiations are skipped, so just run the same command again to resume.

Usage:
    python -m scripts.run_experiments --n 5                 # quick pilot
    python -m scripts.run_experiments --n 50                # main run (leave it overnight)
    python -m scripts.run_experiments --n 50 --setups A_baseline D_both_rag
    python -m scripts.run_experiments --n 25 --rounds 4 --out results_rounds4   # sensitivity
Results: <out>/runs.csv (one row per negotiation), <out>/transcripts.jsonl, <out>/config.json.
Then run: python -m scripts.analyze --results <out>
"""
import argparse
import csv
import json
import time
from pathlib import Path

from src import config
from src.agents import run_negotiation
from src.metrics import score
from src.rag_tool import SalaryLookup, load_store
from src.scenarios import sample_scenarios

SETUPS = {"A_baseline": (False, False), "B_cand_rag": (True, False),
          "C_rec_rag": (False, True), "D_both_rag": (True, True)}
OUT = Path("results/runs.csv")
TRANSCRIPTS = Path("results/transcripts.jsonl")


def set_output(folder: str):
    global OUT, TRANSCRIPTS
    OUT = Path(folder) / "runs.csv"
    TRANSCRIPTS = Path(folder) / "transcripts.jsonl"


def done_keys() -> set:
    if not OUT.exists():
        return set()
    with OUT.open() as f:
        return {(r["setup"], r["id"]) for r in csv.DictReader(f)}


def append_row(row: dict):
    new = not OUT.exists()
    with OUT.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="negotiations per setup")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--setups", nargs="*", default=list(SETUPS))
    ap.add_argument("--out", default="results", help="results folder")
    ap.add_argument("--rounds", type=int, default=config.MAX_ROUNDS, help="max offers per negotiation")
    ap.add_argument("--delta", type=float, default=config.DELTA_CANDIDATE, help="per-offer discount factor")
    a = ap.parse_args()

    config.MAX_ROUNDS = a.rounds
    config.DELTA_CANDIDATE = config.DELTA_RECRUITER = a.delta
    set_output(a.out)
    OUT.parent.mkdir(exist_ok=True)
    settings = {"model": config.CHAT_MODEL, "max_rounds": a.rounds, "delta": a.delta, "seed": a.seed,
                "first_mover": config.FIRST_MOVER, "value_range": [config.VALUE_LOW, config.VALUE_HIGH]}
    cfg = OUT.parent / "config.json"
    if cfg.exists() and json.loads(cfg.read_text()) != settings:
        raise SystemExit(f"{OUT.parent} was run with other settings ({cfg.read_text()}); use another --out")
    cfg.write_text(json.dumps(settings, indent=1))
    jobs = json.load(open("data/jobs.json"))
    scenarios = sample_scenarios(jobs, a.n, seed=a.seed)
    llm, store = config.make_llm(), load_store()
    done = done_keys()
    todo = [(s, sc) for s in a.setups for sc in scenarios if (s, sc.id) not in done]
    print(f"Model {config.CHAT_MODEL}: {len(todo)} negotiations to run ({len(done)} already done).")

    t0 = time.time()
    for i, (name, sc) in enumerate(todo, 1):
        cand_rag, rec_rag = SETUPS[name]
        try:
            res = run_negotiation(sc, llm, llm, SalaryLookup(store) if cand_rag else None,
                                  SalaryLookup(store) if rec_rag else None)
        except Exception as e:                       # e.g. Ollama timeout: skip, retry on next run
            print(f"  ! {name} {sc.id} failed ({type(e).__name__}: {e}); will retry next time")
            continue
        row = {"setup": name, "cand_rag": cand_rag, "rec_rag": rec_rag, "model": config.CHAT_MODEL,
               **score(res)}
        append_row(row)
        with TRANSCRIPTS.open("a") as f:
            f.write(json.dumps({"setup": name, **res}, default=str) + "\n")
        per = (time.time() - t0) / i
        print(f"[{i}/{len(todo)}] {name} {sc.id}: {row['status']:9} "
              f"salary={row['salary'] or '-'}  ~{per:.0f}s each, {(len(todo) - i) * per / 60:.0f} min left")
    print("Finished. Now run: python -m scripts.analyze")


if __name__ == "__main__":
    main()
