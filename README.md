# AI vs. AI Salary Negotiation

**What happens when a job candidate's AI negotiates against a recruiter's AI, and either side can give its agent real market salary data?**

Two LLM agents (Llama 3.1 8B) bargain over a salary in alternating offers, each with a private limit. Either agent can be given a **RAG tool** that searches 1,907 U.S. Bureau of Labor Statistics wage records. Running all four combinations of who has RAG on the same scenarios turns "should I use an AI negotiator?" into a 2×2 game, which is compared with Nash bargaining, Rubinstein's alternating-offers model and the Chatterjee–Samuelson double auction.

Final project for ECE-GY 6263 Game Theory (NYU Tandon, Fall 2026) · Prachiti Kulkarni

**[Interactive demo](https://claude.ai/artifact/8BDbQtfwxVXCghiux3j16o)**: replay any of the 600 negotiations turn by turn

**Stack:** Python · LangGraph · LangChain · Chroma · Ollama (Llama 3.1 8B, nomic-embed-text) · pandas · matplotlib · pytest

## Key results (400 negotiations, 100 scenarios × 4 setups)

| Setup | Candidate gain | Recruiter gain | Candidate's share of surplus | Possible deals that failed |
|---|---|---|---|---|
| A · neither has RAG | $1,056 | $869 | 60% | 56% |
| B · candidate only | $1,187 | $599 | 67% | 47% |
| C · recruiter only | $561 | $960 | **37%** | **62%** |
| D · both | **$1,440** | **$906** | 60% | 47% |

Gains are mean discounted utilities per negotiation (salary minus limit, $0 if no deal).

1. **Using RAG is the equilibrium, but not a Prisoner's Dilemma.** (RAG, RAG) is the unique pure Nash equilibrium. The dilemma pattern appears in under 1% of paired bootstrap resamples. The joint gain from mutual adoption (+$420, 95% CI −$388 to +$1,216) is not distinguishable from zero.
2. **Information decides who wins.** Recruiter-only RAG cuts the candidate's share from 60% to 37%. Adopting RAG back is worth $879 per negotiation to the candidate (p = 0.006). This replicates in both halves of the data.
3. **LLM agents miss more deals than rational bargainers.** 47–62% of feasible deals failed, against 36% for the Chatterjee–Samuelson equilibrium on the same scenarios.
4. **Only one side concedes.** Recruiters raise their offers about 7% over a negotiation; candidate agents *raise* their ask about 2%, and 82% raise it at least once.
5. **The equilibrium depends on the protocol.** With 4 or 12 offers instead of 8 (same 25 scenarios), mutual adoption stops being an equilibrium; the game shows two asymmetric equilibria where only one side adopts. Fewer offers kill deals (87% of feasible deals fail with 4 offers), and more offers don't help (65% fail with 12, against 52% with 8).
6. **Limits must be enforced in code.** Without a guardrail, 8 of 12 pilot deals broke an agent's own limit. With it, no deal did, though agents still tried 2–3 times per negotiation.

## How it works

```
BLS wage data ──► Chroma vector store ──► RAG search tool (optional per side)
                                               │
              ┌────────── LangGraph loop ──────▼────────┐
              │  Candidate agent  ⇄  Recruiter agent    │  Llama 3.1 8B via Ollama
              │  knows c only         knows b only      │
              │  guardrail: no offer/accept past limit  │
              └───────────────────┬─────────────────────┘
                                  ▼
             metrics · benchmarks · 2×2 adoption game · bootstrap tests
```

Each turn, an agent replies in JSON with one action: `offer`, `accept`, `walk_away`, or `search` (when it has the tool).

## Project layout

| Path | What it does |
| --- | --- |
| `src/game_theory.py` | Nash bargaining, Rubinstein, Chatterjee–Samuelson; 2×2 adoption-game solver |
| `src/agents.py` | Candidate and recruiter agents, guardrail, LangGraph negotiation loop |
| `src/rag_tool.py` | Chroma store and the logged salary-search tool |
| `src/salary_data.py` | Loads the BLS OEWS file into retrievable documents |
| `src/metrics.py` | Outcomes, surplus share, failed deals, leak detector |
| `src/stats.py` | Paired bootstrap, sign-flip and McNemar tests; cost-of-delay re-scoring |
| `scripts/run_experiments.py` | Runs the setups; resumable; `--rounds`, `--delta`, `--out` options |
| `scripts/analyze.py` | Tables, statistics and figures |
| `scripts/dynamics.py` | Opening offers and concession paths |
| `scripts/sensitivity.py` | Compares 4, 8 and 12 offers |
| `tests/` | 55 tests that run without the LLM, using scripted fake models |
| `results/` | All runs and full transcripts |

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                       # 55 tests, no LLM needed

# Install Ollama (https://ollama.com), then:
ollama pull llama3.1:8b && ollama pull nomic-embed-text

# Salary data: download the "Metropolitan and nonmetropolitan area" XLSX
# from https://www.bls.gov/oes/tables.htm into data/, then:
python -m scripts.build_salary_db data/MSA_M2025_dl.xlsx
python -m scripts.check_setup

python -m scripts.run_negotiation --cand-rag --rec-rag --seed 3   # watch one negotiation
./run_overnight.sh                                                # main experiment (~8 h on a laptop)
./run_sensitivity.sh                                              # 4 vs 12 offers
python -m scripts.analyze && python -m scripts.dynamics && python -m scripts.sensitivity
```

Runs resume automatically if interrupted. Every number in the results traces back to `results/transcripts.jsonl`.

## License

MIT. Salary data: U.S. Bureau of Labor Statistics (public domain).
