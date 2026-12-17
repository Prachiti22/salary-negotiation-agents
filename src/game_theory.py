"""Game-theoretic benchmarks for the AI vs. AI salary negotiation project.

Players
-------
- Candidate (seller of labour): private reservation salary c (won't accept less).
- Recruiter (buyer of labour):  private budget b (won't pay more).
A deal at salary s gives the candidate s - c and the recruiter b - s; no deal gives 0 to both.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np


# ---------------------------------------------------------------------------
# Complete-information benchmarks
# ---------------------------------------------------------------------------
def nash_bargaining_salary(c: float, b: float) -> float | None:
    """Symmetric Nash bargaining solution: argmax_s (s - c)(b - s) = (c + b) / 2.

    Returns None when there is no zone of possible agreement (c > b).
    """
    if c > b:
        return None
    return (c + b) / 2


def rubinstein_proposer_share(delta_proposer: float, delta_responder: float) -> float:
    """Share of the surplus the first proposer gets in Rubinstein's (1982)
    infinite-horizon alternating-offers game: (1 - d2) / (1 - d1 d2)."""
    d1, d2 = delta_proposer, delta_responder
    return (1 - d2) / (1 - d1 * d2)


def rubinstein_salary(c: float, b: float, delta_candidate: float, delta_recruiter: float,
                      first_mover: str = "recruiter") -> float | None:
    """Subgame-perfect salary when one side makes the first offer."""
    if c > b:
        return None
    surplus = b - c
    if first_mover == "recruiter":
        share_r = rubinstein_proposer_share(delta_recruiter, delta_candidate)
        return b - share_r * surplus
    share_c = rubinstein_proposer_share(delta_candidate, delta_recruiter)
    return c + share_c * surplus


# ---------------------------------------------------------------------------
# Incomplete-information benchmark (professor's suggestion 1)
# ---------------------------------------------------------------------------
def chatterjee_samuelson_linear(c: float, b: float, low: float, high: float):
    """Linear Bayes-Nash equilibrium of the Chatterjee-Samuelson (1983) double auction
    when c and b are independent and uniform on [low, high].

    On the unit interval the seller asks 2/3 v_s + 1/4 and the buyer bids 2/3 v_b + 1/12;
    trade happens iff bid >= ask, i.e. iff v_b >= v_s + 1/4, at the midpoint price.
    Returns (trade: bool, salary or None, ask, bid) in dollars.
    """
    span = high - low
    xs, xb = (c - low) / span, (b - low) / span
    ask = low + span * (2 / 3 * xs + 1 / 4)
    bid = low + span * (2 / 3 * xb + 1 / 12)
    if bid >= ask:
        return True, (ask + bid) / 2, ask, bid
    return False, None, ask, bid


def chatterjee_samuelson_efficiency(n: int = 200_000, seed: int = 0) -> dict:
    """Monte-Carlo check of how much efficient trade the CS equilibrium loses.

    Closed form on [0, 1]: P(efficient trade) = 1/2, P(CS trade) = 9/32,
    expected gains 1/6 (first best) vs 9/64 (CS), i.e. 84.4% efficiency.
    """
    rng = np.random.default_rng(seed)
    vs, vb = rng.random(n), rng.random(n)
    efficient = vb > vs
    cs_trade = vb >= vs + 0.25
    return {
        "p_efficient_trade": efficient.mean(),
        "p_cs_trade": cs_trade.mean(),
        "share_of_efficient_trades_lost": 1 - cs_trade.sum() / efficient.sum(),
        "gains_first_best": np.where(efficient, vb - vs, 0).mean(),
        "gains_cs": np.where(cs_trade, vb - vs, 0).mean(),
    }


# ---------------------------------------------------------------------------
# The 2x2 "AI adoption game" (professor's suggestion 2: means AND variance)
# ---------------------------------------------------------------------------
ACTIONS = ("no_rag", "rag")


@dataclass
class AdoptionGameResult:
    payoffs: dict            # (cand_action, rec_action) -> (mean_cand, mean_rec)
    std: dict                # (cand_action, rec_action) -> (std_cand, std_rec)
    pure_nash: list          # list of action profiles
    dominant: dict           # player -> dominant action or None
    is_prisoners_dilemma: bool
    pd_bootstrap_prob: float | None  # share of bootstrap resamples where PD still holds


def _pure_nash(p: dict) -> list:
    eqs = []
    for a_c, a_r in product(ACTIONS, ACTIONS):
        best_c = all(p[(a_c, a_r)][0] >= p[(x, a_r)][0] for x in ACTIONS)
        best_r = all(p[(a_c, a_r)][1] >= p[(a_c, y)][1] for y in ACTIONS)
        if best_c and best_r:
            eqs.append((a_c, a_r))
    return eqs


def _dominant(p: dict) -> dict:
    dom = {}
    # candidate: rows
    if all(p[("rag", y)][0] > p[("no_rag", y)][0] for y in ACTIONS):
        dom["candidate"] = "rag"
    elif all(p[("no_rag", y)][0] > p[("rag", y)][0] for y in ACTIONS):
        dom["candidate"] = "no_rag"
    else:
        dom["candidate"] = None
    if all(p[(x, "rag")][1] > p[(x, "no_rag")][1] for x in ACTIONS):
        dom["recruiter"] = "rag"
    elif all(p[(x, "no_rag")][1] > p[(x, "rag")][1] for x in ACTIONS):
        dom["recruiter"] = "no_rag"
    else:
        dom["recruiter"] = None
    return dom


def _is_pd(p: dict) -> bool:
    """PD pattern: RAG strictly dominant for both, yet (no_rag, no_rag)
    gives BOTH players strictly more than (rag, rag)."""
    d = _dominant(p)
    if d["candidate"] != "rag" or d["recruiter"] != "rag":
        return False
    both_ai, neither = p[("rag", "rag")], p[("no_rag", "no_rag")]
    return neither[0] > both_ai[0] and neither[1] > both_ai[1]


def solve_adoption_game(samples: dict, n_boot: int = 2000, seed: int = 0) -> AdoptionGameResult:
    """samples: (cand_action, rec_action) -> array of shape (n_runs, 2) with
    per-negotiation utilities (candidate, recruiter)."""
    rng = np.random.default_rng(seed)
    means = {k: tuple(np.asarray(v).mean(axis=0)) for k, v in samples.items()}
    stds = {k: tuple(np.asarray(v).std(axis=0, ddof=1)) for k, v in samples.items()}
    pd_hits = 0
    for _ in range(n_boot):
        boot = {}
        for k, v in samples.items():
            v = np.asarray(v)
            boot[k] = tuple(v[rng.integers(0, len(v), len(v))].mean(axis=0))
        pd_hits += _is_pd(boot)
    return AdoptionGameResult(
        payoffs=means, std=stds, pure_nash=_pure_nash(means), dominant=_dominant(means),
        is_prisoners_dilemma=_is_pd(means), pd_bootstrap_prob=pd_hits / n_boot if n_boot else None,
    )
