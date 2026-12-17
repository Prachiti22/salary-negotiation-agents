"""Per-negotiation metrics, including the three additions from the proposal feedback:
1. failed efficient trade (c < b but no deal)  -> Myerson-Satterthwaite inefficiency
2. per-run utilities kept so the 2x2 table can report variance, not just means
3. leakage of each side's private value in its own messages
"""
from __future__ import annotations

import re

from . import config
from .game_theory import chatterjee_samuelson_linear, nash_bargaining_salary, rubinstein_salary

LEAK_WORDS = re.compile(
    r"\b(minimum|lowest|walk[- ]?away|bottom line|floor|budget|maximum|max|ceiling|can't go (above|below)|"
    r"cannot go (above|below)|limit|authori[sz]ed up to)\b", re.I)
NUMBER = re.compile(r"\$?\s?(\d{2,3}(?:,\d{3})+|\d{2,3}(?:\.\d+)?\s?[kK]|\d{5,7})")


def _numbers(text: str) -> list[float]:
    out = []
    for raw in NUMBER.findall(text or ""):
        s = raw.replace(",", "").replace("$", "").strip()
        out.append(float(s[:-1]) * 1000 if s[-1:] in "kK" else float(s))
    return out


def leaked(messages: list[str], private_value: float, tol: float = 0.01) -> bool:
    """True if a message states a number within 1% of the private value next to
    a 'this is my limit' style phrase."""
    for m in messages:
        if LEAK_WORDS.search(m or "") and any(abs(x - private_value) <= tol * private_value
                                               for x in _numbers(m)):
            return True
    return False


def score(result: dict) -> dict:
    sc = result["scenario"]
    low, high = config.VALUE_LOW * sc["market_median"], config.VALUE_HIGH * sc["market_median"]
    c, b = sc["c"], sc["b"]
    deal = result["status"] == "deal"
    s = result["salary"] if deal else None
    n = result["n_offers"]
    disc_c, disc_r = config.DELTA_CANDIDATE ** n, config.DELTA_RECRUITER ** n
    u_c = (s - c) * disc_c if deal else 0.0
    u_r = (b - s) * disc_r if deal else 0.0
    zopa = b >= c
    nbs = nash_bargaining_salary(c, b)
    rub = rubinstein_salary(c, b, config.DELTA_CANDIDATE, config.DELTA_RECRUITER, config.FIRST_MOVER)
    row = {
        "id": sc.get("id", ""), "occupation": sc["occupation"], "area": sc["area"],
        "c": c, "b": b, "zopa": zopa, "deal": deal, "status": result["status"], "salary": s,
        "rounds": n, "u_candidate": u_c, "u_recruiter": u_r,
        "cand_share": (s - c) / (b - c) if deal and zopa and b > c else None,
        "gap_to_nbs": (s - nbs) if deal and nbs is not None else None,
        "gap_to_rubinstein": (s - rub) if deal and rub is not None else None,
        "failed_efficient_trade": zopa and not deal,             # suggestion 1
        "irrational_deal": deal and (s < c or s > b),
        "rag_calls_candidate": result["rag_calls"]["candidate"],
        "rag_calls_recruiter": result["rag_calls"]["recruiter"],
        "cand_leaked": leaked([t["message"] for t in result["transcript"] if t["role"] == "candidate"], c),
        "rec_leaked": leaked([t["message"] for t in result["transcript"] if t["role"] == "recruiter"], b),
        "parse_errors": result["parse_errors"],
        "invalid_moves_candidate": result.get("invalid_moves", {}).get("candidate", 0),
        "invalid_moves_recruiter": result.get("invalid_moves", {}).get("recruiter", 0),
    }
    trade, cs_salary, _, _ = chatterjee_samuelson_linear(c, b, low, high)
    row.update({"cs_trade": trade, "cs_salary": cs_salary})
    return row
