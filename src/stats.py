"""Statistics for the final analysis.

Every setup faces the same scenarios (same seed), so comparisons between setups are
PAIRED by scenario: resample scenarios, keep each scenario's four outcomes together.
"""
from __future__ import annotations

from math import comb

import numpy as np
import pandas as pd

from .game_theory import ACTIONS

SETUPS = ["A_baseline", "B_cand_rag", "C_rec_rag", "D_both_rag"]
CELL = {"A_baseline": ("no_rag", "no_rag"), "B_cand_rag": ("rag", "no_rag"),
        "C_rec_rag": ("no_rag", "rag"), "D_both_rag": ("rag", "rag")}


def rescore(df: pd.DataFrame, delta: float) -> pd.DataFrame:
    """Recompute utilities with another per-offer discount factor (cost of delay)."""
    out = df.copy()
    disc = delta ** out["rounds"].astype(float)
    deal = out["deal"].astype(bool)
    out["u_candidate"] = np.where(deal, (out["salary"] - out["c"]) * disc, 0.0)
    out["u_recruiter"] = np.where(deal, (out["b"] - out["salary"]) * disc, 0.0)
    return out


def paired_matrix(df: pd.DataFrame, col: str) -> np.ndarray:
    """scenarios x 4 setups array of `col`, rows = scenarios present in all setups."""
    w = df.pivot(index="id", columns="setup", values=col)
    return w[SETUPS].dropna().to_numpy(dtype=float)


def sign_flip_p(diff: np.ndarray, n_perm: int = 10_000, seed: int = 0) -> float:
    """Two-sided paired permutation test of mean(diff) = 0 by random sign flips."""
    diff = np.asarray(diff, float)
    if not np.any(diff):
        return 1.0
    rng = np.random.default_rng(seed)
    obs = abs(diff.mean())
    flips = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    null = np.abs((flips * diff).mean(axis=1))
    return float((np.sum(null >= obs - 1e-12) + 1) / (n_perm + 1))


def boot_ci(x: np.ndarray, n_boot: int = 5000, seed: int = 0, stat=np.mean) -> tuple[float, float]:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    bs = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def mcnemar_exact_p(a_only: int, b_only: int) -> float:
    """Exact two-sided McNemar test from the two discordant counts."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return float(min(1.0, p))


def _game_props(uc: np.ndarray, ur: np.ndarray) -> dict:
    """uc, ur: mean utilities per setup in SETUPS order."""
    p = {CELL[s]: (uc[i], ur[i]) for i, s in enumerate(SETUPS)}
    dom_c = all(p[("rag", y)][0] > p[("no_rag", y)][0] for y in ACTIONS)
    dom_r = all(p[(x, "rag")][1] > p[(x, "no_rag")][1] for x in ACTIONS)
    ne = []
    for a in ACTIONS:
        for b in ACTIONS:
            if all(p[(a, b)][0] >= p[(x, b)][0] for x in ACTIONS) and \
               all(p[(a, b)][1] >= p[(a, y)][1] for y in ACTIONS):
                ne.append((a, b))
    both, base = p[("rag", "rag")], p[("no_rag", "no_rag")]
    return {"dom_c": bool(dom_c), "dom_r": bool(dom_r), "ne_rag_rag": ("rag", "rag") in ne,
            "ne_unique_rag_rag": ne == [("rag", "rag")],
            "pd": bool(dom_c and dom_r and base[0] > both[0] and base[1] > both[1]),
            "pareto_D_over_A": bool(both[0] > base[0] and both[1] > base[1])}


def adoption_bootstrap(df: pd.DataFrame, n_boot: int = 5000, seed: int = 0) -> dict:
    """Share of paired scenario resamples in which each game property holds."""
    uc, ur = paired_matrix(df, "u_candidate"), paired_matrix(df, "u_recruiter")
    rng = np.random.default_rng(seed)
    keys = ["dom_c", "dom_r", "ne_rag_rag", "ne_unique_rag_rag", "pd", "pareto_D_over_A"]
    hits = dict.fromkeys(keys, 0)
    for _ in range(n_boot):
        i = rng.integers(0, len(uc), len(uc))
        props = _game_props(uc[i].mean(0), ur[i].mean(0))
        for k in keys:
            hits[k] += props[k]
    point = _game_props(uc.mean(0), ur.mean(0))
    return {"n_scenarios": len(uc), "point": point,
            "bootstrap_share": {k: hits[k] / n_boot for k in keys}}


def paired_differences(df: pd.DataFrame) -> list[dict]:
    """B, C, D versus A (and D versus B, C) for each side's utility and the joint gain."""
    uc, ur = paired_matrix(df, "u_candidate"), paired_matrix(df, "u_recruiter")
    joint = uc + ur
    rows = []
    for j, k in [(1, 0), (2, 0), (3, 0), (3, 1), (3, 2)]:
        for name, m in [("candidate", uc), ("recruiter", ur), ("joint", joint)]:
            d = m[:, j] - m[:, k]
            rows.append({"comparison": f"{SETUPS[j]} - {SETUPS[k]}", "measure": name,
                         "mean_diff": round(float(d.mean()), 1), "ci95": boot_ci(d),
                         "p_value": round(sign_flip_p(d), 4), "n": len(d)})
    return rows


def failed_deal_vs_cs(df: pd.DataFrame) -> list[dict]:
    """Per setup: failed-deal rate among possible deals vs. Chatterjee-Samuelson on the same
    scenarios, with an exact McNemar test on the paired outcomes."""
    out = []
    for s in SETUPS:
        z = df[(df.setup == s) & df.zopa.astype(bool)]
        llm_fail = z.failed_efficient_trade.astype(bool).to_numpy()
        cs_fail = ~z.cs_trade.astype(bool).to_numpy()
        out.append({"setup": s, "n_possible": int(len(z)),
                    "llm_failed_rate": round(float(llm_fail.mean()), 3),
                    "llm_ci95": boot_ci(llm_fail.astype(float)),
                    "cs_failed_rate": round(float(cs_fail.mean()), 3),
                    "mcnemar_p": round(mcnemar_exact_p(int((llm_fail & ~cs_fail).sum()),
                                                       int((~llm_fail & cs_fail).sum())), 4)})
    return out


def share_by_setup(df: pd.DataFrame) -> list[dict]:
    out = []
    for s in SETUPS:
        v = df[(df.setup == s) & df.deal.astype(bool) & df.zopa.astype(bool)].cand_share.dropna().to_numpy(float)
        out.append({"setup": s, "deals": len(v), "mean": round(float(v.mean()), 3) if len(v) else None,
                    "ci95": boot_ci(v)})
    return out


def rate_by_setup(df: pd.DataFrame, col: str) -> list[dict]:
    out = []
    for s in SETUPS:
        v = df[df.setup == s][col].astype(bool).to_numpy(float)
        out.append({"setup": s, "rate": round(float(v.mean()), 3), "ci95": boot_ci(v)})
    return out


def delta_sensitivity(df: pd.DataFrame, deltas=(1.0, 0.95, 0.9, 0.85, 0.8)) -> list[dict]:
    """Re-solve the adoption game with different costs of delay (same negotiations)."""
    out = []
    for d in deltas:
        r = rescore(df, d)
        b = adoption_bootstrap(r, n_boot=2000)
        means = r.groupby("setup", observed=True)[["u_candidate", "u_recruiter"]].mean().reindex(SETUPS)
        out.append({"delta": d, "point": b["point"], "bootstrap_share": b["bootstrap_share"],
                    "means": {s: [round(float(x), 0) for x in means.loc[s]] for s in SETUPS}})
    return out
