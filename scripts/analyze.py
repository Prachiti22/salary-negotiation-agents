"""Turn results/runs.csv into tables and figures for the final talk and report.

Usage: python -m scripts.analyze
Writes results/summary.csv, results/adoption_game.txt and results/figures/*.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.game_theory import rubinstein_proposer_share, solve_adoption_game

RES = Path("results")
FIG = RES / "figures"
ORDER = ["A_baseline", "B_cand_rag", "C_rec_rag", "D_both_rag"]
LABELS = {"A_baseline": "A\nneither", "B_cand_rag": "B\ncandidate", "C_rec_rag": "C\nrecruiter",
          "D_both_rag": "D\nboth"}
CAND, REC = "#257de0", "#f47230"          # candidate = blue, recruiter = orange, everywhere
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


def as_bool(s):
    return s.astype(str).str.lower().isin(["true", "1"])


def load() -> pd.DataFrame:
    df = pd.read_csv(RES / "runs.csv")
    for c in ["cand_rag", "rec_rag", "zopa", "deal", "failed_efficient_trade", "irrational_deal",
              "cand_leaked", "rec_leaked", "cs_trade"]:
        df[c] = as_bool(df[c])
    df["setup"] = pd.Categorical(df["setup"], ORDER, ordered=True)
    return df


def summary(df: pd.DataFrame) -> pd.DataFrame:
    z = df[df.zopa]
    out = pd.DataFrame({
        "negotiations": df.groupby("setup", observed=True).size(),
        "deal_rate": df.groupby("setup", observed=True).deal.mean(),
        "failed_deal_rate_when_possible": z.groupby("setup", observed=True).failed_efficient_trade.mean(),
        "cs_benchmark_failed_rate": z.groupby("setup", observed=True).cs_trade.apply(lambda s: 1 - s.mean()),
        "cand_surplus_share_mean": df.groupby("setup", observed=True).cand_share.mean(),
        "cand_surplus_share_std": df.groupby("setup", observed=True).cand_share.std(),
        "gap_to_nash_mean_usd": df.groupby("setup", observed=True).gap_to_nbs.mean(),
        "rounds_mean": df.groupby("setup", observed=True).rounds.mean(),
        "cand_leak_rate": df.groupby("setup", observed=True).cand_leaked.mean(),
        "rec_leak_rate": df.groupby("setup", observed=True).rec_leaked.mean(),
        "irrational_deal_rate": df.groupby("setup", observed=True).irrational_deal.mean(),
        "rag_calls_cand_mean": df.groupby("setup", observed=True).rag_calls_candidate.mean(),
        "rag_calls_rec_mean": df.groupby("setup", observed=True).rag_calls_recruiter.mean(),
        "invalid_moves_cand_mean": df.groupby("setup", observed=True).invalid_moves_candidate.mean(),
        "invalid_moves_rec_mean": df.groupby("setup", observed=True).invalid_moves_recruiter.mean(),
    })
    return out.round(3)


def adoption(df: pd.DataFrame):
    act = lambda x: "rag" if x else "no_rag"
    samples = {(act(cr), act(rr)): g[["u_candidate", "u_recruiter"]].to_numpy()
               for (cr, rr), g in df.groupby(["cand_rag", "rec_rag"])}
    if len(samples) < 4:
        return None, "Adoption game needs all four setups; run the missing ones first."
    g = solve_adoption_game(samples)
    lines = ["AI adoption game: mean (std) utility in $, discounted by delay", ""]
    for k in [("no_rag", "no_rag"), ("no_rag", "rag"), ("rag", "no_rag"), ("rag", "rag")]:
        m, s = g.payoffs[k], g.std[k]
        lines.append(f"candidate={k[0]:6} recruiter={k[1]:6} -> candidate {m[0]:>9,.0f} ({s[0]:,.0f})"
                     f" | recruiter {m[1]:>9,.0f} ({s[1]:,.0f})")
    lines += ["", f"Pure Nash equilibria: {g.pure_nash}", f"Dominant strategies: {g.dominant}",
              f"Prisoner's Dilemma: {g.is_prisoners_dilemma}",
              f"PD pattern holds in {g.pd_bootstrap_prob:.0%} of 2,000 bootstrap resamples"]
    return g, "\n".join(lines)


def fig_surplus(df):
    d = df[df.deal & df.zopa & df.cand_share.notna()]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    rng = np.random.default_rng(0)
    for i, s in enumerate(ORDER):
        v = d[d.setup == s].cand_share.to_numpy()
        if len(v):
            ax.scatter(i + rng.uniform(-0.14, 0.14, len(v)), v, s=16, color=CAND, alpha=0.45, lw=0)
            ax.plot([i - 0.28, i + 0.28], [v.mean()] * 2, color=INK, lw=2.5, solid_capstyle="round")
    rub = 1 - rubinstein_proposer_share(config.DELTA_RECRUITER, config.DELTA_CANDIDATE)
    ax.axhline(0.5, color=MUTED, lw=1.2, ls="--")
    ax.text(3.45, 0.5 + 0.015, "Nash bargaining 50%", va="bottom", fontsize=10, color=MUTED)
    ax.axhline(rub, color=MUTED, lw=1, ls=":")
    ax.text(3.45, rub - 0.015, f"Rubinstein {rub:.1%}", va="top", fontsize=10, color=MUTED)
    ax.set_xticks(range(4), [LABELS[s] for s in ORDER])
    ax.set_xlim(-0.5, 4.6)
    ax.set_ylabel("Candidate's share of the surplus")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_title("Who has RAG shifts the split  (dots = deals, bar = mean)", loc="left", fontsize=13, color=INK)
    ax.set_xlabel("Setup: who has the RAG tool")
    fig.tight_layout()
    fig.savefig(FIG / "surplus_share.png")
    plt.close(fig)


def fig_failed(df, summ):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    vals = summ.failed_deal_rate_when_possible.reindex(ORDER).fillna(0).to_numpy()
    x = np.arange(4)
    ax.bar(x, vals, width=0.55, color="#8a96a8")
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.015, f"{v:.0%}", ha="center", fontsize=11, color=INK)
    cs = summ.cs_benchmark_failed_rate.mean()
    ax.axhline(cs, color=INK, lw=1.5, ls="--")
    ax.text(3.4, cs + 0.02, f"Chatterjee–Samuelson\nbenchmark {cs:.0%}", va="bottom", fontsize=10, color=INK)
    ax.set_xticks(x, [LABELS[s] for s in ORDER])
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(0, max(1.0, vals.max() + 0.1))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("Possible deals that failed")
    ax.set_xlabel("Setup: who has the RAG tool")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Failed deals when a deal was possible (c < b)", loc="left", fontsize=13, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "failed_deals.png")
    plt.close(fig)


def fig_leakage(summ):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(4)
    c = summ.cand_leak_rate.reindex(ORDER).fillna(0).to_numpy()
    r = summ.rec_leak_rate.reindex(ORDER).fillna(0).to_numpy()
    ax.bar(x - 0.15, c, width=0.28, color=CAND, label="Candidate signalled c")
    ax.bar(x + 0.15, r, width=0.28, color=REC, label="Recruiter signalled b")
    ax.set_xticks(x, [LABELS[s] for s in ORDER])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("Negotiations with a leak")
    ax.set_xlabel("Setup: who has the RAG tool")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("How often agents signalled their private limit", loc="left", fontsize=13, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "leakage.png")
    plt.close(fig)


def fig_matrix(g):
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 3)
    ax.axis("off")
    acts = [("no_rag", "No RAG"), ("rag", "RAG")]
    for j, (_, name) in enumerate(acts):
        ax.text(1.5 + j, 2.75, f"Recruiter: {name}", ha="center", fontsize=12, weight="bold", color=INK)
    for i, (ac, name) in enumerate(acts):
        ax.text(0.45, 2.0 - i, f"Candidate:\n{name}", ha="center", va="center", fontsize=12,
                weight="bold", color=INK)
        for j, (ar, _) in enumerate(acts):
            y0 = 2.5 - (i + 1)
            eq = (ac, ar) in g.pure_nash
            ax.add_patch(plt.Rectangle((1 + j + 0.03, y0 + 0.03), 0.94, 0.94, fill=True,
                                       facecolor="#fde3d3" if eq else "#f5f5f5",
                                       edgecolor=REC if eq else GRID, lw=2 if eq else 1))
            m, s = g.payoffs[(ac, ar)], g.std[(ac, ar)]
            ax.text(1.5 + j, y0 + 0.62, f"${m[0]:,.0f}", ha="center", fontsize=12, color=CAND, weight="bold")
            ax.text(1.5 + j, y0 + 0.46, f"± {s[0]:,.0f}", ha="center", fontsize=9, color=MUTED)
            ax.text(1.5 + j, y0 + 0.26, f"${m[1]:,.0f}", ha="center", fontsize=12, color=REC, weight="bold")
            ax.text(1.5 + j, y0 + 0.10, f"± {s[1]:,.0f}", ha="center", fontsize=9, color=MUTED)
    verdict = "Prisoner's Dilemma" if g.is_prisoners_dilemma else "Not a Prisoner's Dilemma"
    ax.text(0.02, 0.22, f"Blue = candidate, orange = recruiter (mean ± std).\n"
            f"Shaded = Nash equilibrium. {verdict} "
            f"(holds in {g.pd_bootstrap_prob:.0%} of bootstrap resamples).", fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(FIG / "adoption_game.png")
    plt.close(fig)


def write_stats(df: pd.DataFrame):
    """Paired statistical tests -> results/stats.json and a readable results/stats.txt."""
    import json
    from src import stats
    out = {
        "adoption_game": stats.adoption_bootstrap(df),
        "paired_differences": stats.paired_differences(df),
        "failed_deals_vs_cs": stats.failed_deal_vs_cs(df),
        "candidate_share": stats.share_by_setup(df),
        "recruiter_leak": stats.rate_by_setup(df, "rec_leaked"),
        "candidate_leak": stats.rate_by_setup(df, "cand_leaked"),
        "deal_rate": stats.rate_by_setup(df, "deal"),
        "delta_sensitivity": stats.delta_sensitivity(df),
    }
    (RES / "stats.json").write_text(json.dumps(out, indent=1, default=str))
    g = out["adoption_game"]
    lines = [f"Scenarios (paired across setups): {g['n_scenarios']}",
             f"Point estimate: {g['point']}",
             "Share of bootstrap resamples where each property holds:"]
    lines += [f"  {k:20} {v:.2f}" for k, v in g["bootstrap_share"].items()]
    lines += ["", "Paired differences (mean $, 95% CI, sign-flip p):"]
    lines += [f"  {r['comparison']:26} {r['measure']:9} {r['mean_diff']:>9,.0f}  CI {r['ci95']}  p={r['p_value']}"
              for r in out["paired_differences"]]
    lines += ["", "Failed deals when a deal was possible vs Chatterjee-Samuelson (exact McNemar p):"]
    lines += [f"  {r['setup']:11} LLM {r['llm_failed_rate']:.2f} CI {r['llm_ci95']}  CS {r['cs_failed_rate']:.2f}  "
              f"p={r['mcnemar_p']}  (n={r['n_possible']})" for r in out["failed_deals_vs_cs"]]
    lines += ["", "Candidate share of surplus (deals reached):"]
    lines += [f"  {r['setup']:11} {r['mean']}  CI {r['ci95']}  deals={r['deals']}" for r in out["candidate_share"]]
    lines += ["", "Cost-of-delay sensitivity (re-scored with each discount factor):"]
    for r in out["delta_sensitivity"]:
        bs = r["bootstrap_share"]
        lines.append(f"  delta={r['delta']:.2f}  NE(RAG,RAG)={r['point']['ne_rag_rag']}  PD={r['point']['pd']}  "
                     f"Pareto D>A={r['point']['pareto_D_over_A']}  |  boot NE {bs['ne_rag_rag']:.2f}, "
                     f"PD {bs['pd']:.2f}, Pareto {bs['pareto_D_over_A']:.2f}")
    (RES / "stats.txt").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    import argparse
    global RES, FIG
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results", help="folder holding runs.csv")
    a = ap.parse_args()
    RES = Path(a.results)
    FIG = RES / "figures"
    FIG.mkdir(parents=True, exist_ok=True)
    df = load()
    summ = summary(df)
    summ.to_csv(RES / "summary.csv")
    print(summ.T.to_string(), "\n")
    g, text = adoption(df)
    (RES / "adoption_game.txt").write_text(text)
    print(text, "\n")
    if g:
        write_stats(df)
        fig_matrix(g)
    fig_surplus(df)
    fig_failed(df, summ)
    fig_leakage(summ)
    print(f"\nTables and figures saved in {RES}/")


if __name__ == "__main__":
    main()
