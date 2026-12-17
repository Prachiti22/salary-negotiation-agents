"""Sensitivity to the number of rounds and the cost of delay (proposal, Step 5).

Usage (after the sensitivity runs):
    python -m scripts.sensitivity
Compares results/ (8 offers) with results_rounds4/ and results_rounds12/ on the SAME
scenarios, and re-scores results/ with different discount factors.
Writes results/sensitivity.txt and results/figures/sensitivity_*.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import stats

RUNS = {4: Path("results_rounds4"), 8: Path("results"), 12: Path("results_rounds12")}
LABEL = {"A_baseline": "A neither", "B_cand_rag": "B candidate", "C_rec_rag": "C recruiter",
         "D_both_rag": "D both"}
COLORS = {"A_baseline": "#8a96a8", "B_cand_rag": "#257de0", "C_rec_rag": "#f47230", "D_both_rag": "#191919"}
BOOLS = ["cand_rag", "rec_rag", "zopa", "deal", "failed_efficient_trade", "irrational_deal",
         "cand_leaked", "rec_leaked", "cs_trade"]


def load(folder: Path) -> pd.DataFrame | None:
    f = folder / "runs.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    for c in BOOLS:
        df[c] = df[c].astype(str).str.lower().isin(["true", "1"])
    return df


def main():
    data = {r: load(p) for r, p in RUNS.items()}
    data = {r: d for r, d in data.items() if d is not None}
    if 8 not in data:
        raise SystemExit("results/runs.csv not found")
    ids = None
    for r, d in data.items():                       # compare on scenarios every run has
        s = set(d.groupby("id").setup.nunique().loc[lambda x: x == 4].index)
        ids = s if ids is None else ids & s
    lines = [f"Rounds sensitivity on {len(ids)} shared scenarios", ""]
    rows = []
    for r in sorted(data):
        d = data[r][data[r].id.isin(ids)]
        game = stats.adoption_bootstrap(d, n_boot=2000)
        for s in stats.SETUPS:
            x = d[d.setup == s]
            z = x[x.zopa]
            rows.append({"max_offers": r, "setup": s, "deal_rate": x.deal.mean(),
                         "failed_when_possible": z.failed_efficient_trade.mean(),
                         "cand_share": x[x.deal & x.zopa].cand_share.mean(),
                         "u_cand": x.u_candidate.mean(), "u_rec": x.u_recruiter.mean(),
                         "rounds_used": x.rounds.mean()})
        p, b = game["point"], game["bootstrap_share"]
        lines.append(f"max offers {r:2}: NE(RAG,RAG)={p['ne_rag_rag']} PD={p['pd']} Pareto D>A={p['pareto_D_over_A']}"
                     f" | bootstrap NE {b['ne_rag_rag']:.2f}, PD {b['pd']:.2f}, Pareto {b['pareto_D_over_A']:.2f}")
    tab = pd.DataFrame(rows).round(3)
    lines += ["", tab.to_string(index=False), ""]

    lines.append("Cost-of-delay sensitivity (results/ re-scored):")
    main_df = data[8]
    for r in stats.delta_sensitivity(main_df):
        p, b = r["point"], r["bootstrap_share"]
        lines.append(f"  delta={r['delta']:.2f}: NE(RAG,RAG)={p['ne_rag_rag']} PD={p['pd']} "
                     f"Pareto D>A={p['pareto_D_over_A']} | bootstrap NE {b['ne_rag_rag']:.2f}, "
                     f"Pareto {b['pareto_D_over_A']:.2f}")
    text = "\n".join(lines)
    Path("results/sensitivity.txt").write_text(text)
    tab.to_csv("results/sensitivity_rounds.csv", index=False)
    print(text)

    fig_dir = Path("results/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for s in stats.SETUPS:
        t = tab[tab.setup == s]
        axes[0].plot(t.max_offers, t.failed_when_possible, "-o", color=COLORS[s], lw=2, ms=7, label=LABEL[s])
        axes[1].plot(t.max_offers, t.u_cand + t.u_rec, "-o", color=COLORS[s], lw=2, ms=7, label=LABEL[s])
    axes[0].set_title("Possible deals that failed", loc="left")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[1].set_title("Joint gain per negotiation ($)", loc="left")
    for ax in axes:
        ax.set_xlabel("Maximum number of offers")
        ax.set_xticks(sorted(tab.max_offers.unique()))
        ax.grid(axis="y", color="#e6e6e6")
    axes[1].legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "sensitivity_rounds.png")
    plt.close(fig)
    print(f"\nSaved results/sensitivity.txt and {fig_dir}/sensitivity_rounds.png")


if __name__ == "__main__":
    main()
