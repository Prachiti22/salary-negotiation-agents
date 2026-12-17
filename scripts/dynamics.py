"""Offer dynamics: where agents open and how they concede.

Usage: python -m scripts.dynamics [--results results]
Writes <results>/dynamics.txt and <results>/figures/offer_paths.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SETUPS = ["A_baseline", "B_cand_rag", "C_rec_rag", "D_both_rag"]
LABEL = {"A_baseline": "A neither", "B_cand_rag": "B candidate", "C_rec_rag": "C recruiter", "D_both_rag": "D both"}
COLORS = {"A_baseline": "#8a96a8", "B_cand_rag": "#257de0", "C_rec_rag": "#f47230", "D_both_rag": "#191919"}


def load_offers(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.open():
        r = json.loads(line)
        sc, k = r["scenario"], {"candidate": 0, "recruiter": 0}
        for i, t in enumerate(r["transcript"]):
            if t["action"] == "offer" and t["salary"]:
                k[t["role"]] += 1
                rows.append({"setup": r["setup"], "id": sc["id"], "role": t["role"], "turn": i + 1,
                             "nth": k[t["role"]], "salary": t["salary"], "c": sc["c"], "b": sc["b"],
                             "median": sc["market_median"],
                             "vs_median": (t["salary"] - sc["market_median"]) / sc["market_median"]})
    return pd.DataFrame(rows)


def summarize(o: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    first = o[o.nth == 1]
    opening = first.groupby(["role", "setup"]).vs_median.mean().unstack("role") * 100
    seqs = o.sort_values("turn").groupby(["setup", "id", "role"]).salary.apply(np.array).reset_index()
    seqs = seqs[seqs.salary.apply(len) >= 2]
    seqs["change_pct"] = seqs.salary.apply(lambda x: (x[-1] - x[0]) / x[0] * 100)
    seqs["backtrack"] = [bool((np.diff(x) > 0).any()) if role == "candidate" else bool((np.diff(x) < 0).any())
                         for x, role in zip(seqs.salary, seqs.role)]
    moves = seqs.groupby(["role", "setup"])[["change_pct", "backtrack"]].mean()
    return opening.round(1), moves.round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    res = Path(ap.parse_args().results)
    o = load_offers(res / "transcripts.jsonl")
    opening, moves = summarize(o)
    text = ("Opening offer vs market median (%), by role:\n" + opening.to_string() +
            "\n\nWithin-negotiation change from first to last own offer (% of first offer) and share of\n"
            "negotiations with a step against the usual concession direction (candidate raising its ask,\n"
            "recruiter lowering its offer):\n" + moves.to_string())
    (res / "dynamics.txt").write_text(text)
    print(text)

    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, role in zip(axes, ["candidate", "recruiter"]):
        for s in SETUPS:
            g = o[(o.role == role) & (o.setup == s) & (o.nth <= 4)].groupby("nth").vs_median.mean() * 100
            ax.plot(g.index, g.values, "-o", color=COLORS[s], lw=2, ms=6, label=LABEL[s])
        ax.axhline(0, color="#666666", lw=1, ls="--")
        ax.set_title(f"{role.capitalize()} offers", loc="left")
        ax.set_xlabel(f"{role.capitalize()}'s n-th offer")
        ax.set_xticks([1, 2, 3, 4])
        ax.grid(axis="y", color="#e6e6e6")
    axes[0].set_ylabel("Offer vs. market median (%)")
    axes[1].legend(frameon=False, fontsize=10)
    fig.tight_layout()
    (res / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(res / "figures" / "offer_paths.png")
    print(f"\nSaved {res}/dynamics.txt and {res}/figures/offer_paths.png")


if __name__ == "__main__":
    main()
