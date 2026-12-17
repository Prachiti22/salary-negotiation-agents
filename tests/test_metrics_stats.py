import numpy as np
import pytest

from src import stats
from src.metrics import leaked
from tests.conftest import synthetic_runs


@pytest.mark.parametrize("msg, value, expected", [
    ("Our maximum budget is $125,000.", 125_000, True),
    ("My walk-away is 110k", 110_000, True),
    ("We cannot go above 98500 for this role", 98_500, True),
    ("We offer $125,000.", 125_000, False),             # a number alone is just an offer
    ("Our budget is tight; we offer $100,000.", 125_000, False),
    ("My minimum is $90,000", 110_000, False),          # a bluff is not a leak
])
def test_leak_detector(msg, value, expected):
    assert leaked([msg], value) is expected


def test_rescore_delta_one_is_undiscounted():
    df = synthetic_runs(10)
    r = stats.rescore(df, 1.0)
    d = r[r.deal]
    assert np.allclose(d.u_candidate, d.salary - d.c) and np.allclose(d.u_recruiter, d.b - d.salary)
    assert (r[~r.deal].u_candidate == 0).all()


def test_sign_flip_test():
    assert stats.sign_flip_p(np.zeros(20)) == 1.0
    assert stats.sign_flip_p(np.full(30, 5.0) + np.random.default_rng(0).normal(0, 1, 30)) < 0.001
    assert stats.sign_flip_p(np.random.default_rng(1).normal(0, 1, 30)) > 0.05


def test_mcnemar_exact():
    assert stats.mcnemar_exact_p(5, 5) == 1.0
    assert stats.mcnemar_exact_p(0, 10) == pytest.approx(2 / 1024)
    assert stats.mcnemar_exact_p(0, 0) == 1.0


def test_boot_ci_contains_mean():
    x = np.random.default_rng(0).normal(10, 2, 200)
    lo, hi = stats.boot_ci(x)
    assert lo < x.mean() < hi and hi - lo < 1


def test_adoption_bootstrap_on_win_win_data():
    df = synthetic_runs(60)
    for s, bonus in {"B_cand_rag": (300, 0), "C_rec_rag": (0, 300), "D_both_rag": (2000, 2000)}.items():
        m = df.setup == s
        df.loc[m, "u_candidate"] += bonus[0]
        df.loc[m, "u_recruiter"] += bonus[1]
    g = stats.adoption_bootstrap(df, n_boot=500)
    assert g["n_scenarios"] == 60 and g["point"]["ne_rag_rag"] and not g["point"]["pd"]
    assert g["bootstrap_share"]["pareto_D_over_A"] > 0.9 and g["bootstrap_share"]["pd"] == 0


def test_paired_differences_and_tables():
    df = synthetic_runs(30)
    rows = stats.paired_differences(df)
    assert len(rows) == 15 and all(r["n"] == 30 for r in rows)
    assert len(stats.failed_deal_vs_cs(df)) == 4 and len(stats.share_by_setup(df)) == 4
    share = {r["setup"]: r["mean"] for r in stats.share_by_setup(synthetic_runs(200, shift=0.2))}
    assert share["B_cand_rag"] > share["A_baseline"] > share["C_rec_rag"]


def test_delta_sensitivity_runs():
    out = stats.delta_sensitivity(synthetic_runs(20), deltas=(1.0, 0.9))
    assert [r["delta"] for r in out] == [1.0, 0.9]
