import numpy as np
import pytest

from src.game_theory import (chatterjee_samuelson_efficiency, chatterjee_samuelson_linear,
                             nash_bargaining_salary, rubinstein_proposer_share, rubinstein_salary,
                             solve_adoption_game)


def test_nash_bargaining_splits_surplus():
    assert nash_bargaining_salary(100_000, 120_000) == 110_000
    assert nash_bargaining_salary(100_000, 100_000) == 100_000
    assert nash_bargaining_salary(130_000, 120_000) is None


@pytest.mark.parametrize("d", [0.5, 0.9, 0.95, 0.99])
def test_rubinstein_symmetric_share(d):
    assert rubinstein_proposer_share(d, d) == pytest.approx(1 / (1 + d))
    assert rubinstein_proposer_share(d, d) > 0.5          # first-mover advantage


def test_rubinstein_patience_is_power():
    assert rubinstein_proposer_share(0.99, 0.5) > rubinstein_proposer_share(0.5, 0.99)
    assert rubinstein_proposer_share(0.0, 0.0) == 1.0     # impatient responder takes anything


def test_rubinstein_salary_first_mover():
    c, b, d = 100_000, 120_000, 0.95
    share = 1 / (1 + d)
    assert rubinstein_salary(c, b, d, d, "recruiter") == pytest.approx(b - share * 20_000)
    assert rubinstein_salary(c, b, d, d, "candidate") == pytest.approx(c + share * 20_000)
    assert rubinstein_salary(130_000, 120_000, d, d) is None


def test_chatterjee_samuelson_rule():
    trade, price, ask, bid = chatterjee_samuelson_linear(0.2, 0.5, 0, 1)
    assert trade and ask == pytest.approx(2 / 3 * 0.2 + 0.25) and bid == pytest.approx(2 / 3 * 0.5 + 1 / 12)
    assert price == pytest.approx((ask + bid) / 2)
    assert not chatterjee_samuelson_linear(0.3, 0.5, 0, 1)[0]      # gap < 1/4: no trade
    assert chatterjee_samuelson_linear(0.3, 0.55, 0, 1)[0]         # gap = 1/4: trade
    # scaling to dollars gives the same decision
    assert chatterjee_samuelson_linear(91_000, 100_000, 85_000, 115_000)[0] == \
        chatterjee_samuelson_linear(0.2, 0.5, 0, 1)[0]


def test_chatterjee_samuelson_efficiency_matches_theory():
    r = chatterjee_samuelson_efficiency(n=400_000)
    assert r["p_efficient_trade"] == pytest.approx(0.5, abs=0.005)
    assert r["p_cs_trade"] == pytest.approx(9 / 32, abs=0.005)
    assert r["share_of_efficient_trades_lost"] == pytest.approx(7 / 16, abs=0.01)
    assert r["gains_cs"] / r["gains_first_best"] == pytest.approx((9 / 64) / (1 / 6), abs=0.01)


def _samples(cells, n=300, seed=0):
    rng = np.random.default_rng(seed)
    return {k: np.column_stack([rng.normal(a, 1, n), rng.normal(b, 1, n)]) for k, (a, b) in cells.items()}


def test_adoption_game_prisoners_dilemma():
    g = solve_adoption_game(_samples({("no_rag", "no_rag"): (10, 10), ("rag", "no_rag"): (15, 2),
                                      ("no_rag", "rag"): (2, 15), ("rag", "rag"): (6, 6)}), n_boot=300)
    assert g.pure_nash == [("rag", "rag")] and g.is_prisoners_dilemma and g.pd_bootstrap_prob > 0.95


def test_adoption_game_win_win_is_not_pd():
    g = solve_adoption_game(_samples({("no_rag", "no_rag"): (10, 10), ("rag", "no_rag"): (12, 8),
                                      ("no_rag", "rag"): (8, 12), ("rag", "rag"): (14, 14)}), n_boot=300)
    assert g.pure_nash == [("rag", "rag")] and not g.is_prisoners_dilemma
    assert g.dominant == {"candidate": "rag", "recruiter": "rag"}


def test_adoption_game_coordination_has_two_equilibria():
    g = solve_adoption_game(_samples({("no_rag", "no_rag"): (10, 10), ("rag", "no_rag"): (0, 0),
                                      ("no_rag", "rag"): (0, 0), ("rag", "rag"): (8, 8)}), n_boot=100)
    assert set(g.pure_nash) == {("no_rag", "no_rag"), ("rag", "rag")}
    assert g.dominant == {"candidate": None, "recruiter": None}
