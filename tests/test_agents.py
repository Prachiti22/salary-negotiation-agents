import math

import pytest

from src import config
from src.agents import NegotiationAgent, Scenario, _parse, run_negotiation
from src.metrics import score

SC = Scenario("Software Developers", "Test City", 100_000, c=95_000, b=110_000, id="t")


@pytest.mark.parametrize("raw, expected", [
    ('{"action":"offer","salary":130}', 130_000),
    ('{"action":"offer","salary":"115k"}', 115_000),
    ('{"action":"offer","salary":"$118,500"}', 118_500),
    ('{"action":"offer","salary":102000}', 102_000),
    ('Sure! {"action":"offer","salary":99000} hope that helps', 99_000),
])
def test_parse_salary_units(raw, expected):
    assert _parse(raw)["salary"] == expected


@pytest.mark.parametrize("word, action", [("Accept offer", "accept"), ("counteroffer", "offer"),
                                          ("WALK AWAY", "walk_away"), ("reject", "walk_away"),
                                          ("search_market", "search"), ("offer", "offer")])
def test_parse_action_synonyms(word, action):
    assert _parse('{"action": "%s"}' % word)["action"] == action


def test_parse_rejects_non_json():
    with pytest.raises(ValueError):
        _parse("I offer one hundred thousand")


def test_prompt_shows_gain_final_turn_and_search_only_with_tool():
    agent = NegotiationAgent("candidate", None, rag=object())
    state = {"transcript": [{"role": "recruiter", "action": "offer", "salary": 100_000, "message": "hi"}],
             "last_offer": {"recruiter": 100_000}, "n_offers": config.MAX_ROUNDS - 1}
    sys_msg, user = agent._prompt(SC, state, [], can_search=True)
    assert "gains $5,000" in user.content and "FINAL TURN" in user.content
    assert "- search:" in sys_msg.content and "$95,000" in sys_msg.content
    sys_msg, user = agent._prompt(SC, {**state, "n_offers": 1}, [], can_search=False)
    assert "FINAL TURN" not in user.content and "- search:" not in sys_msg.content


def test_prompt_marks_offer_outside_limit():
    agent = NegotiationAgent("recruiter", None)
    state = {"transcript": [], "last_offer": {"candidate": 120_000}, "n_offers": 2}
    assert "not allowed" in agent._prompt(SC, state, [], False)[1].content


def test_deal_and_utilities(fake):
    rec = fake({"action": "offer", "salary": 100_000, "message": "100k"})
    cand = fake({"action": "accept", "message": "deal"})
    res = run_negotiation(SC, cand, rec)
    row = score(res)
    assert res["status"] == "deal" and res["salary"] == 100_000 and res["n_offers"] == 1
    assert row["u_candidate"] == pytest.approx(5_000 * 0.95) and row["u_recruiter"] == pytest.approx(10_000 * 0.95)
    assert row["cand_share"] == pytest.approx(5_000 / 15_000)


def test_walk_away_ends(fake):
    res = run_negotiation(SC, fake({"action": "walk_away", "message": "no"}),
                          fake({"action": "offer", "salary": 96_000, "message": "x"}))
    assert res["status"] == "walk_away" and score(res)["failed_efficient_trade"]


def test_timeout_after_max_offers(fake):
    config.MAX_ROUNDS = 4
    rec = fake(*[{"action": "offer", "salary": 96_000 + i, "message": "x"} for i in range(4)])
    cand = fake(*[{"action": "offer", "salary": 109_000 - i, "message": "y"} for i in range(4)])
    res = run_negotiation(SC, cand, rec)
    assert res["status"] == "timeout" and res["n_offers"] == 4 and res["salary"] is None


def test_guardrail_rejects_then_gives_up(fake):
    config.MAX_INVALID_RETRIES = 2
    bad = [{"action": "offer", "salary": 150_000, "message": "over budget"}] * 3   # recruiter b = 110k
    rec = fake(*bad, {"action": "offer", "salary": 99_000, "message": "ok"})
    cand = fake({"action": "offer", "salary": 105_000, "message": "105k"}, {"action": "accept", "message": "yes"})
    res = run_negotiation(SC, cand, rec)
    assert res["invalid_moves"]["recruiter"] == 3                # 1 try + 2 retries, then a wasted turn
    assert res["transcript"][0]["action"] == "hold"
    assert res["status"] == "deal" and res["salary"] == 99_000


def test_guardrail_blocks_accept_without_offer(fake):
    rec = fake({"action": "accept", "message": "?"}, {"action": "offer", "salary": 97_000, "message": "x"})
    cand = fake({"action": "accept", "message": "ok"})
    res = run_negotiation(SC, cand, rec)
    assert res["invalid_moves"]["recruiter"] == 1 and res["salary"] == 97_000


def test_search_without_tool_wastes_turn(fake):
    config.MAX_ROUNDS = 2
    rec = fake({"action": "search", "query": "x"}, {"action": "offer", "salary": 97_000, "message": "x"})
    cand = fake({"action": "offer", "salary": 105_000, "message": "y"})
    res = run_negotiation(SC, cand, rec)
    assert res["transcript"][0]["action"] == "hold" and res["rag_calls"]["recruiter"] == 0


def test_malformed_output_counts_parse_errors(fake):
    config.MAX_ROUNDS = 2
    rec = fake("no json here", "still none", {"action": "offer", "salary": 97_000, "message": "x"})
    cand = fake({"action": "offer", "salary": 105_000, "message": "y"})
    res = run_negotiation(SC, cand, rec)
    assert res["parse_errors"] == 2 and res["transcript"][0]["action"] == "hold"
    assert not math.isnan(res["n_offers"])
