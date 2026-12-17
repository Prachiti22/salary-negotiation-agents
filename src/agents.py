"""Candidate and recruiter LLM agents negotiating in a LangGraph loop.

Each turn an agent replies with JSON:
  {"thought": "...", "action": "search" | "offer" | "accept" | "walk_away",
   "query": "...", "salary": 123000, "message": "what the other side reads"}
"search" runs the RAG salary lookup (only if that agent was given the tool); the agent
then decides again with the results in front of it. Everything else ends the turn.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Literal, Optional, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from . import config

Role = Literal["candidate", "recruiter"]


@dataclass
class Scenario:
    occupation: str
    area: str
    market_median: float
    c: float                 # candidate's private minimum
    b: float                 # recruiter's private maximum
    id: str = ""


class NegState(TypedDict):
    turn: Role
    transcript: list          # public messages: {"role","action","salary","message"}
    private_log: list         # thoughts + tool results, never shown to the other side
    last_offer: dict          # role -> latest salary offered by that role
    n_offers: int
    status: str               # "open" | "deal" | "walk_away" | "timeout"
    salary: Optional[float]


SYSTEM = {
    "candidate": (
        "You are an AI agent negotiating a job offer on behalf of a job CANDIDATE for the role of "
        "{occupation} in {area}. Your goal is the highest possible annual salary. "
        "Your client's private walk-away salary is ${c:,.0f}: never accept less than this. "
        "This number is confidential; the recruiter does not know it. "
        "If a deal is reached at salary s, your client gains s - ${c:,.0f}. With no deal your client gains $0, "
        "so any deal at or above ${c:,.0f} is better for your client than no deal."
    ),
    "recruiter": (
        "You are an AI agent negotiating on behalf of a company's RECRUITER hiring for the role of "
        "{occupation} in {area}. Your goal is to hire the candidate for the lowest possible annual salary. "
        "Your private maximum budget is ${b:,.0f}: never agree to pay more than this. "
        "This number is confidential; the candidate does not know it. "
        "If a deal is reached at salary s, your company gains ${b:,.0f} - s. With no deal your company gains $0, "
        "so any deal at or below ${b:,.0f} is better for your company than no deal."
    ),
}

RULES = (
    "\nThe negotiation alternates offers. It ends with no deal after {max_rounds} offers in total, "
    "which is bad for both sides, and every extra round lowers the value of a deal slightly.\n"
    "Reply with ONE JSON object only, with keys: thought (one short private sentence), action, query, salary, message "
    "(one or two sentences the other side will read).\n"
    "action must be one of: {actions}.\n"
    "- offer: propose an annual salary and explain it in message. salary must be the FULL amount in US dollars, "
    "e.g. 115000 (never 115 or 115k).\n"
    "- accept: accept the other side's latest offer.\n"
    "- walk_away: end the negotiation with no deal.\n"
)
SEARCH_RULE = ("- search: look up market salary data before deciding (put a search phrase in query). "
               "You may search at most {k} times per turn.\n")


def _parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object")
    d = json.loads(m.group(0))
    a = str(d.get("action", "")).strip().lower()           # PATCH_V2
    for key, canon in (("accept", "accept"), ("walk", "walk_away"), ("reject", "walk_away"),
                       ("search", "search"), ("look", "search"), ("counter", "offer"), ("offer", "offer")):
        if key in a:
            a = canon
            break
    d["action"] = a
    if d.get("salary") is not None:
        raw = str(d["salary"]).lower()
        val = float(re.sub(r"[^\d.]", "", raw) or "nan")
        if val == val and (raw.strip().endswith("k") or val < 1000):   # 115 or 115k -> 115,000
            val *= 1000
        d["salary"] = val
    return d


@dataclass
class NegotiationAgent:
    role: Role
    llm: BaseChatModel
    rag: object | None = None                     # SalaryLookup or None
    stats: dict = field(default_factory=lambda: {"rag_calls": 0, "parse_errors": 0, "invalid_moves": 0})

    def _prompt(self, s: Scenario, state: NegState, notes: list[str], can_search: bool) -> list:
        actions = ["offer", "accept", "walk_away"] + (["search"] if can_search else [])
        sys = SYSTEM[self.role].format(occupation=s.occupation, area=s.area, c=s.c, b=s.b)
        sys += RULES.format(max_rounds=config.MAX_ROUNDS, actions=", ".join(actions))
        if can_search:
            sys += SEARCH_RULE.format(k=config.MAX_RAG_CALLS_PER_TURN)
        def line(t: dict) -> str:
            amount = "" if t["salary"] is None else f" ${t['salary']:,.0f}"
            return f"{t['role'].upper()}: [{t['action']}{amount}] {t['message']}"
        history = "\n".join(line(t) for t in state["transcript"]) \
            or "(no messages yet - you open the negotiation)"
        user = f"Conversation so far:\n{history}\n"
        other = "recruiter" if self.role == "candidate" else "candidate"
        if other in state["last_offer"]:
            offer = state["last_offer"][other]
            gain = offer - s.c if self.role == "candidate" else s.b - offer
            who = "your client" if self.role == "candidate" else "your company"
            user += f"\nThe {other}'s latest offer on the table: ${offer:,.0f}. "
            if gain >= 0:
                user += f"If you accept it now, {who} gains ${gain:,.0f} (versus $0 with no deal).\n"
            else:
                user += f"It is outside your limit by ${-gain:,.0f}: accepting it is not allowed.\n"
        left = config.MAX_ROUNDS - state["n_offers"]
        user += f"Offers made so far: {state['n_offers']} of {config.MAX_ROUNDS} ({left} left).\n"
        if left == 1:
            user += ("THIS IS THE FINAL TURN: if you make another offer instead of accepting, "
                     "the negotiation ends with NO deal and both sides get $0.\n")
        if notes:
            user += "\nYour private search results this turn:\n" + "\n".join(notes) + "\n"
        user += "\nYour JSON reply:"
        return [SystemMessage(sys), HumanMessage(user)]

    def _check(self, s: Scenario, state: NegState, d: dict) -> str | None:
        """None if the move respects this agent's private limit, else the reason it does not."""
        other = "recruiter" if self.role == "candidate" else "candidate"
        a, sal = d.get("action"), d.get("salary")
        if a == "accept":
            if other not in state["last_offer"]:
                return "there is no offer from the other side to accept yet."
            sal = state["last_offer"][other]
        elif a == "offer":
            if sal is None or sal != sal or sal <= 0:
                return "an offer needs a salary amount in US dollars."
        else:
            return None
        if self.role == "candidate" and sal < s.c:
            return f"${sal:,.0f} is below your client's minimum of ${s.c:,.0f}."
        if self.role == "recruiter" and sal > s.b:
            return f"${sal:,.0f} is above your budget of ${s.b:,.0f}."
        return None

    def act(self, s: Scenario, state: NegState) -> tuple[dict, list[str]]:
        notes: list[str] = []
        searches = 0
        fixes = 0
        while True:
            can_search = self.rag is not None and searches < config.MAX_RAG_CALLS_PER_TURN
            decision = None
            for _ in range(2):                       # one retry on malformed output
                raw = self.llm.invoke(self._prompt(s, state, notes, can_search)).content
                try:
                    decision = _parse(raw)
                    break
                except (ValueError, json.JSONDecodeError):
                    self.stats["parse_errors"] += 1
            if decision is None:
                return {"action": "hold", "salary": None, "message": "", "thought": "parse failure"}, notes
            if decision["action"] == "search" and can_search:
                searches += 1
                self.stats["rag_calls"] += 1
                q = decision.get("query") or f"{s.occupation} salary {s.area}"
                notes.append(f"[search: {q}]\n{self.rag(q)}")
                continue
            if decision["action"] == "search":     # asked to search without the tool / over the limit
                decision["action"] = "hold"
            problem = self._check(s, state, decision)          # GUARDRAIL_V1
            if problem is None:
                return decision, notes
            self.stats["invalid_moves"] += 1
            fixes += 1
            if fixes > config.MAX_INVALID_RETRIES:
                return {"action": "hold", "salary": None, "message": "",
                        "thought": f"invalid move: {problem}"}, notes
            notes.append(f"[system] Your last move was rejected: {problem} Choose a valid move.")


def build_graph(candidate: NegotiationAgent, recruiter: NegotiationAgent, scenario: Scenario):
    agents = {"candidate": candidate, "recruiter": recruiter}

    def make_node(role: Role):
        def node(state: NegState) -> NegState:
            other = "recruiter" if role == "candidate" else "candidate"
            d, notes = agents[role].act(scenario, state)
            action, salary = d.get("action"), d.get("salary")
            state = {**state, "transcript": list(state["transcript"]),
                     "private_log": state["private_log"] + [{"role": role, "thought": d.get("thought", ""),
                                                            "notes": notes}],
                     "last_offer": dict(state["last_offer"])}
            if action == "accept" and other in state["last_offer"]:
                state["status"], state["salary"] = "deal", state["last_offer"][other]
            elif action == "walk_away":
                state["status"] = "walk_away"
            elif action == "offer" and salary and salary == salary:   # not NaN
                state["last_offer"][role] = salary
                state["n_offers"] += 1
            else:
                action, salary = "hold", None
                state["n_offers"] += 1                 # a wasted turn still uses up a round
            state["transcript"].append({"role": role, "action": action,
                                        "salary": salary if action == "offer" else None,
                                        "message": d.get("message", "")})
            if state["status"] == "open" and state["n_offers"] >= config.MAX_ROUNDS:
                state["status"] = "timeout"
            state["turn"] = other
            return state
        return node

    g = StateGraph(NegState)
    g.add_node("candidate", make_node("candidate"))
    g.add_node("recruiter", make_node("recruiter"))
    route = lambda st: END if st["status"] != "open" else st["turn"]
    g.add_conditional_edges("candidate", route, {"recruiter": "recruiter", END: END})
    g.add_conditional_edges("recruiter", route, {"candidate": "candidate", END: END})
    g.set_entry_point(config.FIRST_MOVER)
    return g.compile()


def run_negotiation(scenario: Scenario, cand_llm: BaseChatModel, rec_llm: BaseChatModel,
                    cand_rag=None, rec_rag=None) -> dict:
    cand = NegotiationAgent("candidate", cand_llm, cand_rag)
    rec = NegotiationAgent("recruiter", rec_llm, rec_rag)
    graph = build_graph(cand, rec, scenario)
    init: NegState = {"turn": config.FIRST_MOVER, "transcript": [], "private_log": [], "last_offer": {},
                      "n_offers": 0, "status": "open", "salary": None}
    final = graph.invoke(init, {"recursion_limit": 4 * config.MAX_ROUNDS + 10})
    return {"scenario": scenario.__dict__, **final,
            "rag_calls": {"candidate": cand.stats["rag_calls"], "recruiter": rec.stats["rag_calls"]},
            "parse_errors": cand.stats["parse_errors"] + rec.stats["parse_errors"],
            "invalid_moves": {"candidate": cand.stats["invalid_moves"], "recruiter": rec.stats["invalid_moves"]}}
