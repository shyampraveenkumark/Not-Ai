from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class GreenVentureState(TypedDict, total=False):
    # ---- input for one turn (supplied by the UI) ----
    user_text: str                 # what the user said or typed this turn
    previous_inputs: dict          # inputs collected in earlier turns
    previous_results: dict         # business / environmental / evidence results from the previous turn
    clarify_rounds: int            # how many times we have already asked clarification questions

    # ---- written by the orchestrator (plan) ----
    inputs: dict                   # all known inputs after merging this turn
    changed_fields: list[str]
    recalc: dict                   # {"business": bool, "environmental": bool, "evidence": bool}
    plan: list[str]
    needs_clarification: bool
    questions: list[str]

    # ---- written by the specialist agents ----
    business: dict
    environmental: dict
    evidence: dict
    innovation: dict
    validation: dict
    combined: dict                 # orchestrator's merge of the three parallel results

    # ---- final output ----
    final_response: str            # Markdown shown to the user
    spoken_summary: str            # short text read aloud
    assumptions: list[str]
    missing_inputs: list[str]
    evidence_list: list[dict]
    results: dict                  # to be passed back as previous_results next turn

    log: Annotated[list[str], operator.add]   # step-by-step trace (appended by every node)

from langgraph.graph import END, START, StateGraph

from agents.agent import business_node
from agents.agent import environmental_node
from agents.agent import evidence_node
from agents.agent import innovation_node
from agents.agent import clarify_node, combine_node, finalize_node, plan_node, route_after_plan
from agents.agent import validation_node



def build_graph():
    builder = StateGraph(GreenVentureState)

    builder.add_node("plan", plan_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("business", business_node)
    builder.add_node("environmental", environmental_node)
    builder.add_node("evidence", evidence_node)
    builder.add_node("combine", combine_node)
    builder.add_node("innovation", innovation_node)
    builder.add_node("validation", validation_node)
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "plan")
    # routing: the function returns "clarify" OR a list of three node names (parallel fan-out)
    builder.add_conditional_edges("plan", route_after_plan, ["clarify", "business", "environmental", "evidence"])
    builder.add_edge("clarify", END)
    # join: "combine" waits until ALL THREE agents have finished
    builder.add_edge(["business", "environmental", "evidence"], "combine")
    builder.add_edge("combine", "innovation")
    builder.add_edge("innovation", "validation")
    builder.add_edge("validation", "finalize")
    builder.add_edge("finalize", END)
    return builder.compile()


graph = build_graph()
