"""LangGraph workflow for Optimizer -> Brain -> approval -> Builder -> Tester."""

import json
from typing import Literal

from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from config import settings
from nodes import (
    approval_node,
    brain_node,
    builder_node,
    builder_tools_node,
    optimizer_node,
    stop_node,
    tester_node,
)
from state import State
from tools import list_files, read_file, write_file


BUILDER_TOOLS: list[BaseTool] = [read_file, list_files, write_file]


def build_graph(models: dict, checkpointer):
    """Build the workflow with injected role models (AIML factory pattern)."""
    builder = StateGraph(State)

    builder.add_node("optimizer", lambda state: optimizer_node(state, models["optimizer"]))
    builder.add_node("brain", lambda state: brain_node(state, models["brain"]))
    builder.add_node("approval", approval_node)
    builder.add_node(
        "builder",
        lambda state: builder_node(state, models["builder"], BUILDER_TOOLS),
    )
    builder.add_node(
        "builder_tools",
        lambda state: builder_tools_node(state, BUILDER_TOOLS),
    )
    builder.add_node("tester", lambda state: tester_node(state, models["tester"]))
    builder.add_node("stop", stop_node)

    def after_optimizer(state: State) -> Literal["brain", "stop"]:
        if not state.get("usage_known", True):
            return "stop"
        if state.get("tokens_used", 0) >= settings.token_budget:
            return "stop"
        return "stop" if state.get("remaining_steps", 10_000) < 2 else "brain"

    def after_brain(state: State) -> Literal["approval", "builder", "stop", "end"]:
        if state.get("phase") == "done":
            return "end"
        if not state.get("usage_known", True):
            return "stop"
        if state.get("tokens_used", 0) >= settings.token_budget:
            return "stop"
        if state.get("remaining_steps", 10_000) < 4:
            return "stop"
        if state.get("decision") == "plan_ready":
            return "approval"
        if state.get("decision") == "repair":
            return "approval" if state.get("requires_reapproval") else "builder"
        return "end"

    def after_approval(state: State) -> Literal["builder", "stop", "end"]:
        if state.get("approval_status") != "approved":
            return "end"
        return "stop" if state.get("remaining_steps", 10_000) < 2 else "builder"

    def after_builder(state: State) -> Literal["builder_tools", "tester", "stop"]:
        messages = state.get("builder_messages", [])
        calls = getattr(messages[-1], "tool_calls", []) if messages else []
        if not calls:
            return "tester"

        seen = set(state.get("tool_call_signatures", []))
        current_signatures = [
            json.dumps(
                {"name": call.get("name", ""), "args": call.get("args", {})},
                sort_keys=True,
            )
            for call in calls
        ]
        repeated = any(signature in seen for signature in current_signatures) or (
            len(current_signatures) != len(set(current_signatures))
        )
        if repeated:
            return "tester" if state.get("files_changed") else "stop"
        if not state.get("usage_known", True):
            return "tester" if state.get("files_changed") else "stop"
        if state.get("tokens_used", 0) >= settings.token_budget:
            return "tester" if state.get("files_changed") else "stop"
        if state.get("remaining_steps", 10_000) < 4:
            return "tester" if state.get("files_changed") else "stop"
        return "builder_tools"

    def after_builder_tools(state: State) -> Literal["builder", "tester"]:
        if (
            state.get("tokens_used", 0) >= settings.token_budget
            or not state.get("usage_known", True)
            or state.get("remaining_steps", 10_000) < 3
        ):
            return "tester"  # mandatory verification after any completed tool round
        return "builder"

    def after_tester(state: State) -> Literal["brain", "stop"]:
        if not state.get("usage_known", True):
            return "stop"
        if state.get("tokens_used", 0) >= settings.token_budget:
            return "stop"
        return "stop" if state.get("remaining_steps", 10_000) < 2 else "brain"

    builder.add_edge(START, "optimizer")
    builder.add_conditional_edges("optimizer", after_optimizer, {"brain": "brain", "stop": "stop"})
    builder.add_conditional_edges(
        "brain",
        after_brain,
        {"approval": "approval", "builder": "builder", "stop": "stop", "end": END},
    )
    builder.add_conditional_edges("approval", after_approval, {"builder": "builder", "stop": "stop", "end": END})
    builder.add_conditional_edges(
        "builder",
        after_builder,
        {"builder_tools": "builder_tools", "tester": "tester", "stop": "stop"},
    )
    builder.add_conditional_edges("builder_tools", after_builder_tools, {"builder": "builder", "tester": "tester"})
    builder.add_conditional_edges("tester", after_tester, {"brain": "brain", "stop": "stop"})
    builder.add_edge("stop", END)

    return builder.compile(checkpointer=checkpointer)
