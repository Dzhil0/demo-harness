import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.managed import RemainingSteps


class ContextEntry(TypedDict, total=False):
    """One append-only entry in the session's decision and execution ledger."""

    entry_id: str
    session_id: str
    attempt_id: str
    kind: str
    content: str
    status: str
    related_entry_ids: list[str]


class State(TypedDict, total=False):
    # Session and project context
    session_id: str
    attempt_id: str
    project_context: str
    project_tree: list[str]
    context_ledger: Annotated[list[ContextEntry], operator.add]

    # User request
    user_request: str
    optimized_request: str
    acceptance_criteria: list[str]

    # Brain's project discovery and plan
    files_to_read: list[str]
    files_to_change: list[str]
    execution_plan: str
    plan_id: str
    plan_summary: str
    approval_status: str
    requires_reapproval: bool

    # Builder's graph-controlled tool cycle
    builder_messages: list[AnyMessage]
    tool_call_signatures: list[str]
    remaining_steps: RemainingSteps
    builder_output: str
    files_changed: list[str]

    # Tester result
    tester_result: str
    tests_exit_code: int | None

    # Brain's decision after testing
    phase: str
    decision: str
    repair_feedback: str
    repair_attempts: int

    # Limits and final status
    tokens_used: Annotated[int, operator.add]
    usage_known: bool
    stop_reason: str
    run_status: str
