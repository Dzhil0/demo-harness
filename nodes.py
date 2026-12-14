"""Role nodes for the four-agent harness."""

import json
import uuid
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from config import settings
from prompts import (
    BRAIN_PLAN_PROMPT,
    BRAIN_REVIEW_PROMPT,
    BRAIN_SELECT_FILES_PROMPT,
    BUILDER_PROMPT,
    OPTIMIZER_PROMPT,
    TESTER_PROMPT,
)
from state import State
from tools import list_project_files, read_project_file, run_tests, safe_path_for_project, PROJECT_ROOT


def _response_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text", part)) if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content)


def _parse_json(response: Any) -> dict[str, Any]:
    text = _response_text(response).strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[:-3]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"Model did not return a JSON object: {text[:500]}")
    value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object from the model")
    return value


def _usage(response: Any) -> tuple[int, bool]:
    metadata = getattr(response, "usage_metadata", None)
    if not isinstance(metadata, dict):
        return 0, False
    total = metadata.get("total_tokens")
    if isinstance(total, bool) or not isinstance(total, int) or total < 0:
        return 0, False
    return total, True


def _ledger_entry(state: State, kind: str, content: str, status: str = "recorded") -> dict:
    return {
        "entry_id": str(uuid.uuid4()),
        "session_id": state.get("session_id", ""),
        "attempt_id": state.get("attempt_id", ""),
        "kind": kind,
        "content": content,
        "status": status,
        "related_entry_ids": [],
    }


def optimizer_node(state: State, model) -> dict:
    response = model.invoke(
        [
            SystemMessage(content=OPTIMIZER_PROMPT),
            HumanMessage(content=state["user_request"]),
        ]
    )
    tokens, known = _usage(response)
    optimized = _response_text(response).strip()
    return {
        "optimized_request": optimized,
        "tokens_used": tokens,
        "usage_known": state.get("usage_known", True) and known,
        "context_ledger": [
            _ledger_entry(state, "request_optimized", optimized)
        ],
    }


def _select_files(model, state: State, tree: list[str]) -> tuple[list[str], Any]:
    selection = model.invoke(
        [
            SystemMessage(content=BRAIN_SELECT_FILES_PROMPT),
            HumanMessage(
                content=(
                    f"Optimized request:\n{state['optimized_request']}\n\n"
                    f"Existing project context:\n{state.get('project_context', '')}\n\n"
                    f"Project tree:\n" + "\n".join(tree)
                )
            ),
        ]
    )
    data = _parse_json(selection)
    selected = data.get("files_to_read", [])
    if not isinstance(selected, list):
        raise ValueError("Brain's files_to_read must be a list")
    allowed = set(tree)
    files = [path for path in selected if isinstance(path, str) and path in allowed]
    return files, selection


def brain_node(state: State, model) -> dict:
    """Plan on first pass; evaluate Tester evidence on subsequent passes."""
    if state.get("phase") == "review":
        response = model.invoke(
            [
                SystemMessage(content=BRAIN_REVIEW_PROMPT),
                HumanMessage(
                    content=(
                        f"Optimized request:\n{state.get('optimized_request', '')}\n\n"
                        f"Approved plan:\n{state.get('execution_plan', '')}\n\n"
                        f"Acceptance criteria:\n{state.get('acceptance_criteria', [])}\n\n"
                        f"Files changed by successful write operations:\n{state.get('files_changed', [])}\n\n"
                        f"Builder report:\n{state.get('builder_output', '')}\n\n"
                        f"Tester report:\n{state.get('tester_result', '')}\n\n"
                        f"Test exit code:\n{state.get('tests_exit_code')}\n\n"
                        f"Repair attempts so far: {state.get('repair_attempts', 0)}"
                    )
                ),
            ]
        )
        data = _parse_json(response)
        tokens, known = _usage(response)
        decision = data.get("decision", "repair")
        if decision not in {"complete", "repair"}:
            decision = "repair"

        if decision == "complete":
            return {
                "decision": "complete",
                "phase": "done",
                "run_status": "completed",
                "tokens_used": tokens,
                "usage_known": state.get("usage_known", True) and known,
                "context_ledger": [
                    _ledger_entry(state, "brain_review", str(data.get("reason", "Complete")))
                ],
            }

        attempts = state.get("repair_attempts", 0)
        if attempts >= settings.max_repair_attempts:
            return {
                "decision": "max_repairs_reached",
                "phase": "done",
                "run_status": "incomplete",
                "stop_reason": "max_repair_attempts",
                "tokens_used": tokens,
                "usage_known": state.get("usage_known", True) and known,
                "context_ledger": [
                    _ledger_entry(state, "repair_limit", "Maximum repair attempts reached", "stopped")
                ],
            }

        requires_reapproval = bool(data.get("requires_reapproval", False))
        updated_plan = str(data.get("updated_execution_plan") or state.get("execution_plan", ""))
        updated_files = data.get("updated_files_to_change", state.get("files_to_change", []))
        if not isinstance(updated_files, list):
            updated_files = state.get("files_to_change", [])
        new_attempt_id = str(uuid.uuid4())
        update = {
            "decision": "repair",
            "phase": "building",
            "repair_feedback": str(data.get("repair_feedback", "")),
            "execution_plan": updated_plan,
            "files_to_change": [str(path) for path in updated_files],
            "repair_attempts": attempts + 1,
            "attempt_id": new_attempt_id,
            "builder_messages": [],
            "tool_call_signatures": [],
            "builder_output": "",
            "files_changed": list(state.get("files_changed", [])),
            "requires_reapproval": requires_reapproval,
            "approval_status": "pending" if requires_reapproval else "approved",
            "plan_summary": str(data.get("reason", "Updated plan requires approval")),
            "tokens_used": tokens,
            "usage_known": state.get("usage_known", True) and known,
            "context_ledger": [
                _ledger_entry(
                    {**state, "attempt_id": new_attempt_id},
                    "repair_plan",
                    str(data.get("reason", "Repair required")),
                    "pending_approval" if requires_reapproval else "approved",
                )
            ],
        }
        if requires_reapproval:
            update["plan_id"] = str(uuid.uuid4())
        return update

    # Initial planning and project discovery. The tree is cheap; file contents
    # are read only after Brain selects paths that matter to this task.
    tree = state.get("project_tree") or list_project_files()
    files_to_read, selection_response = _select_files(model, state, tree)
    file_contents: dict[str, str] = {}
    for path in files_to_read:
        try:
            file_contents[path] = read_project_file(path)
        except (OSError, ValueError, PermissionError) as exc:
            file_contents[path] = f"[Could not read file: {exc}]"

    response = model.invoke(
        [
            SystemMessage(content=BRAIN_PLAN_PROMPT),
            HumanMessage(
                content=(
                    f"Optimized request:\n{state['optimized_request']}\n\n"
                    f"Existing project context:\n{state.get('project_context', '')}\n\n"
                    f"Project tree:\n" + "\n".join(tree) + "\n\n"
                    f"Selected file contents:\n{json.dumps(file_contents, ensure_ascii=False, indent=2)}"
                )
            ),
        ]
    )
    data = _parse_json(response)
    selected_change_files = data.get("files_to_change", [])
    criteria = data.get("acceptance_criteria", [])
    if not isinstance(selected_change_files, list) or not isinstance(criteria, list):
        raise ValueError("Brain must return lists for files_to_change and acceptance_criteria")

    first_tokens, first_known = _usage(selection_response)
    second_tokens, second_known = _usage(response)
    return {
        "project_context": str(data.get("project_context", "")),
        "project_tree": tree,
        "files_to_read": files_to_read,
        "files_to_change": [str(path) for path in selected_change_files],
        "acceptance_criteria": [str(item) for item in criteria],
        "execution_plan": str(data.get("execution_plan", "")),
        "plan_summary": str(data.get("plan_summary", "")),
        "plan_id": str(uuid.uuid4()),
        "approval_status": "pending",
        "requires_reapproval": False,
        "phase": "building",
        "decision": "plan_ready",
        "tokens_used": first_tokens + second_tokens,
        "usage_known": state.get("usage_known", True) and first_known and second_known,
        "context_ledger": [
            _ledger_entry(state, "project_context_updated", str(data.get("project_context", ""))),
            _ledger_entry(state, "plan_created", str(data.get("plan_summary", "")), "pending_approval"),
        ],
    }


def builder_node(state: State, model, tools: list) -> dict:
    messages = list(state.get("builder_messages", []))
    if not messages:
        messages = [
            SystemMessage(content=BUILDER_PROMPT),
            HumanMessage(
                content=(
                    f"Project context:\n{state.get('project_context', '')}\n\n"
                    f"Approved execution plan:\n{state.get('execution_plan', '')}\n\n"
                    f"Files Brain expects to change:\n{state.get('files_to_change', [])}\n\n"
                    f"Acceptance criteria:\n{state.get('acceptance_criteria', [])}\n\n"
                    f"Repair feedback:\n{state.get('repair_feedback', '')}"
                )
            ),
        ]

    response = model.bind_tools(tools).invoke(messages)
    messages.append(response)
    tokens, known = _usage(response)
    update = {
        "builder_messages": messages,
        "tokens_used": tokens,
        "usage_known": state.get("usage_known", True) and known,
    }
    if not getattr(response, "tool_calls", None):
        update["builder_output"] = _response_text(response)
        update["context_ledger"] = [
            _ledger_entry(state, "builder_report", _response_text(response))
        ]
    return update


def builder_tools_node(state: State, tools: list) -> dict:
    messages = list(state.get("builder_messages", []))
    last_message = messages[-1]
    tool_map = {tool.name: tool for tool in tools}
    tool_messages: list[ToolMessage] = []
    f_to_change = state.get("files_to_change")
    changed = list(state.get("files_changed", []))
    signatures = list(state.get("tool_call_signatures", []))
    wrote_file = False

    for call in getattr(last_message, "tool_calls", []):
        name = call.get("name", "")
        arguments = call.get("args", {})
        signature = json.dumps({"name": name, "args": arguments}, sort_keys=True)
        if signature not in signatures:
            signatures.append(signature)
        tool = tool_map.get(name)
        if tool is None:
            result: Any = f"Unknown tool: {name}"
        else:
            try:
                if name == "write_file":
                    requested_path = arguments.get("path")

                    if not isinstance(requested_path, str):
                        raise  PermissionError("Invalid filepath")
                    approved_paths = {safe_path_for_project(path).relative_to(PROJECT_ROOT).as_posix().casefold()
                                      for path in (f_to_change or [])
                                      if isinstance(path, str)}
                    norm_path = safe_path_for_project(requested_path).relative_to(PROJECT_ROOT).as_posix().casefold()

                    if norm_path not in approved_paths:
                        raise PermissionError("File is not inda approved list")
                result = tool.invoke(arguments)
                if isinstance(result, dict) and result.get("status") == "written":
                    path = result.get("path")

                    if path:
                        norm_written_path = safe_path_for_project(path).relative_to(PROJECT_ROOT).as_posix().casefold()
                        if norm_written_path not in {safe_path_for_project(p).relative_to(PROJECT_ROOT).as_posix().casefold() for p in changed}:
                            changed.append(path)
                    wrote_file = True
            except Exception as exc:  # tool failures are returned to Builder as data
                result = f"Tool error ({type(exc).__name__}): {exc}"

        content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
        tool_messages.append(
            ToolMessage(content=content, tool_call_id=call["id"], name=name)
        )

    messages.extend(tool_messages)
    return {
        "builder_messages": messages,
        "files_changed": changed,
        "tool_call_signatures": signatures,
        "project_tree": list_project_files() if wrote_file else state.get("project_tree", []),
        "context_ledger": [
            _ledger_entry(state, "builder_tools_executed", ", ".join(changed))
        ],
    }


def tester_node(state: State, model) -> dict:
    """Run tests unconditionally, then let Tester interpret the real result."""
    test_run = run_tests()
    exit_code = test_run["exit_code"]
    output = str(test_run["output"])

    response = model.invoke(
        [
            SystemMessage(content=TESTER_PROMPT),
            HumanMessage(
                content=(
                    f"Acceptance criteria:\n{state.get('acceptance_criteria', [])}\n\n"
                    f"Files changed:\n{state.get('files_changed', [])}\n\n"
                    f"Test command: dotnet test --nologo\n"
                    f"Actual exit code: {exit_code}\n\n"
                    f"Actual test output (truncated by the harness):\n{output}"
                )
            ),
        ]
    )
    tokens, known = _usage(response)
    assessment = _response_text(response)
    if exit_code is None:
        enforced_status = "NOT RUN"
    elif exit_code != 0:
        enforced_status = "FAIL"
    else:
        upper_assessment = assessment.upper()
        if "STATUS: FAIL" in upper_assessment:
            enforced_status = "FAIL"
        elif "STATUS: PASS" in upper_assessment:
            enforced_status = "PASS"
        else:
            enforced_status = "NOT VERIFIED"

    tester_result = (
        f"Harness-enforced status: {enforced_status}\n"
        f"Test exit code: {exit_code}\n"
        f"Tester assessment:\n{assessment}\n\n"
        f"Test output:\n{output}"
    )
    return {
        "tester_result": tester_result,
        "tests_exit_code": exit_code,
        "phase": "review",
        "tokens_used": tokens,
        "usage_known": state.get("usage_known", True) and known,
        "context_ledger": [
            _ledger_entry(state, "test_run", f"exit_code={exit_code}; status={enforced_status}")
        ],
    }


def approval_node(state: State) -> dict:
    """Pause the graph until the user approves or rejects the current plan."""
    from langgraph.types import interrupt

    approved = interrupt(
        {
            "kind": "plan_approval",
            "plan_id": state.get("plan_id", ""),
            "plan_summary": state.get("plan_summary", ""),
            "execution_plan": state.get("execution_plan", ""),
            "files_to_change": state.get("files_to_change", []),
        }
    )
    return {
        "approval_status": "approved" if approved else "rejected",
        "run_status": "running" if approved else "rejected",
        "context_ledger": [
            _ledger_entry(
                state,
                "plan_approval",
                "approved" if approved else "rejected",
                "approved" if approved else "rejected",
            )
        ],
    }


def stop_node(state: State) -> dict:
    if state.get("stop_reason"):
        reason = state["stop_reason"]
    elif not state.get("usage_known", True):
        reason = "model_usage_unavailable"
    elif state.get("tokens_used", 0) >= settings.token_budget:
        reason = "token_budget_reached"
    elif state.get("remaining_steps", 10_000) < 4:
        reason = "step_limit"
    else:
        messages = state.get("builder_messages", [])
        calls = getattr(messages[-1], "tool_calls", []) if messages else []
        seen = set(state.get("tool_call_signatures", []))
        signatures = [
            json.dumps(
                {"name": call.get("name", ""), "args": call.get("args", {})},
                sort_keys=True,
            )
            for call in calls
        ]
        if any(signature in seen for signature in signatures) or len(signatures) != len(set(signatures)):
            reason = "repeated_tool_call"
        else:
            reason = "execution_stopped"
    return {"run_status": "incomplete", "stop_reason": reason}
