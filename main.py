import uuid
import subprocess

from langgraph.types import Command
from langgraph.checkpoint.postgres import PostgresSaver

from config import settings
from graph import build_graph
from model import create_models
from tools import save_session_log

def main() -> None:
    subprocess.run(
        ["docker", "compose", "up", "-d", "--wait"],
        check=True,
    )
    user_request = input("Enter your coding task: ").strip()
    if not user_request:
        print("No task provided.")
        return

    session_id = str(uuid.uuid4())
    models = create_models(session_id)
    with PostgresSaver.from_conn_string(settings.postgres_uri) as checkpointer:
        checkpointer.setup()
        graph = build_graph(models, checkpointer)
        config = {
            "configurable": {"thread_id": session_id},
            "recursion_limit": settings.max_steps,
        }
        initial_state = {
            "session_id": session_id,
            "attempt_id": str(uuid.uuid4()),
            "user_request": user_request,
            "repair_attempts": 0,
            "tokens_used": 0,
            "usage_known": True,
            "files_changed": [],
            "builder_messages": [],
            "tool_call_signatures": [],
        }

        result = graph.invoke(initial_state, config)
        while result.get("__interrupt__"):
            interrupt_value = result["__interrupt__"][0].value
            print("\nPlan for approval:")
            print(interrupt_value.get("plan_summary", ""))
            print("\nExecution plan:")
            print(interrupt_value.get("execution_plan", ""))
            print("\nFiles to change:")
            for path in interrupt_value.get("files_to_change", []):
                print(f"- {path}")

            answer = input("Approve this plan? [y/N]: ").strip().lower()
            approved = answer in {"y", "yes", "д", "да"}
            result = graph.invoke(Command(resume=approved), config)

        save_session_log(session_id, graph, config)

    print("\nRun status:", result.get("run_status", "finished"))
    if result.get("stop_reason"):
        print("Stop reason:", result["stop_reason"])
    print("\nChanged files:")
    for path in result.get("files_changed", []):
        print(f"- {path}")
    if result.get("tester_result"):
        print("\nTester result:\n", result["tester_result"])
    if result.get("builder_output"):
        print("\nBuilder report:\n", result["builder_output"])
    print("\nTokens used:", result.get("tokens_used", 0))
    




if __name__ == "__main__":
    main()
