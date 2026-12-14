"""OpenCode Go model factory.

The factory-injection shape follows the AIML LangGraph examples; ChatOpenAI is
used here as an OpenAI-compatible adapter for OpenCode Go, not copied from AIML.
"""

from langchain_openai import ChatOpenAI

from config import get_api_key, get_model_name, settings


def create_model(model: str, session_id: str, timeout: int) -> ChatOpenAI:
    """Create one OpenCode Go chat model for a stable harness session."""
    return ChatOpenAI(
        model=model,
        api_key=get_api_key(),
        base_url=settings.base_url,
        temperature=0,
        timeout=timeout,
        max_retries=0,
        default_headers={
            "x-opencode-session": session_id,
            "User-Agent": "my-coding-harness/1.0",
        },
    )


def create_models(session_id: str) -> dict[str, ChatOpenAI]:
    """Create the four role-specific models using the configured timeouts."""
    optimizer_timeout, brain_timeout, builder_timeout, tester_timeout = (
        settings.request_timeouts
    )

    return {
        "optimizer": create_model(
            get_model_name("optimizer"), session_id, optimizer_timeout
        ),
        "brain": create_model(get_model_name("brain"), session_id, brain_timeout),
        "builder": create_model(
            get_model_name("builder"), session_id, builder_timeout
        ),
        "tester": create_model(
            get_model_name("tester"), session_id, tester_timeout
        ),
    }
