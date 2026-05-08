"""Real-estate chatbot built with LangChain v1 `create_agent`.

The chatbot is a thin wrapper that:

  - exposes `agent.invoke({"messages": [...]})` for offline replay
    (used by the conversation evaluation, where we want full message history
    including tool calls/messages),
  - exposes `chat(messages, thread_id=...)` for traced multi-turn use
    (used by the load generator). The `thread_id` is attached to the *root*
    run's metadata so all turns of a conversation cluster correctly in
    LangSmith's Threads tab. The chat() function only surfaces user and
    assistant turns in its inputs/outputs (as plain `{"role", "content"}`
    dicts) so the Threads UI can render each turn cleanly; the agent's
    internal tool calls are still visible as nested runs in the trace view.
"""

from __future__ import annotations

from typing import Any, cast

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

from tools import ALL_TOOLS

load_dotenv(override=True)

CHATBOT_MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = (
    "You are Zoe, a helpful real-estate concierge. You help users find "
    "listings, look up school ratings, and schedule tours. When a tool "
    "errors, briefly tell the user what went wrong and either retry with "
    "corrected arguments or ask the user for clarification. Keep replies "
    "concise (1-3 sentences) unless the user asks for detail."
)

_model = ChatAnthropic(**{"model": CHATBOT_MODEL, "max_tokens": 1024})  # type: ignore[arg-type]


@wrap_tool_call
def _surface_tool_errors(request, handler):
    """Catch tool exceptions and return them as errored ToolMessages.

    Without this middleware the default LangGraph ToolNode re-raises every
    non-validation exception, which crashes the agent loop. Wrapping the
    handler converts the error into a regular tool message that:
      - LangSmith renders as a red (errored) tool run in the trace, and
      - the agent receives so it can apologize, retry, or move on.
    """
    try:
        return handler(request)
    except Exception as e:  # noqa: BLE001 — we *want* to catch everything from a tool
        return ToolMessage(
            content=f"ERROR: {type(e).__name__}: {e}",
            tool_call_id=request.tool_call["id"],
            name=request.tool_call["name"],
            status="error",
        )


agent = create_agent(
    model=_model,
    tools=ALL_TOOLS,
    system_prompt=SYSTEM_PROMPT,
    middleware=[_surface_tool_errors],
)


def _final_text(ai: AIMessage) -> str:
    """Pull the user-facing text out of an AIMessage (Anthropic returns blocks)."""
    content = ai.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "\n".join(p for p in parts if p)
    return str(content)


@traceable(name="zlw_chatbot_turn", run_type="chain")
def chat(messages: list[dict[str, Any]], thread_id: str | None = None) -> dict:
    """Run one agent turn over the given message history.

    Args:
        messages: Conversation so far as plain dicts ({"role", "content"}).
            Should end on a user turn.
        thread_id: Optional thread identifier. When set, attached to the
            root run's metadata so LangSmith groups all turns into one thread.

    Returns:
        {"messages": <messages + new assistant turn>} — only user/assistant
        turns; intermediate tool calls live in nested child runs in the trace.
    """
    if thread_id is not None:
        run = get_current_run_tree()
        if run is not None:
            run.add_metadata({"thread_id": thread_id})

    config: RunnableConfig = {}
    if thread_id is not None:
        config["metadata"] = {"thread_id": thread_id}

    result = agent.invoke(cast(Any, {"messages": messages}), config=config)
    final_ai = next(
        (
            m
            for m in reversed(result["messages"])
            if isinstance(m, AIMessage) and not (m.tool_calls or [])
        ),
        None,
    )
    assistant_text = _final_text(final_ai) if final_ai is not None else ""
    return {"messages": [*messages, {"role": "assistant", "content": assistant_text}]}
