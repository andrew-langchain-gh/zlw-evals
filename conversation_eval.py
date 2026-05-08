"""Run the multi-turn conversation experiment on LangSmith.

    uv run python conversation_eval.py

Requires `conversation_dataset.py` to have uploaded the dataset first.
"""

from __future__ import annotations

import sys
from typing import Any, cast

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, ToolMessage
from langsmith.evaluation import evaluate

from agent import CHATBOT_MODEL, agent
from conversation_dataset import DATASET_NAME
from evaluators import (
    no_unhandled_errors,
    response_satisfies_user,
    response_satisfies_user_strict,
    tool_trajectory,
)


def target(inputs: dict) -> dict:
    """Replay the conversation history through the agent and summarize the new turn(s)."""
    history: list[dict] = inputs["messages"]
    result = agent.invoke(cast(Any, {"messages": history}))
    all_messages = result["messages"]
    new_messages = all_messages[len(history):]

    tool_calls: list[str] = []
    tool_errors = 0
    for m in new_messages:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls or []:
                tool_calls.append(tc.get("name", ""))
        elif isinstance(m, ToolMessage) and m.status == "error":
            tool_errors += 1

    final = next(
        (m for m in reversed(new_messages) if isinstance(m, AIMessage) and not (m.tool_calls or [])),
        None,
    )
    response = ""
    if final is not None:
        content = final.content
        response = content if isinstance(content, str) else str(content)

    return {
        "response": response,
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
    }


def main() -> int:
    load_dotenv(override=True)

    results = evaluate(
        target,
        data=DATASET_NAME,
        evaluators=[
            tool_trajectory,
            no_unhandled_errors,
            response_satisfies_user,
            response_satisfies_user_strict,
        ],
        experiment_prefix=f"{CHATBOT_MODEL}-conv",
        description=(
            f"{CHATBOT_MODEL} replaying multi-turn real-estate chats. Scores "
            "tool trajectory, error rate, final-response goal coverage "
            "(balanced + strict variants — strict variant is the Align Evals "
            "demo target)."
        ),
        max_concurrency=3,
    )
    url = getattr(results, "experiment_url", None) or getattr(results, "_results", results)
    print(f"Experiment complete: {url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
