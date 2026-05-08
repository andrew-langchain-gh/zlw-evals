"""Upload the multi-turn conversation dataset to LangSmith.

Run after the chatbot is wired:

    uv run python conversation_dataset.py

Each example carries:
  - inputs.messages       : the conversation history (ending on a user turn)
  - outputs.expected_tools: ordered subsequence of tool names the agent should call
  - outputs.user_goal     : free-text summary used by the LLM-as-judge
  - metadata.name         : human-readable example name
"""

from __future__ import annotations

import sys
import uuid

from dotenv import load_dotenv
from langsmith import Client

from conversations import CONVERSATIONS

DATASET_NAME = "zlw-conversations"


def main() -> int:
    load_dotenv(override=True)
    client = Client()

    if client.has_dataset(dataset_name=DATASET_NAME):
        existing = client.read_dataset(dataset_name=DATASET_NAME)
        print(
            f"Dataset '{DATASET_NAME}' already exists (id={existing.id}). "
            "Delete it in the LangSmith UI to reupload."
        )
        return 0

    dataset = client.create_dataset(
        dataset_name=DATASET_NAME,
        description=(
            "Multi-turn real-estate chatbot conversations. Each example is "
            "a conversation history ending on a user turn; the target replays "
            "it through the agent and produces a fresh final assistant turn. "
            "Mix of satisfiable, unsatisfiable, and tool-error-prone cases."
        ),
    )

    examples = [
        {
            "id": uuid.uuid4(),
            "inputs": {"messages": ex.messages},
            "outputs": {
                "expected_tools": ex.expected_tools,
                "user_goal": ex.user_goal,
            },
            "metadata": {"name": ex.name},
        }
        for ex in CONVERSATIONS
    ]
    client.create_examples(dataset_id=dataset.id, examples=examples)
    print(
        f"Created dataset '{dataset.name}' (id={dataset.id}) "
        f"with {len(examples)} examples."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
