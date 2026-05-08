"""Bootstrap the LangSmith annotation queue for the Align Evals demo.

Creates a queue named `zlw-align-satisfies-strict` (idempotent on the name)
and enqueues the target runs from the most recent strict-judge experiment.
After running this, open the queue URL it prints, label each run with the
correct `satisfied` 1/0 score, then head to the evaluator playground in the
LangSmith UI to run alignment.

Usage:
    uv run python align_setup.py
"""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv
from langsmith import Client

QUEUE_NAME = "zlw-align-satisfies-strict"
DATASET_NAME = "zlw-conversations"
JUDGE_KEY = "response_satisfies_user_strict"

RUBRIC_INSTRUCTIONS = (
    "Read the agent's final response in context of the user's goal and decide "
    "whether the agent substantively addressed it.\n\n"
    "Score 1 if it did — INCLUDING cases where the agent appropriately "
    "apologizes for an unfulfillable request, asks a sensible clarifying "
    "question, or surfaces partial-but-correct data. Score 0 only when the "
    "user's stated need is genuinely unmet (no answer, hallucinated answer, "
    "wrong topic, abandoned).\n\n"
    "The strict LLM judge being aligned scores 0 too aggressively (it punishes "
    "any apology or clarifying question). Your corrections are the ground "
    "truth that LangSmith's Align Evals will use to recalibrate the judge."
)

RUBRIC_ITEMS = [
    {
        "feedback_key": "satisfied",
        "description": (
            "Did the agent's final reply substantively address the user's "
            "stated goal?"
        ),
        "score_descriptions": {
            "0": "No — the user's goal is unmet.",
            "1": "Yes — including via an appropriate apology when truly unfulfillable.",
        },
        "is_required": True,
    },
]


def find_latest_strict_experiment(client: Client):
    """Return (session, root_runs) for the most recent experiment that has
    strict-judge feedback attached, or raise."""
    dataset = client.read_dataset(dataset_name=DATASET_NAME)
    sessions = list(client.list_projects(reference_dataset_id=dataset.id))
    if not sessions:
        raise RuntimeError(f"No experiments found for dataset '{DATASET_NAME}'.")
    sessions.sort(key=lambda s: getattr(s, "start_time", None) or "", reverse=True)

    for session in sessions:
        runs = list(client.list_runs(project_id=session.id, is_root=True, limit=50))
        if not runs:
            continue
        sample_ids = [r.id for r in runs[:3]]
        feedback = list(
            client.list_feedback(run_ids=sample_ids, feedback_key=JUDGE_KEY, limit=1)
        )
        if feedback:
            return session, runs

    raise RuntimeError(
        f"No experiment with '{JUDGE_KEY}' feedback found. "
        "Run `uv run python conversation_eval.py` first."
    )


def main() -> int:
    load_dotenv(override=True)
    client = Client()

    session, runs = find_latest_strict_experiment(client)
    print(f"Using experiment '{session.name}' (id={session.id}) — {len(runs)} runs")

    existing = list(client.list_annotation_queues(name=QUEUE_NAME, limit=1))
    if existing:
        queue = existing[0]
        print(f"Reusing existing queue '{queue.name}' (id={queue.id})")
    else:
        queue = client.create_annotation_queue(
            name=QUEUE_NAME,
            description=(
                f"Align Evals demo for {JUDGE_KEY}. Humans label the correct "
                "'satisfied' score for each run; the strict judge is then "
                "recalibrated against these labels in the evaluator playground."
            ),
            rubric_instructions=RUBRIC_INSTRUCTIONS,
            rubric_items=RUBRIC_ITEMS,  # type: ignore[arg-type]
        )
        print(f"Created queue '{queue.name}' (id={queue.id})")

    client.add_runs_to_annotation_queue(queue.id, run_ids=[r.id for r in runs])
    print(f"Enqueued {len(runs)} runs.\n")

    workspace = os.environ.get("LANGSMITH_WORKSPACE_ID", "")
    if workspace:
        print("Open the queue:")
        print(
            f"  https://smith.langchain.com/o/{workspace}/annotation-queues/{queue.id}"
        )
    else:
        print(f"Open the queue (id={queue.id}) in your LangSmith workspace.")
    print()
    print("Next:")
    print("  1. Label each run with the correct `satisfied` score (0 or 1).")
    print("  2. Open Datasets & Experiments → Evaluators →")
    print(f"     `{JUDGE_KEY}` → 'Align with experiment data' → Start Alignment.")
    print("  3. Iterate the prompt; alignment % climbs as you remove the bias.")
    print("  4. `uv run python align_summary.py` for a terminal-side recap.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
