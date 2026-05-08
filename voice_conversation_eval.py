"""Run the conversation-level voice experiment on LangSmith.

    uv run python voice_conversation_eval.py

Requires `voice_conversation_dataset.py` to have uploaded the dataset (and
`generate_conversation_audio.py` to have produced the WAVs first).

The same evaluator code (`conversation_quality`, in `evaluators.py`) is the
shape you would deploy as a LangSmith *online* evaluator against a
production project of voice traces — listen to the whole conversation,
return scores. Running it here in offline mode is the canonical way to
develop and validate that judge before turning it on in production.
"""

from __future__ import annotations

import sys

from dotenv import load_dotenv
from langsmith.evaluation import evaluate

from evaluators import conversation_quality, outcome_matches_expected
from voice_conversation_dataset import DATASET_NAME
from voice_conversation_target import CLASSIFIER_MODEL, classify_conversation


def main() -> int:
    load_dotenv(override=True)

    results = evaluate(
        classify_conversation,
        data=DATASET_NAME,
        evaluators=[outcome_matches_expected, conversation_quality],
        experiment_prefix=f"{CLASSIFIER_MODEL}-convo",
        description=(
            f"{CLASSIFIER_MODEL} listening to whole TTS-rendered customer-agent "
            "phone calls. Predicts an outcome label (satisfied / unsatisfied / "
            "bumpy_recovered) and a multimodal LLM-as-judge re-listens to score "
            "customer satisfaction, agent helpfulness, tone progression, and "
            "escalation. Same evaluator code is the basis for an online "
            "conversation-level evaluator."
        ),
        max_concurrency=2,
    )

    url = getattr(results, "experiment_url", None) or getattr(results, "_results", results)
    print(f"Experiment complete: {url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
