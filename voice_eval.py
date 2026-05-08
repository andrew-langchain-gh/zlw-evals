"""Run the voice intent + tonality experiment on LangSmith.

    uv run python voice_eval.py

Requires `voice_dataset.py` to have uploaded the dataset (and
`generate_audio.py` to have produced the WAVs first).
"""

from __future__ import annotations

import sys

from dotenv import load_dotenv
from langsmith.evaluation import evaluate

from evaluators import intent_match, llm_judge_voice, tonality_match
from voice_dataset import DATASET_NAME
from voice_target import CLASSIFIER_MODEL, classify_voice


def main() -> int:
    load_dotenv(override=True)

    results = evaluate(
        classify_voice,
        data=DATASET_NAME,
        evaluators=[intent_match, tonality_match, llm_judge_voice],
        experiment_prefix=f"{CLASSIFIER_MODEL}-voice",
        description=(
            f"{CLASSIFIER_MODEL} classifying TTS-generated voice clips by "
            "caller intent (schedule_tour / ask_pricing / report_issue / "
            "general_inquiry) AND tonality (satisfied / neutral / frustrated / "
            "sarcastic). Includes adversarial sarcastic clips designed to "
            "break text-only classifiers."
        ),
        max_concurrency=3,
    )

    url = getattr(results, "experiment_url", None) or getattr(results, "_results", results)
    print(f"Experiment complete: {url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
