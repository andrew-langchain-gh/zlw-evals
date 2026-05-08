"""Print a terminal-side recap of the Align Evals demo: per-run agreement
between the strict judge's score and the human `satisfied` label.

Usage:
    uv run python align_summary.py

This is a sanity check that mirrors what the LangSmith evaluator playground
already shows. Run it after labeling the annotation queue.
"""

from __future__ import annotations

import sys

from dotenv import load_dotenv
from langsmith import Client

from align_setup import DATASET_NAME, JUDGE_KEY, find_latest_strict_experiment

HUMAN_KEY = "satisfied"


def main() -> int:
    load_dotenv(override=True)
    client = Client()

    session, runs = find_latest_strict_experiment(client)
    print(f"Experiment: {session.name}")
    print(f"Dataset:    {DATASET_NAME}")
    print(f"Judge:      {JUDGE_KEY}    Human label: {HUMAN_KEY}\n")

    run_ids = [r.id for r in runs]
    judge_fb = {
        f.run_id: f.score
        for f in client.list_feedback(run_ids=run_ids, feedback_key=JUDGE_KEY)
    }
    human_fb = {
        f.run_id: f.score
        for f in client.list_feedback(run_ids=run_ids, feedback_key=HUMAN_KEY)
    }

    if not human_fb:
        print(
            f"No '{HUMAN_KEY}' feedback found yet. Label the runs in the "
            "annotation queue first."
        )
        return 1

    print(f"{'run_id':<38}  {'judge':>5}  {'human':>5}  agree")
    print("-" * 64)
    agree_count = 0
    scored_count = 0
    for r in runs:
        j = judge_fb.get(r.id)
        h = human_fb.get(r.id)
        if h is None:
            mark = "(unlabeled)"
            agree = ""
        else:
            scored_count += 1
            agree = "yes" if j == h else "no"
            if j == h:
                agree_count += 1
            mark = ""
        j_str = "-" if j is None else str(int(j))
        h_str = "-" if h is None else str(int(h))
        print(f"{str(r.id):<38}  {j_str:>5}  {h_str:>5}  {agree} {mark}")

    print()
    if scored_count:
        pct = 100 * agree_count / scored_count
        print(
            f"Alignment: {agree_count}/{scored_count} = {pct:.0f}% "
            f"(target after iteration: 85%+)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
