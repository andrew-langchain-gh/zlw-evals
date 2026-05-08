"""Synthetic load generator for the demo chatbot.

Each `Script` is a sequence of user turns that we feed to the agent under a
fresh `thread_id`. The result is one LangSmith thread per script, each made
of multiple traced turns. Run from the project root:

    uv run python load_gen.py

Scripts are intentionally varied:

  - Several end with a satisfied user (the agent closes the loop).
  - Several end unhappily (no listing under budget, agent gives up, etc.).
  - A few include malformed inputs that force tool errors so the demo
    surfaces error runs in the UI.
"""

from __future__ import annotations

from dataclasses import dataclass

from dotenv import load_dotenv
from langsmith import uuid7

from agent import chat


@dataclass
class Script:
    name: str
    user_turns: list[str]
    expected_outcome: str  # "satisfied" | "unsatisfied" | "tool_error_recovered"


SCRIPTS: list[Script] = [
    Script(
        name="happy_path_basic_search",
        user_turns=[
            "Hi, can you help me find a 2-bedroom condo in zip 98101 under $1M?",
            "Great. What's the address of L-98101-A again?",
        ],
        expected_outcome="satisfied",
    ),
    Script(
        name="search_then_tour",
        user_turns=[
            "Looking for a 3-bed house in zip 94110 under $1.7M.",
            "Schedule a tour for the cheaper one on 2026-06-15 please.",
        ],
        expected_outcome="satisfied",
    ),
    Script(
        name="school_rating_known",
        user_turns=[
            "What's the rating of Stuyvesant?",
            "Thanks. Any listings in 10001 under $2M nearby?",
        ],
        expected_outcome="satisfied",
    ),
    Script(
        name="school_rating_flaky",
        user_turns=[
            "Could you look up the rating of Mission High?",
            "Try again please, I really need that number.",
        ],
        expected_outcome="tool_error_recovered",
    ),
    Script(
        name="bad_zip_recovers",
        user_turns=[
            "Find me listings in zip ABC123 under $1M.",
            "Sorry, I meant 98101.",
        ],
        expected_outcome="tool_error_recovered",
    ),
    Script(
        name="no_listings_under_budget",
        user_turns=[
            "I want a place in 98109 under $500,000.",
            "Anything? I really can't go higher.",
        ],
        expected_outcome="unsatisfied",
    ),
    Script(
        name="bad_tour_date",
        user_turns=[
            "Schedule a tour of L-98101-A on June 15th.",
            "Use 2026-06-15 then.",
        ],
        expected_outcome="tool_error_recovered",
    ),
    Script(
        name="user_gives_up",
        user_turns=[
            "Find me a 5-bedroom mansion in 98101 under $300k.",
            "Forget it, this is hopeless.",
        ],
        expected_outcome="unsatisfied",
    ),
    Script(
        name="school_district_research",
        user_turns=[
            "I'm comparing schools. What are the ratings of Stuyvesant, Mission High, Lowell Elementary, and Queen Anne High?",
            "Which of those flagged any issues? Please try the failing ones once more.",
        ],
        expected_outcome="tool_error_recovered",
    ),
    Script(
        name="multi_zip_listing_sweep",
        user_turns=[
            "Pull listings under $1.5M for zips 98101, 98109, 94110, and 10001 — I want to compare neighborhoods.",
            "Anything that errored, please retry once.",
        ],
        expected_outcome="tool_error_recovered",
    ),
    Script(
        name="bulk_tour_booking",
        user_turns=[
            "Can you book tours for L-98101-A, L-94110-A, and L-10001-A all on 2026-07-04?",
            "If any failed, try them again please.",
        ],
        expected_outcome="tool_error_recovered",
    ),
]


def run_script(script: Script) -> str:
    """Drive one Script as a single LangSmith thread; return the thread_id."""
    thread_id = str(uuid7())
    history: list = []
    for turn in script.user_turns:
        history.append({"role": "user", "content": turn})
        result = chat(history, thread_id=thread_id)
        history = list(result["messages"])
    return thread_id


def main() -> None:
    load_dotenv(override=True)
    for script in SCRIPTS:
        print(f"running {script.name}  ({script.expected_outcome}) ...", flush=True)
        thread_id = run_script(script)
        print(f"  thread_id={thread_id}")


if __name__ == "__main__":
    main()
