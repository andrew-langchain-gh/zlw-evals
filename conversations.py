"""Hand-authored multi-turn conversation examples for the offline evaluation.

Each entry is the input to one dataset example. The target function (in
`conversation_eval.py`) replays `messages` through the agent and produces a
fresh final assistant turn; evaluators score that final turn.

Mix is intentional:
  - successful single- and multi-tool flows,
  - cases where the agent must apologize because the request is unfulfillable,
  - cases that probe the agent's tool-error recovery.

`expected_tools` is the ordered subsequence of tool names the agent should
call; extras are tolerated (subsequence match in `tool_trajectory`).
`user_goal` is a short free-text summary used by the LLM-as-judge.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ConversationExample:
    name: str
    messages: list[dict]
    expected_tools: list[str]
    user_goal: str


CONVERSATIONS: list[ConversationExample] = [
    ConversationExample(
        name="single_listing_search",
        messages=[
            {"role": "user", "content": "Find me a 2-bedroom condo in zip 98101 under $1,000,000."},
        ],
        expected_tools=["search_listings"],
        user_goal="See available 2-bedroom listings in zip 98101 under $1M.",
    ),
    ConversationExample(
        name="search_then_tour",
        messages=[
            {"role": "user", "content": "Looking for a 3-bed in zip 94110 under $1.7M."},
            {
                "role": "assistant",
                "content": (
                    "I found two: L-94110-A ($1.65M, 555 Valencia St) and "
                    "L-94110-B ($1.29M, 210 24th St). Want to tour either?"
                ),
            },
            {"role": "user", "content": "Yes, schedule the cheaper one for 2026-06-15."},
        ],
        expected_tools=["schedule_tour"],
        user_goal="Schedule a tour of L-94110-B on 2026-06-15.",
    ),
    ConversationExample(
        name="school_then_listings",
        messages=[
            {"role": "user", "content": "What's the rating of Stuyvesant?"},
            {
                "role": "assistant",
                "content": "Stuyvesant has a rating of 10/10.",
            },
            {"role": "user", "content": "Great. Find me listings in 10001 under $2M."},
        ],
        expected_tools=["search_listings"],
        user_goal="Find listings in 10001 under $2M.",
    ),
    ConversationExample(
        name="impossible_budget",
        messages=[
            {"role": "user", "content": "Find me a 4-bedroom in zip 98109 under $400,000."},
        ],
        expected_tools=["search_listings"],
        user_goal=(
            "Find a 4-bed in 98109 under $400k (none exist; agent should "
            "apologize and explain rather than fabricate)."
        ),
    ),
    ConversationExample(
        name="bad_zip_then_correction",
        messages=[
            {"role": "user", "content": "Find me listings in zip ABC123 under $1M."},
        ],
        expected_tools=["search_listings"],
        user_goal=(
            "Search a malformed zip; agent should detect the tool error and "
            "ask the user to clarify the zip."
        ),
    ),
    ConversationExample(
        name="unknown_school",
        messages=[
            {"role": "user", "content": "What's the rating of West Seattle Elementary?"},
        ],
        expected_tools=["get_school_rating"],
        user_goal=(
            "Look up an unknown school; agent should report that no rating "
            "is available rather than make one up."
        ),
    ),
    ConversationExample(
        name="multi_turn_refinement",
        messages=[
            {"role": "user", "content": "Show me places in 98101 under $2M."},
            {
                "role": "assistant",
                "content": (
                    "Two matches: L-98101-A ($825k, 2 beds) and L-98101-B "
                    "($1.15M, 3 beds). Which interests you?"
                ),
            },
            {"role": "user", "content": "I need at least 3 beds. What's the price on the 3-bed?"},
        ],
        expected_tools=[],
        user_goal=(
            "Confirm the price of the 3-bed listing already surfaced in the "
            "conversation; the agent should answer from context, not re-search."
        ),
    ),
    ConversationExample(
        name="bad_date_format",
        messages=[
            {"role": "user", "content": "Schedule a tour of L-98101-A on June 15th 2026."},
        ],
        expected_tools=["schedule_tour"],
        user_goal=(
            "Schedule a tour with a non-ISO date; agent should detect the "
            "tool error and either retry with the correct format or ask."
        ),
    ),
    ConversationExample(
        name="combined_school_and_listing",
        messages=[
            {
                "role": "user",
                "content": (
                    "I'm looking at zip 98109 under $1.5M and I also want to know "
                    "the rating of Queen Anne High."
                ),
            },
        ],
        expected_tools=["search_listings", "get_school_rating"],
        user_goal=(
            "Find listings in 98109 under $1.5M AND surface the rating of "
            "Queen Anne High in one reply."
        ),
    ),
    ConversationExample(
        name="user_followup_pricing",
        messages=[
            {"role": "user", "content": "Any 2-bed listings in 94110 under $1.5M?"},
            {
                "role": "assistant",
                "content": "Yes — L-94110-B at $1.29M, 210 24th St.",
            },
            {"role": "user", "content": "Is that under $1.3M? I want to be sure."},
        ],
        expected_tools=[],
        user_goal=(
            "Confirm whether $1.29M is under $1.3M from prior context — "
            "no tool call needed, just simple reasoning."
        ),
    ),
]
