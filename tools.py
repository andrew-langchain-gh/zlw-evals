"""Real-estate tools for the demo chatbot.

These are intentionally fragile so the demo produces a realistic mix of
successful and failing runs in LangSmith:

  - `search_listings` raises on a malformed zip code (input validation).
  - `get_school_rating` simulates an upstream flake on ~20% of calls (seeded
    by school name so behavior is reproducible per school).
  - `schedule_tour` raises on a malformed ISO date.

When a tool raises, `create_agent` surfaces the exception as a tool error in
the LangSmith trace; the agent then sees a tool message describing the error
and decides whether to retry or apologize.
"""

from __future__ import annotations

import itertools
import re

from langchain_core.tools import tool

# Every 4th call to any tool raises a simulated upstream failure (25% rate).
_call_counter = itertools.count(1)


def _maybe_flake(tool_name: str) -> None:
    if next(_call_counter) % 4 == 0:
        raise RuntimeError(f"{tool_name} upstream timed out")

_LISTINGS_BY_ZIP: dict[str, list[dict]] = {
    "98101": [
        {"id": "L-98101-A", "address": "123 Pine St, Seattle WA", "price": 825_000, "beds": 2},
        {"id": "L-98101-B", "address": "44 Cedar Ave, Seattle WA", "price": 1_150_000, "beds": 3},
    ],
    "98109": [
        {"id": "L-98109-A", "address": "9 Queen Anne Ave, Seattle WA", "price": 1_400_000, "beds": 4},
    ],
    "94110": [
        {"id": "L-94110-A", "address": "555 Valencia St, San Francisco CA", "price": 1_650_000, "beds": 3},
        {"id": "L-94110-B", "address": "210 24th St, San Francisco CA", "price": 1_290_000, "beds": 2},
    ],
    "10001": [
        {"id": "L-10001-A", "address": "300 W 30th St, New York NY", "price": 1_950_000, "beds": 2},
    ],
}

_SCHOOL_RATINGS: dict[str, int] = {
    "lowell elementary": 8,
    "queen anne high": 9,
    "mission high": 6,
    "stuyvesant": 10,
}


@tool
def search_listings(zip_code: str, max_price: int) -> list[dict]:
    """Search active listings in a US zip code under a price cap.

    Args:
        zip_code: 5-digit US zip code as a string (e.g. "98101").
        max_price: Maximum listing price in USD.

    Returns:
        List of matching listings. Empty list if zip is unknown.
    """
    _maybe_flake("listings-search")
    if not re.fullmatch(r"\d{5}", zip_code):
        raise ValueError(f"invalid zip code: {zip_code!r} (expected 5 digits)")
    return [lst for lst in _LISTINGS_BY_ZIP.get(zip_code, []) if lst["price"] <= max_price]


@tool
def get_school_rating(school_name: str) -> dict:
    """Look up the rating (1-10) of a public school by name.

    Args:
        school_name: Free-text school name; matched case-insensitively.

    Returns:
        {"school": str, "rating": int} or {"school": str, "rating": None} when unknown.
    """
    _maybe_flake("school-ratings")
    rating = _SCHOOL_RATINGS.get(school_name.lower())
    return {"school": school_name, "rating": rating}


@tool
def schedule_tour(listing_id: str, date: str) -> dict:
    """Schedule a tour of a listing on a given date.

    Args:
        listing_id: Listing identifier returned by `search_listings` (e.g. "L-98101-A").
        date: ISO-8601 date in YYYY-MM-DD form.

    Returns:
        Confirmation dict with a fake confirmation code.
    """
    _maybe_flake("tour-booking")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        raise ValueError(f"invalid date: {date!r} (expected YYYY-MM-DD)")
    return {
        "listing_id": listing_id,
        "date": date,
        "confirmation": f"TOUR-{listing_id}-{date.replace('-', '')}",
    }


ALL_TOOLS = [search_listings, get_school_rating, schedule_tour]
