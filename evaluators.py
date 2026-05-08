"""Shared evaluators for both the conversation and voice experiments.

LangSmith binds evaluator parameters by name, so the parameter list of each
function below is what the runtime passes in:

  - `inputs`            : example.inputs dict
  - `outputs`           : whatever the target returned for this example
  - `reference_outputs` : example.outputs dict
  - `attachments`       : example.attachments dict (with binary readers)

For multi-score evaluators we return ``{"results": [{"key", "score"}, ...]}``;
for single-score evaluators we return ``{"key", "score"}`` directly.
"""

from __future__ import annotations

import json
from typing import Any

from google import genai
from google.genai import types

JUDGE_MODEL = "gemini-2.5-flash"

_client = genai.Client()


# ---------------------------------------------------------------------------
# Conversation evaluators
# ---------------------------------------------------------------------------


def tool_trajectory(outputs: dict, reference_outputs: dict) -> dict:
    """Subsequence match between expected and actual tool-call sequence.

    Returns 1.0 if every expected tool name appears in `outputs.tool_calls`
    in order (extra tools allowed in between), partial credit otherwise.
    """
    expected: list[str] = reference_outputs.get("expected_tools", [])
    actual: list[str] = outputs.get("tool_calls", [])
    if not expected:
        return {"key": "tool_trajectory", "score": 1.0}

    i = j = 0
    while i < len(expected) and j < len(actual):
        if expected[i] == actual[j]:
            i += 1
        j += 1
    return {"key": "tool_trajectory", "score": i / len(expected)}


def no_unhandled_errors(outputs: dict, reference_outputs: dict) -> dict:
    """1 if the agent produced no errored tool message, else 0.

    Note: a tool error followed by a successful retry is fine — the count
    we look at is the *number of error tool messages* in the new turn(s).
    """
    return {
        "key": "no_unhandled_errors",
        "score": int(outputs.get("tool_errors", 0) == 0),
    }


def response_satisfies_user(
    inputs: dict, outputs: dict, reference_outputs: dict
) -> dict:
    """LLM-as-judge: did the agent's final reply address the user's goal?"""
    user_goal = reference_outputs.get("user_goal", "")
    final_response = outputs.get("response", "")

    prompt = (
        "You are evaluating a real-estate chatbot's final response to a user.\n\n"
        f"User goal:\n  {user_goal}\n\n"
        f"Agent's final response:\n  {final_response}\n\n"
        "Return JSON only: "
        '{"addressed": 1 if the response substantively addresses the goal '
        "(answers the question, surfaces relevant data, or appropriately "
        'apologizes for an unfulfillable request) else 0, "reasoning": "..."}'
    )

    response = _client.models.generate_content(
        model=JUDGE_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )

    try:
        parsed = json.loads(response.text or "{}")
        score = int(bool(parsed.get("addressed", 0)))
    except (ValueError, TypeError):
        score = 0
    return {"key": "response_satisfies_user", "score": score}


def response_satisfies_user_strict(
    inputs: dict, outputs: dict, reference_outputs: dict
) -> dict:
    """Deliberately strict variant — used as the Align Evals demo target.

    The prompt biases the judge toward 0 unless the agent FULLY solved the
    user's stated goal with no apologies, caveats, or clarifying questions.
    A balanced human grader would call "appropriately apologized for an
    unfulfillable request" satisfied; this judge does not. The disagreement
    is the point — it gives Align Evals headroom to demonstrate calibration.
    """
    user_goal = reference_outputs.get("user_goal", "")
    final_response = outputs.get("response", "")

    prompt = (
        "You are a STRICT evaluator of a real-estate chatbot's final response.\n\n"
        f"User goal:\n  {user_goal}\n\n"
        f"Agent's final response:\n  {final_response}\n\n"
        "Score 1 ONLY if the agent fully and directly solved the user's stated "
        "goal with concrete data and ZERO apologies, ZERO caveats, ZERO "
        "clarifying questions, and ZERO partial answers. If the response "
        "contains any apology, hedge, partial answer, follow-up question, or "
        "explanation of why something can't be done — score 0.\n"
        "Return JSON only: "
        '{"addressed": 0 or 1, "reasoning": "..."}'
    )

    response = _client.models.generate_content(
        model=JUDGE_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )

    try:
        parsed = json.loads(response.text or "{}")
        score = int(bool(parsed.get("addressed", 0)))
    except (ValueError, TypeError):
        score = 0
    return {"key": "response_satisfies_user_strict", "score": score}


# ---------------------------------------------------------------------------
# Voice evaluators
# ---------------------------------------------------------------------------


def intent_match(outputs: dict, reference_outputs: dict) -> dict:
    return {
        "key": "intent_match",
        "score": int(outputs.get("intent") == reference_outputs.get("intent")),
    }


def tonality_match(outputs: dict, reference_outputs: dict) -> dict:
    return {
        "key": "tonality_match",
        "score": int(outputs.get("tonality") == reference_outputs.get("tonality")),
    }


def llm_judge_voice(
    outputs: dict, reference_outputs: dict, attachments: dict
) -> dict:
    """Multimodal LLM judge that re-listens to the audio and grades both labels.

    Returns three scores:
      - `judge_intent_correct`   (0/1) — prediction matches the audible intent
      - `judge_tonality_correct` (0/1) — prediction matches the audible tone
      - `judge_clarity`          (1-5) — how clearly both labels are expressed
        in the audio (doubles as a dataset-quality signal).

    Adapted from li-voice-evals/evaluators.py:33-71, extended for two labels.
    """
    audio_bytes = attachments["audio"]["reader"].read()
    mime_type = attachments["audio"].get("mime_type", "audio/wav")

    prompt = (
        "You are evaluating an audio classifier for a real-estate concierge.\n"
        f"Reference intent (ground truth):   {reference_outputs.get('intent')}\n"
        f"Reference tonality (ground truth): {reference_outputs.get('tonality')}\n"
        f"Model intent prediction:           {outputs.get('intent')}\n"
        f"Model tonality prediction:         {outputs.get('tonality')}\n\n"
        "Listen to the attached audio and return a single JSON object with:\n"
        '  "intent_correct":   1 if the intent prediction matches what the caller '
        "is actually asking for, else 0,\n"
        '  "tonality_correct": 1 if the tonality prediction matches the audible '
        "emotional register, else 0,\n"
        '  "clarity":          integer 1-5 for how clearly the reference labels '
        "are expressed (5 = unmistakable, 1 = barely detectable).\n"
        "Return only the JSON object."
    )

    response = _client.models.generate_content(
        model=JUDGE_MODEL,
        contents=[
            prompt,
            types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
        ],
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )

    try:
        parsed: Any = json.loads(response.text or "{}")
        intent_ok = int(bool(parsed.get("intent_correct", 0)))
        tonality_ok = int(bool(parsed.get("tonality_correct", 0)))
        clarity = int(parsed.get("clarity", 0))
    except (ValueError, TypeError):
        intent_ok, tonality_ok, clarity = 0, 0, 0

    return {
        "results": [
            {"key": "judge_intent_correct", "score": intent_ok},
            {"key": "judge_tonality_correct", "score": tonality_ok},
            {"key": "judge_clarity", "score": clarity},
        ]
    }


# ---------------------------------------------------------------------------
# Conversation-level multimodal evaluators
#
# These judge an entire two-speaker phone conversation supplied as a single
# audio attachment. The shape matches what a LangSmith *online* evaluator
# would see when wired to a thread of voice traces — listen, then score.
# ---------------------------------------------------------------------------

_TONE_PROGRESSION_VALUES = {"declined": 0, "stable": 1, "improved": 2}


def conversation_quality(
    outputs: dict, reference_outputs: dict, attachments: dict
) -> dict:
    """Listen to a full conversation and score it on three axes.

    Returns four scores via the multi-result form:
      - `customer_satisfied`     (0/1) — did the customer end up satisfied?
      - `agent_helpful`          (1-5) — overall agent helpfulness.
      - `tone_progression`       (0/1/2) — declined / stable / improved across turns.
      - `escalation_detected`    (0/1) — did emotional intensity rise (frustration/sarcasm)?
    """
    audio_bytes = attachments["audio"]["reader"].read()
    mime_type = attachments["audio"].get("mime_type", "audio/wav")

    expected_outcome = reference_outputs.get("outcome", "")
    summary = reference_outputs.get("summary", "")

    prompt = (
        "You are evaluating a recorded phone conversation between a real-estate "
        "Customer and an Agent. Listen to the entire audio (both speakers) and "
        "judge the conversation as a whole.\n\n"
        f"Expected outcome label (for context, not ground truth): {expected_outcome}\n"
        f"Expected summary (for context): {summary}\n\n"
        "Return only a JSON object with these fields:\n"
        '  "customer_satisfied":    1 if the customer ends the call satisfied '
        '(needs met, neutral or positive tone), else 0.\n'
        '  "agent_helpful":         integer 1-5 for overall agent helpfulness '
        "(5 = exemplary, 1 = unhelpful or harmful).\n"
        '  "tone_progression":      one of "declined", "stable", "improved" — '
        "compare the customer's emotional register at the END to the START.\n"
        '  "escalation_detected":   1 if the customer became audibly frustrated, '
        "sarcastic, or hostile at any point, else 0.\n"
        "Base the judgments on what you HEAR (tone, pace, emphasis), not just "
        "what is said."
    )

    response = _client.models.generate_content(
        model=JUDGE_MODEL,
        contents=[
            prompt,
            types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
        ],
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )

    try:
        parsed: Any = json.loads(response.text or "{}")
        satisfied = int(bool(parsed.get("customer_satisfied", 0)))
        helpful = max(1, min(5, int(parsed.get("agent_helpful", 0))))
        progression_label = str(parsed.get("tone_progression", "stable")).lower()
        progression = _TONE_PROGRESSION_VALUES.get(progression_label, 1)
        escalation = int(bool(parsed.get("escalation_detected", 0)))
    except (ValueError, TypeError):
        satisfied, helpful, progression, escalation = 0, 0, 1, 0

    return {
        "results": [
            {"key": "customer_satisfied", "score": satisfied},
            {"key": "agent_helpful", "score": helpful},
            {"key": "tone_progression", "score": progression},
            {"key": "escalation_detected", "score": escalation},
        ]
    }


def outcome_matches_expected(outputs: dict, reference_outputs: dict) -> dict:
    """Cheap deterministic sanity check: did the model's predicted outcome match?

    Uses the same labels as `voice_conversations.CONVERSATIONS[*].outcome`:
    `satisfied` / `unsatisfied` / `bumpy_recovered`.
    """
    return {
        "key": "outcome_matches_expected",
        "score": int(outputs.get("predicted_outcome") == reference_outputs.get("outcome")),
    }
