"""Multimodal voice classifier (system under evaluation).

Classifies a short caller voice clip along two dimensions:
  - intent   : schedule_tour | ask_pricing | report_issue | general_inquiry
  - tonality : satisfied | neutral | frustrated | sarcastic

The two-label design is deliberate: intent is often inferable from
transcript alone, while tonality requires actually listening to the audio.
A multimodal classifier gets graded on both.

This is the `target` passed to `langsmith.evaluation.evaluate(...)` in
`voice_eval.py`. LangSmith calls it with positional `inputs, attachments`
whenever the dataset example carries attachments.
"""

from __future__ import annotations

import json
from typing import Any

from google import genai
from google.genai import types
from langsmith import traceable

from voice_clips import INTENTS, TONALITIES

CLASSIFIER_MODEL = "gemini-2.5-flash"

_client = genai.Client()


@traceable(run_type="chain", name="classify_voice")
def classify_voice(inputs: dict, attachments: dict) -> dict:
    audio_bytes = attachments["audio"]["reader"].read()
    mime_type = attachments["audio"].get("mime_type", "audio/wav")

    prompt = (
        "Listen to this short voice clip from a caller contacting a real-estate "
        "concierge. Classify two dimensions:\n"
        f"  intent   — exactly one of: {', '.join(INTENTS)}\n"
        f"  tonality — exactly one of: {', '.join(TONALITIES)}\n\n"
        'Respond with only a JSON object: {"intent": "...", "tonality": "..."}. '
        "Use lowercase labels with underscores. No extra text."
    )

    response = _client.models.generate_content(
        model=CLASSIFIER_MODEL,
        contents=[
            prompt,
            types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
        ],
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )

    intent = "general_inquiry"
    tonality = "neutral"
    try:
        parsed: Any = json.loads(response.text or "{}")
        candidate_intent = str(parsed.get("intent", "")).strip().lower()
        candidate_tonality = str(parsed.get("tonality", "")).strip().lower()
        if candidate_intent in INTENTS:
            intent = candidate_intent
        if candidate_tonality in TONALITIES:
            tonality = candidate_tonality
    except (ValueError, TypeError):
        pass
    return {"intent": intent, "tonality": tonality}
