"""System under evaluation for the voice-conversation experiment.

Listens to a full two-speaker conversation and predicts a coarse outcome
label: `satisfied` / `unsatisfied` / `bumpy_recovered`. The same multimodal
input shape is what an online evaluator would receive in production.
"""

from __future__ import annotations

import json
from typing import Any

from google import genai
from google.genai import types
from langsmith import traceable

CLASSIFIER_MODEL = "gemini-2.5-flash"
OUTCOMES = ("satisfied", "unsatisfied", "bumpy_recovered")

_client = genai.Client()


@traceable(run_type="chain", name="classify_conversation")
def classify_conversation(inputs: dict, attachments: dict) -> dict:
    audio_bytes = attachments["audio"]["reader"].read()
    mime_type = attachments["audio"].get("mime_type", "audio/wav")

    prompt = (
        "Listen to this short phone conversation between a real-estate Customer "
        "and an Agent. Classify the overall outcome as exactly one of:\n"
        "  - satisfied:        customer's needs were met and they ended on a "
        "neutral or positive tone\n"
        "  - unsatisfied:      customer ended the call frustrated or having "
        "given up\n"
        "  - bumpy_recovered:  there was a misunderstanding or rough patch "
        "mid-call but the agent recovered\n\n"
        'Return only a JSON object: {"predicted_outcome": "..."}'
    )

    response = _client.models.generate_content(
        model=CLASSIFIER_MODEL,
        contents=[
            prompt,
            types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
        ],
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )

    predicted = "satisfied"
    try:
        parsed: Any = json.loads(response.text or "{}")
        candidate = str(parsed.get("predicted_outcome", "")).strip().lower()
        if candidate in OUTCOMES:
            predicted = candidate
    except (ValueError, TypeError):
        pass
    return {"predicted_outcome": predicted}
