"""Upload the two-label voice dataset (with audio attachments) to LangSmith.

Run after `generate_audio.py` has populated `audio/`:

    uv run python voice_dataset.py

Each example carries:
  - inputs:      the question we want the system to answer
  - outputs:     reference labels for both intent and tonality
  - metadata:    transcript text, voice, and clip id (for debugging)
  - attachments: the WAV bytes under name "audio"
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langsmith import Client

from voice_clips import VOICE_CLIPS

DATASET_NAME = "zlw-voice-eval"
AUDIO_DIR = Path(__file__).parent / "audio"


def main() -> int:
    load_dotenv(override=True)
    client = Client()

    if client.has_dataset(dataset_name=DATASET_NAME):
        existing = client.read_dataset(dataset_name=DATASET_NAME)
        print(
            f"Dataset '{DATASET_NAME}' already exists (id={existing.id}). "
            "Delete it in the LangSmith UI to reupload."
        )
        return 0

    dataset = client.create_dataset(
        dataset_name=DATASET_NAME,
        description=(
            "Short voice clips of callers contacting a real-estate concierge, "
            "labeled along two dimensions: caller intent (schedule_tour / "
            "ask_pricing / report_issue / general_inquiry) and tonality "
            "(satisfied / neutral / frustrated / sarcastic). Includes "
            "adversarial sarcastic clips where the words alone would mislead "
            "a text-only classifier. Audio is attached as WAV."
        ),
    )

    examples = []
    for entry in VOICE_CLIPS:
        wav_path = AUDIO_DIR / f"{entry['id']}.wav"
        if not wav_path.exists():
            raise FileNotFoundError(
                f"Missing {wav_path}. Run `uv run python generate_audio.py` first."
            )
        examples.append(
            {
                "id": uuid.uuid4(),
                "inputs": {
                    "question": (
                        "Classify this caller's intent and tonality from the audio."
                    ),
                },
                "outputs": {
                    "intent": entry["intent"],
                    "tonality": entry["tonality"],
                },
                "metadata": {
                    "transcript": entry["text"],
                    "voice": entry["voice"],
                    "clip_id": entry["id"],
                },
                "attachments": {
                    "audio": {
                        "mime_type": "audio/wav",
                        "data": wav_path.read_bytes(),
                    },
                },
            }
        )

    client.create_examples(dataset_id=dataset.id, examples=examples)
    print(
        f"Created dataset '{dataset.name}' (id={dataset.id}) "
        f"with {len(examples)} examples."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
