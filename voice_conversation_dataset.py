"""Upload the multi-turn voice-conversation dataset to LangSmith.

Run after `generate_conversation_audio.py` has populated
`audio/conversations/`:

    uv run python voice_conversation_dataset.py

Each example carries:
  - inputs:      the question we want the system to answer
  - outputs:     reference outcome label + free-text summary (used by judges)
  - metadata:    per-turn transcript, voices, turn count
  - attachments: the combined-conversation WAV under name "audio"
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langsmith import Client

from voice_conversations import CONVERSATIONS

DATASET_NAME = "zlw-voice-conversations"
AUDIO_DIR = Path(__file__).parent / "audio" / "conversations"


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
            "Short two-speaker phone conversations between a real-estate Customer "
            "and an Agent, rendered as a single combined-audio WAV per example. "
            "Designed to demo conversation-level multimodal evaluators (the "
            "'listen to the whole conversation' online-evaluator pattern in "
            "LangSmith). Outcome labels: satisfied / unsatisfied / bumpy_recovered."
        ),
    )

    examples = []
    for convo in CONVERSATIONS:
        wav_path = AUDIO_DIR / f"{convo['id']}.wav"
        if not wav_path.exists():
            raise FileNotFoundError(
                f"Missing {wav_path}. Run "
                "`uv run python generate_conversation_audio.py` first."
            )
        transcript = "\n".join(
            f"{t['speaker']}: {t['text']}" for t in convo["turns"]
        )
        examples.append(
            {
                "id": uuid.uuid4(),
                "inputs": {
                    "question": (
                        "Listen to this customer-agent phone call and judge the "
                        "outcome and quality."
                    ),
                },
                "outputs": {
                    "outcome": convo["outcome"],
                    "summary": convo["summary"],
                },
                "metadata": {
                    "convo_id": convo["id"],
                    "customer_voice": convo["customer_voice"],
                    "agent_voice": convo["agent_voice"],
                    "turn_count": len(convo["turns"]),
                    "transcript": transcript,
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
