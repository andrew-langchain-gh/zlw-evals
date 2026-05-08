"""Generate one combined WAV per conversation via Gemini multi-speaker TTS.

Run once after cloning, or whenever `voice_conversations.py` changes:

    uv run python generate_conversation_audio.py

Each conversation in `voice_conversations.CONVERSATIONS` becomes a single WAV
at `audio/conversations/<id>.wav` containing both voices in one take. Output
is 24 kHz / 16-bit / mono. Existing files are skipped, so re-running is safe.

Multi-speaker TTS is used so the conversation flows as a single audio
stream — the natural input shape for an evaluator that listens to the
*whole* conversation rather than turn-by-turn.
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from voice_conversations import CONVERSATIONS

TTS_MODEL = "gemini-2.5-flash-preview-tts"
SAMPLE_RATE_HZ = 24_000
SAMPLE_WIDTH_BYTES = 2
CHANNELS = 1

AUDIO_DIR = Path(__file__).parent / "audio" / "conversations"


def _build_contents(convo: dict) -> str:
    body = "\n".join(f"{t['speaker']}: {t['text']}" for t in convo["turns"])
    return f"{convo['preamble']}\n\n{body}"


def _build_speech_config(convo: dict) -> types.SpeechConfig:
    return types.SpeechConfig(
        multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
            speaker_voice_configs=[
                types.SpeakerVoiceConfig(
                    speaker="Customer",
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=convo["customer_voice"],
                        ),
                    ),
                ),
                types.SpeakerVoiceConfig(
                    speaker="Agent",
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=convo["agent_voice"],
                        ),
                    ),
                ),
            ]
        )
    )


def synthesize(client: genai.Client, convo: dict) -> bytes:
    response = client.models.generate_content(
        model=TTS_MODEL,
        contents=_build_contents(convo),
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=_build_speech_config(convo),
        ),
    )
    return response.candidates[0].content.parts[0].inline_data.data


def write_wav(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(CHANNELS)
        wav.setsampwidth(SAMPLE_WIDTH_BYTES)
        wav.setframerate(SAMPLE_RATE_HZ)
        wav.writeframes(pcm)


def main() -> int:
    load_dotenv(override=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    client = genai.Client()

    for convo in CONVERSATIONS:
        out = AUDIO_DIR / f"{convo['id']}.wav"
        if out.exists():
            print(f"skip  {out.name} (exists)")
            continue
        print(
            f"tts   {out.name}  "
            f"customer={convo['customer_voice']}  agent={convo['agent_voice']}  "
            f"turns={len(convo['turns'])}"
        )
        pcm = synthesize(client, convo)
        write_wav(out, pcm)
    return 0


if __name__ == "__main__":
    sys.exit(main())
