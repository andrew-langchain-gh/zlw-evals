"""Generate WAV clips for each entry in voice_clips.VOICE_CLIPS via Gemini TTS.

Run once after cloning, or any time `voice_clips.py` changes:

    uv run python generate_audio.py

Output is 24 kHz / 16-bit / mono PCM (per Gemini TTS docs), wrapped in WAV.
Existing files are skipped, so re-running is safe. Adapted directly from
li-voice-evals/generate_audio.py.
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from voice_clips import VOICE_CLIPS

TTS_MODEL = "gemini-2.5-flash-preview-tts"
SAMPLE_RATE_HZ = 24_000
SAMPLE_WIDTH_BYTES = 2
CHANNELS = 1

AUDIO_DIR = Path(__file__).parent / "audio"


def synthesize(client: genai.Client, entry: dict) -> bytes:
    response = client.models.generate_content(
        model=TTS_MODEL,
        contents=f"{entry['style']} {entry['text']}",
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=entry["voice"],
                    ),
                ),
            ),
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
    AUDIO_DIR.mkdir(exist_ok=True)
    client = genai.Client()

    for entry in VOICE_CLIPS:
        out = AUDIO_DIR / f"{entry['id']}.wav"
        if out.exists():
            print(f"skip  {out.name} (exists)")
            continue
        print(f"tts   {out.name}  voice={entry['voice']}  intent={entry['intent']}")
        pcm = synthesize(client, entry)
        write_wav(out, pcm)
    return 0


if __name__ == "__main__":
    sys.exit(main())
