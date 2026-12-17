"""Optional remote voice adapter. Import does not load credentials or send data."""

import io
import os


def create_client():
    from elevenlabs.client import ElevenLabs

    key = os.getenv("ELEVENLABS_API_KEY")
    voice = os.getenv("ELEVENLABS_VOICE_ID")
    if not key or not voice:
        raise RuntimeError("Missing voice configuration.")
    return ElevenLabs(api_key=key, timeout=60), voice


def transcribe(client, audio_bytes: bytes) -> str:
    recording = io.BytesIO(audio_bytes)
    recording.name = "recording.wav"
    result = client.speech_to_text.convert(file=recording, model_id="scribe_v2", language_code="eng")
    return result.text.strip()


def speak(client, voice_id: str, text: str) -> bytes:
    stream = client.text_to_speech.convert(voice_id=voice_id, text=text,
                                           model_id="eleven_flash_v2_5", output_format="pcm_16000")
    return b"".join(stream)
