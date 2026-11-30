"""Voice STT (Groq Whisper) and TTS (gTTS in-memory) service."""

from __future__ import annotations

import io
import os
from typing import Optional

from dotenv import load_dotenv
from groq import Groq
from gtts import gTTS

load_dotenv(override=True)

_PLACEHOLDER_PREFIXES = ("your_", "gsk_your", "placeholder")
_client: Optional[Groq] = None
_client_key: Optional[str] = None


def _get_groq_client() -> Groq:
    global _client, _client_key
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or any(api_key.lower().startswith(p) for p in _PLACEHOLDER_PREFIXES):
        load_dotenv(override=False)
        api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or any(api_key.lower().startswith(p) for p in _PLACEHOLDER_PREFIXES):
        raise RuntimeError("GROQ_API_KEY is not configured in .env")
    if _client is None or _client_key != api_key:
        _client = Groq(api_key=api_key)
        _client_key = api_key
    return _client


def speech_to_text(audio_bytes: bytes, filename: str = "recording.webm") -> str:
    """Transcribe recorded audio bytes using Groq Whisper."""
    client = _get_groq_client()
    transcript = client.audio.transcriptions.create(
        model="whisper-large-v3",
        file=(filename, audio_bytes),
        language="en",
    )
    return (transcript.text or "").strip()


def text_to_speech_bytes(text: str, lang: str = "en") -> bytes:
    """Synthesize text into MP3 bytes in memory (serverless-safe)."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Cannot synthesize empty text.")
    buf = io.BytesIO()
    tts = gTTS(text=cleaned, lang=lang)
    tts.write_to_fp(buf)
    return buf.getvalue()
