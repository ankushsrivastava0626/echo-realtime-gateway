from __future__ import annotations

import json
import urllib.request
import wave
from io import BytesIO
from typing import Callable, Protocol


class TTSEngine(Protocol):
    """Turn text into mono PCM16 audio plus its sample rate."""

    def synthesize(self, text: str, voice: str | None = None) -> tuple[bytes, int]: ...


def wav_to_pcm16(wav_bytes: bytes) -> tuple[bytes, int]:
    """Decode a mono 16-bit WAV into raw PCM samples and its sample rate."""
    with wave.open(BytesIO(wav_bytes), "rb") as handle:
        if handle.getsampwidth() != 2:
            raise ValueError("expected 16-bit PCM WAV")
        rate = handle.getframerate()
        pcm = handle.readframes(handle.getnframes())
    return pcm, rate


PostAudio = Callable[[str, dict[str, object]], bytes]


def _http_post_audio(url: str, payload: dict[str, object]) -> bytes:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"content-type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


class KokoroHTTPTTS:
    """Kokoro FastAPI speech server. OpenAI-shaped `input`/`voice` body."""

    def __init__(
        self, url: str, voice: str, *, post: PostAudio | None = None
    ) -> None:
        self._url = url.rstrip("/")
        self._voice = voice
        self._post = post or _http_post_audio

    def synthesize(self, text: str, voice: str | None = None) -> tuple[bytes, int]:
        wav = self._post(
            f"{self._url}/v1/audio/speech",
            {"input": text, "voice": voice or self._voice},
        )
        return wav_to_pcm16(wav)


def build_tts(engine: str, url: str, voice: str) -> TTSEngine | None:
    """Resolve the configured text-to-speech engine, or None to disable."""
    name = engine.strip().lower()
    if name in {"none", "off", ""}:
        return None
    if name == "kokoro":
        return KokoroHTTPTTS(url, voice)
    raise ValueError(f"unknown TTS engine: {engine}")
