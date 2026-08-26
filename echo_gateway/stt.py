from __future__ import annotations

import json
import os
import subprocess
import tempfile
import wave
from typing import Callable, Protocol


class STTEngine(Protocol):
    """Turn mono PCM16 audio into a transcript string."""

    def transcribe(self, pcm16: bytes, sample_rate: int) -> str: ...


def pcm16_to_wav(pcm16: bytes, sample_rate: int) -> bytes:
    """Wrap raw mono PCM16 samples in a WAV container."""
    from io import BytesIO

    buffer = BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm16)
    return buffer.getvalue()


def parse_macparakeet_transcript(stdout: str) -> str:
    """Extract the transcript from `macparakeet-cli transcribe --format json`."""
    data = json.loads(stdout)
    if data.get("ok") is False or data.get("error"):
        raise RuntimeError(str(data.get("error", "macparakeet transcription failed")))
    transcript = data.get("rawTranscript")
    if not transcript:
        segments = data.get("transcriptSegments") or []
        transcript = " ".join(segment.get("text", "") for segment in segments)
    return (transcript or "").strip()


RunCli = Callable[[list[str]], str]


def _run_cli(argv: list[str]) -> str:
    env = dict(os.environ, MACPARAKEET_TELEMETRY="0")
    result = subprocess.run(
        argv, capture_output=True, text=True, env=env, check=True
    )
    return result.stdout


class MacParakeetSTT:
    """Local Parakeet/Nemotron ASR via the MacParakeet command-line tool."""

    def __init__(
        self, cli_path: str, engine: str, *, run: RunCli | None = None
    ) -> None:
        self._cli_path = cli_path
        self._engine = engine
        self._run = run or _run_cli

    def warm_up(self) -> None:
        """Preload the local speech stack so later transcribes are near-instant.

        MacParakeet keeps the model resident across CLI calls, so one warm-up at
        startup turns a ~29s first transcribe into ~0.3s steady state.
        """
        self._run([self._cli_path, "models", "warm-up"])

    def transcribe(self, pcm16: bytes, sample_rate: int) -> str:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as handle:
            handle.write(pcm16_to_wav(pcm16, sample_rate))
            handle.flush()
            argv = [
                self._cli_path,
                "transcribe",
                handle.name,
                "--format",
                "json",
                "--engine",
                self._engine,
            ]
            stdout = self._run(argv)
        return parse_macparakeet_transcript(stdout)


def build_stt(engine: str, cli_path: str, backend: str) -> STTEngine | None:
    """Resolve the configured speech-to-text engine, or None to disable."""
    name = engine.strip().lower()
    if name in {"none", "off", ""}:
        return None
    if name == "macparakeet":
        return MacParakeetSTT(cli_path, backend)
    raise ValueError(f"unknown STT engine: {engine}")
