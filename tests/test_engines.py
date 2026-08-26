from __future__ import annotations

import io
import json
import struct
import unittest
import wave

from echo_gateway.stt import (
    MacParakeetSTT,
    build_stt,
    parse_macparakeet_transcript,
    pcm16_to_wav,
)
from echo_gateway.tts import KokoroHTTPTTS, build_tts, wav_to_pcm16


def _wav_bytes(pcm: bytes, rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm)
    return buffer.getvalue()


def _pcm(rate: int, ms: int, amplitude: int) -> bytes:
    samples = rate * ms // 1000
    return struct.pack("<%dh" % samples, *([amplitude] * samples))


# Real MacParakeet --format json success payload (captured from the CLI).
_MACPARAKEET_OK = json.dumps(
    {
        "engine": "parakeet",
        "rawTranscript": "Testing 1234.",
        "status": "completed",
        "transcriptSegments": [{"text": "Testing 1234."}],
    }
)
_MACPARAKEET_ERR = json.dumps(
    {"ok": False, "error": "Audio conversion failed", "errorType": "runtime"}
)


class WavCodecTests(unittest.TestCase):
    def test_wav_to_pcm16_returns_samples_and_rate(self) -> None:
        pcm = _pcm(24_000, ms=100, amplitude=1000)
        recovered, rate = wav_to_pcm16(_wav_bytes(pcm, 24_000))
        self.assertEqual(rate, 24_000)
        self.assertEqual(recovered, pcm)

    def test_pcm16_to_wav_roundtrips_through_wav_to_pcm16(self) -> None:
        pcm = _pcm(16_000, ms=100, amplitude=1234)
        recovered, rate = wav_to_pcm16(pcm16_to_wav(pcm, 16_000))
        self.assertEqual(rate, 16_000)
        self.assertEqual(recovered, pcm)


class MacParakeetParseTests(unittest.TestCase):
    def test_parses_raw_transcript_on_success(self) -> None:
        self.assertEqual(parse_macparakeet_transcript(_MACPARAKEET_OK), "Testing 1234.")

    def test_raises_on_error_payload(self) -> None:
        with self.assertRaises(RuntimeError):
            parse_macparakeet_transcript(_MACPARAKEET_ERR)


class KokoroTtsTests(unittest.TestCase):
    def test_posts_input_field_and_returns_pcm(self) -> None:
        calls: list[tuple[str, dict[str, object]]] = []
        pcm = _pcm(24_000, ms=50, amplitude=222)

        def fake_post(url: str, payload: dict[str, object]) -> bytes:
            calls.append((url, payload))
            return _wav_bytes(pcm, 24_000)

        engine = KokoroHTTPTTS("http://localhost:8880", "af_heart", post=fake_post)
        out_pcm, rate = engine.synthesize("hello there")

        self.assertEqual(rate, 24_000)
        self.assertEqual(out_pcm, pcm)
        url, payload = calls[-1]
        self.assertEqual(url, "http://localhost:8880/v1/audio/speech")
        self.assertEqual(payload["input"], "hello there")
        self.assertEqual(payload["voice"], "af_heart")


class MacParakeetSttTests(unittest.TestCase):
    def test_builds_transcribe_argv_and_parses_output(self) -> None:
        seen: list[list[str]] = []

        def fake_run(argv: list[str]) -> str:
            seen.append(argv)
            return _MACPARAKEET_OK

        engine = MacParakeetSTT("/x/macparakeet-cli", "nemotron", run=fake_run)
        text = engine.transcribe(_pcm(16_000, ms=100, amplitude=1000), 16_000)

        self.assertEqual(text, "Testing 1234.")
        argv = seen[-1]
        self.assertEqual(argv[0], "/x/macparakeet-cli")
        self.assertEqual(argv[1], "transcribe")
        self.assertIn("--format", argv)
        self.assertEqual(argv[argv.index("--format") + 1], "json")
        self.assertIn("--engine", argv)
        self.assertEqual(argv[argv.index("--engine") + 1], "nemotron")


class MacParakeetWarmUpTests(unittest.TestCase):
    def test_warm_up_invokes_models_warm_up(self) -> None:
        seen: list[list[str]] = []

        def fake_run(argv: list[str]) -> str:
            seen.append(argv)
            return "Speech stack: Ready"

        MacParakeetSTT("/x/macparakeet-cli", "parakeet", run=fake_run).warm_up()
        self.assertEqual(seen[-1], ["/x/macparakeet-cli", "models", "warm-up"])


class EngineFactoryTests(unittest.TestCase):
    def test_build_tts_kokoro(self) -> None:
        engine = build_tts("kokoro", "http://localhost:8880", "af_heart")
        self.assertIsInstance(engine, KokoroHTTPTTS)

    def test_build_tts_none_is_disabled(self) -> None:
        self.assertIsNone(build_tts("none", "http://localhost:8880", "af_heart"))

    def test_build_stt_macparakeet(self) -> None:
        engine = build_stt("macparakeet", "/x/macparakeet-cli", "parakeet")
        self.assertIsInstance(engine, MacParakeetSTT)

    def test_build_stt_none_is_disabled(self) -> None:
        self.assertIsNone(build_stt("none", "/x/macparakeet-cli", "parakeet"))


if __name__ == "__main__":
    unittest.main()
