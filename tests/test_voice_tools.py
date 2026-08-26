from __future__ import annotations

import base64
import json
import unittest

from echo_gateway.echo_mcp import EchoControlMcp


def _state() -> dict[str, object]:
    return {"device_id": "DOT", "connected": True}


async def _send(_message: dict[str, object]) -> None:
    return None


class _FakeTTS:
    def __init__(self, pcm: bytes, rate: int) -> None:
        self._pcm = pcm
        self._rate = rate
        self.calls: list[tuple[str, str | None]] = []

    def synthesize(self, text: str, voice: str | None = None) -> tuple[bytes, int]:
        self.calls.append((text, voice))
        return self._pcm, self._rate


class _FakeSTT:
    def __init__(self, text: str) -> None:
        self._text = text

    def transcribe(self, pcm16: bytes, sample_rate: int) -> str:
        return self._text


def _payload(result) -> dict[str, object]:
    return json.loads(result.content[0].text)


class VoiceToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_echo_speak_synthesizes_then_plays(self) -> None:
        spoken: list[tuple[bytes, int]] = []

        async def speak(pcm: bytes, rate: int) -> None:
            spoken.append((pcm, rate))

        control = EchoControlMcp(
            _send,
            _state,
            speak_pcm=speak,
            tts=_FakeTTS(b"SYNTH", 24_000),
        )
        session = await control.connect()
        try:
            result = await session.call_tool("echo_speak", {"text": "hello there"})
            self.assertFalse(result.isError)
            self.assertEqual(spoken[-1], (b"SYNTH", 24_000))
        finally:
            await control.close()

    async def test_echo_listen_captures_then_transcribes(self) -> None:
        async def capture(timeout_ms: int, silence_ms: int) -> tuple[bytes, int]:
            return b"MICPCM", 16_000

        control = EchoControlMcp(
            _send,
            _state,
            capture_pcm=capture,
            stt=_FakeSTT("turn the light blue"),
        )
        session = await control.connect()
        try:
            result = await session.call_tool("echo_listen", {})
            self.assertFalse(result.isError)
            self.assertEqual(_payload(result)["text"], "turn the light blue")
        finally:
            await control.close()

    async def test_echo_listen_returns_empty_without_speech(self) -> None:
        transcribed: list[bytes] = []

        class _RecordingSTT:
            def transcribe(self, pcm16: bytes, sample_rate: int) -> str:
                transcribed.append(pcm16)
                return "should not run"

        async def capture(timeout_ms: int, silence_ms: int) -> tuple[bytes, int]:
            return b"", 16_000

        control = EchoControlMcp(
            _send, _state, capture_pcm=capture, stt=_RecordingSTT()
        )
        session = await control.connect()
        try:
            result = await session.call_tool("echo_listen", {})
            self.assertFalse(result.isError)
            self.assertEqual(_payload(result)["text"], "")
            self.assertEqual(transcribed, [])  # STT never invoked on empty audio
        finally:
            await control.close()

    async def test_echo_play_decodes_base64_and_plays(self) -> None:
        spoken: list[tuple[bytes, int]] = []

        async def speak(pcm: bytes, rate: int) -> None:
            spoken.append((pcm, rate))

        control = EchoControlMcp(_send, _state, speak_pcm=speak)
        session = await control.connect()
        try:
            audio = base64.b64encode(b"RAWPCM").decode()
            result = await session.call_tool(
                "echo_play", {"audio_b64": audio, "sample_rate": 22_050}
            )
            self.assertFalse(result.isError)
            self.assertEqual(spoken[-1], (b"RAWPCM", 22_050))
        finally:
            await control.close()

    async def test_echo_capture_returns_base64_pcm(self) -> None:
        async def capture(timeout_ms: int, silence_ms: int) -> tuple[bytes, int]:
            return b"MICPCM", 16_000

        control = EchoControlMcp(_send, _state, capture_pcm=capture)
        session = await control.connect()
        try:
            result = await session.call_tool("echo_capture", {})
            self.assertFalse(result.isError)
            payload = _payload(result)
            self.assertEqual(base64.b64decode(payload["audio_b64"]), b"MICPCM")
            self.assertEqual(payload["sample_rate"], 16_000)
        finally:
            await control.close()

    async def test_voice_tools_report_unavailable_without_hooks(self) -> None:
        control = EchoControlMcp(_send, _state)
        session = await control.connect()
        try:
            result = await session.call_tool("echo_speak", {"text": "hi"})
            self.assertTrue(result.isError)
            self.assertIn("unavailable", result.content[0].text.lower())
        finally:
            await control.close()


if __name__ == "__main__":
    unittest.main()
