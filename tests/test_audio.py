from __future__ import annotations

import struct
import unittest

from echo_gateway.audio import (
    MicCaptureSession,
    Pcm16Resampler,
    SpeakerPacketizer,
    TurnEndDetector,
)
from echo_gateway.protocol import SPEAKER_FRAME_TYPE, SPEAKER_PERIOD_BYTES


def _pcm_const(rate: int, ms: int, amplitude: int) -> bytes:
    samples = rate * ms // 1000
    return struct.pack("<%dh" % samples, *([amplitude] * samples))


class AudioTests(unittest.TestCase):
    def test_16k_to_24k_duration(self) -> None:
        source = b"\0\0" * 16_000
        output = Pcm16Resampler(16_000, 24_000).convert(source)
        self.assertLessEqual(abs((len(output) // 2) - 24_000), 1)

    def test_packetizer_emits_exact_periods(self) -> None:
        source = b"\0\0" * 24_000
        packetizer = SpeakerPacketizer(24_000)
        frames = packetizer.feed(source) + packetizer.finish()
        self.assertTrue(frames)
        self.assertTrue(all(frame[0] == SPEAKER_FRAME_TYPE for frame in frames))
        self.assertTrue(
            all(len(frame) == SPEAKER_PERIOD_BYTES + 1 for frame in frames)
        )


class TurnEndDetectorTests(unittest.TestCase):
    """The detector self-calibrates to the ambient floor, then ends a turn
    when the level drops back to that floor for long enough after speech."""

    def _detector(self, **kw) -> TurnEndDetector:
        params = dict(silence_ms=300, speech_ratio=2.0, min_floor=200)
        params.update(kw)
        return TurnEndDetector(16_000, **params)

    def test_ends_after_trailing_silence_over_a_low_floor(self) -> None:
        det = self._detector()
        amb = _pcm_const(16_000, ms=100, amplitude=300)
        self.assertFalse(det.feed(amb))  # floor -> 300, threshold 600
        self.assertFalse(det.feed(_pcm_const(16_000, ms=100, amplitude=3000)))  # speech
        self.assertFalse(det.feed(amb))  # 100ms trailing
        self.assertFalse(det.feed(amb))  # 200ms
        self.assertTrue(det.feed(amb))  # 300ms -> end

    def test_speech_detected_over_a_high_fan_floor(self) -> None:
        det = self._detector()
        fan = _pcm_const(16_000, ms=100, amplitude=2400)  # fan on the mic
        self.assertFalse(det.feed(fan))  # floor 2400 -> threshold 4800
        self.assertFalse(det.feed(_pcm_const(16_000, ms=100, amplitude=6000)))  # speech
        self.assertFalse(det.feed(fan))  # 100ms
        self.assertFalse(det.feed(fan))  # 200ms
        self.assertTrue(det.feed(fan))  # 300ms -> end

    def test_never_ends_on_fan_noise_without_speech(self) -> None:
        det = self._detector(silence_ms=200)
        fan = _pcm_const(16_000, ms=100, amplitude=2400)
        for _ in range(8):
            self.assertFalse(det.feed(fan))

    def test_quiet_room_uses_min_floor(self) -> None:
        det = self._detector(silence_ms=200)
        quiet = _pcm_const(16_000, ms=100, amplitude=20)
        self.assertFalse(det.feed(quiet))  # floor clamped to 200 -> threshold 400
        self.assertFalse(det.feed(_pcm_const(16_000, ms=100, amplitude=1200)))  # speech
        self.assertFalse(det.feed(quiet))  # 100ms
        self.assertTrue(det.feed(quiet))  # 200ms -> end


class MicCaptureSessionTests(unittest.TestCase):
    def test_buffers_audio_and_completes_after_speech_over_floor(self) -> None:
        session = MicCaptureSession(
            16_000, silence_ms=200, speech_ratio=2.0, min_floor=200
        )
        amb = _pcm_const(16_000, ms=100, amplitude=300)
        speech = _pcm_const(16_000, ms=100, amplitude=3000)
        session.feed(amb)  # floor -> 300
        session.feed(speech)
        self.assertFalse(session.done)
        session.feed(amb)  # 100ms trailing
        self.assertFalse(session.done)
        session.feed(amb)  # 200ms -> done
        self.assertTrue(session.done)
        self.assertIn(speech, session.pcm())


if __name__ == "__main__":
    unittest.main()
