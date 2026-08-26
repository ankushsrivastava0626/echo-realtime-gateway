from __future__ import annotations

import audioop

from .protocol import SPEAKER_PERIOD_BYTES, speaker_audio_frame


class Pcm16Resampler:
    """Stateful mono signed-16-bit PCM rate converter."""

    def __init__(self, input_rate: int, output_rate: int) -> None:
        self.input_rate = input_rate
        self.output_rate = output_rate
        self._state: object | None = None

    def convert(self, pcm: bytes) -> bytes:
        if len(pcm) % 2:
            raise ValueError("PCM16 input must contain complete 16-bit samples")
        converted, self._state = audioop.ratecv(
            pcm,
            2,
            1,
            self.input_rate,
            self.output_rate,
            self._state,
        )
        return converted


class SpeakerPacketizer:
    """Resample PCM and emit exact EchoMuse speaker periods."""

    def __init__(self, input_rate: int) -> None:
        self._resampler = Pcm16Resampler(input_rate, 48_000)
        self._buffer = bytearray()

    def feed(self, pcm: bytes) -> list[bytes]:
        self._buffer.extend(self._resampler.convert(pcm))
        frames: list[bytes] = []
        while len(self._buffer) >= SPEAKER_PERIOD_BYTES:
            period = bytes(self._buffer[:SPEAKER_PERIOD_BYTES])
            del self._buffer[:SPEAKER_PERIOD_BYTES]
            frames.append(speaker_audio_frame(period))
        return frames

    def finish(self) -> list[bytes]:
        if not self._buffer:
            return []
        padding = SPEAKER_PERIOD_BYTES - len(self._buffer)
        period = bytes(self._buffer) + (b"\0" * padding)
        self._buffer.clear()
        return [speaker_audio_frame(period)]


class TurnEndDetector:
    """Detect the end of a spoken turn, self-calibrating to the ambient floor.

    The first `calibration_ms` of audio measures whatever the room floor is -
    a quiet room, or a fan blowing on the mic. Speech is then any level well
    above that floor (`speech_ratio`x). Once speech has been heard, the turn
    ends after `silence_ms` of audio back down at the floor. This adapts to any
    gain or noise environment instead of relying on a fixed threshold.
    """

    def __init__(
        self,
        sample_rate: int,
        silence_ms: int = 800,
        speech_ratio: float = 2.0,
        min_floor: int = 200,
    ) -> None:
        self._sample_rate = sample_rate
        self._silence_ms = silence_ms
        self._speech_ratio = speech_ratio
        self._min_floor = min_floor
        self._floor: float | None = None
        self._speech_started = False
        self._trailing_silence_ms = 0

    def feed(self, pcm: bytes) -> bool:
        if len(pcm) % 2:
            raise ValueError("PCM16 input must contain complete 16-bit samples")
        chunk_ms = (len(pcm) // 2) * 1000 // self._sample_rate
        level = audioop.rms(pcm, 2)

        # Decide speech against the floor as it stands, then update the floor:
        # fall fast toward quiet, rise slowly, and never rise on speech frames
        # (otherwise sustained talking drags the floor up and clips the tail).
        base = self._floor if self._floor is not None else float(level)
        threshold = max(base, self._min_floor) * self._speech_ratio
        is_speech = level >= threshold

        if self._floor is None:
            self._floor = float(level)
        elif level < self._floor:
            self._floor += 0.4 * (level - self._floor)
        elif not is_speech:
            self._floor += 0.05 * (level - self._floor)

        if is_speech:
            self._speech_started = True
            self._trailing_silence_ms = 0
            return False
        if not self._speech_started:
            return False
        self._trailing_silence_ms += chunk_ms
        return self._trailing_silence_ms >= self._silence_ms

    def debug(self) -> dict[str, object]:
        return {
            "floor": None if self._floor is None else round(self._floor),
            "speech_started": self._speech_started,
        }


class MicCaptureSession:
    """Accumulate one spoken turn from streamed mic PCM.

    Feeds each mic chunk through a `TurnEndDetector` and buffers the audio.
    The turn is complete once the level returns to the ambient floor after
    speech.
    """

    def __init__(
        self,
        sample_rate: int,
        silence_ms: int = 800,
        speech_ratio: float = 2.0,
        min_floor: int = 200,
    ) -> None:
        self._detector = TurnEndDetector(
            sample_rate,
            silence_ms=silence_ms,
            speech_ratio=speech_ratio,
            min_floor=min_floor,
        )
        self._buffer = bytearray()
        self._done = False

    def debug(self) -> dict[str, object]:
        return self._detector.debug()

    def feed(self, pcm: bytes) -> None:
        self._buffer.extend(pcm)
        if self._detector.feed(pcm):
            self._done = True

    @property
    def done(self) -> bool:
        return self._done

    def pcm(self) -> bytes:
        return bytes(self._buffer)

