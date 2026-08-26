from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


MIC_FRAME_TYPE = 0x01
SPEAKER_FRAME_TYPE = 0x02
SPEAKER_EOS_TYPE = 0x03
MIC_HEADER_LEN = 3
VAD_END = 0x04
VAD_NO_SPEECH = 0x05
SPEAKER_PERIOD_BYTES = 4096


class MicKind(str, Enum):
    AUDIO = "audio"
    VAD_END = "vad_end"
    NO_SPEECH = "no_speech"


@dataclass(frozen=True)
class MicFrame:
    kind: MicKind
    sequence: int
    payload: bytes


def parse_mic_frame(raw: bytes) -> MicFrame | None:
    if len(raw) <= MIC_HEADER_LEN or raw[0] != MIC_FRAME_TYPE:
        return None
    sequence = int.from_bytes(raw[1:3], "big")
    payload = raw[MIC_HEADER_LEN:]
    if payload == bytes((VAD_END,)):
        return MicFrame(MicKind.VAD_END, sequence, b"")
    if payload == bytes((VAD_NO_SPEECH,)):
        return MicFrame(MicKind.NO_SPEECH, sequence, b"")
    return MicFrame(MicKind.AUDIO, sequence, payload)


def speaker_audio_frame(pcm: bytes) -> bytes:
    if len(pcm) != SPEAKER_PERIOD_BYTES:
        raise ValueError(f"speaker period must be {SPEAKER_PERIOD_BYTES} bytes")
    return bytes((SPEAKER_FRAME_TYPE,)) + pcm


def speaker_eos_frame() -> bytes:
    return bytes((SPEAKER_EOS_TYPE,))


def solid_led_message(
    red: int, green: int, blue: int, *, listening: bool = False
) -> dict[str, object]:
    channel_values = (red, green, blue)
    if any(value < 0 or value > 255 for value in channel_values):
        raise ValueError("LED channels must be between 0 and 255")
    return {
        "type": "leds",
        "listening": listening,
        "leds": [
            {"id": led_id, "r": red, "g": green, "b": blue}
            for led_id in range(12)
        ],
    }


def clear_led_message() -> dict[str, object]:
    return solid_led_message(0, 0, 0)

