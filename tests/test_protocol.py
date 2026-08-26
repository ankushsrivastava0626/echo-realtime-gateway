from __future__ import annotations

import unittest

from echo_gateway.config import device_config
from echo_gateway.protocol import MicKind, parse_mic_frame, solid_led_message


class ProtocolTests(unittest.TestCase):
    def test_audio_frame(self) -> None:
        frame = parse_mic_frame(b"\x01\x12\x34\x01\x02")
        self.assertIsNotNone(frame)
        assert frame is not None
        self.assertEqual(frame.kind, MicKind.AUDIO)
        self.assertEqual(frame.sequence, 0x1234)
        self.assertEqual(frame.payload, b"\x01\x02")

    def test_vad_frames(self) -> None:
        end = parse_mic_frame(b"\x01\x00\x01\x04")
        timeout = parse_mic_frame(b"\x01\x00\x02\x05")
        assert end is not None and timeout is not None
        self.assertEqual(end.kind, MicKind.VAD_END)
        self.assertEqual(timeout.kind, MicKind.NO_SPEECH)

    def test_device_config_has_audio_safety_fields(self) -> None:
        config = device_config(55)
        self.assertEqual(config["startupVolume"], 55)
        self.assertEqual(config["adcDigitalGain"], 88)
        # micGainDb is 0 (unity): the firmware's pre-truncation digital gain is
        # off because ×63 clipped close speech into the rails. Sensitivity comes
        # from the analog PGA (adcMicpga) and the factory ADC digital volume.
        # AGC stays off: it ramped to the rail and clipped.
        self.assertEqual(config["adcMicpga"], 48)
        self.assertEqual(config["micGainDb"], 0)
        self.assertFalse(config["agcEnabled"])
        self.assertTrue(config["aecEnabled"])
        self.assertEqual(config["aecTailMs"], 300)
        self.assertTrue(config["beamformingEnabled"])

    def test_device_config_enables_on_device_wake(self) -> None:
        # On-device 'hey jarvis' wake is the wake path; it must be enabled so the
        # device fires oww_wake events for the gateway to start a conversation.
        config = device_config(55)
        self.assertEqual(config["owwOnDevice"], "on")

    def test_led_message_covers_ring(self) -> None:
        message = solid_led_message(1, 2, 3, listening=True)
        self.assertEqual(len(message["leds"]), 12)
        self.assertTrue(message["listening"])


if __name__ == "__main__":
    unittest.main()
