from __future__ import annotations

import asyncio
import base64
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from mcp import ClientSession
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session

from .stt import STTEngine
from .tts import TTSEngine


SendControl = Callable[[dict[str, object]], Awaitable[None]]
GetState = Callable[[], dict[str, object]]
SpeakPcm = Callable[[bytes, int], Awaitable[None]]
CapturePcm = Callable[[int, int], Awaitable[tuple[bytes, int]]]
PlayMusic = Callable[[str], Awaitable[dict[str, object]]]
StopMusic = Callable[[], Awaitable[dict[str, object]]]
SwitchPersona = Callable[[str], Awaitable[dict[str, object]]]

_DEFAULT_LISTEN_TIMEOUT_MS = 15_000
_DEFAULT_SILENCE_MS = 1_200


class EchoControlMcp:
    """In-process MCP server backed by one EchoMuse control connection."""

    def __init__(
        self,
        send_control: SendControl,
        get_state: GetState,
        *,
        speak_pcm: SpeakPcm | None = None,
        capture_pcm: CapturePcm | None = None,
        tts: TTSEngine | None = None,
        stt: STTEngine | None = None,
        play_music: PlayMusic | None = None,
        stop_music: StopMusic | None = None,
        switch_persona: SwitchPersona | None = None,
    ) -> None:
        self._send_control = send_control
        self._get_state = get_state
        self._speak_pcm = speak_pcm
        self._capture_pcm = capture_pcm
        self._tts = tts
        self._stt = stt
        self._play_music = play_music
        self._stop_music = stop_music
        self._switch_persona = switch_persona
        self._stop: asyncio.Event | None = None
        self._owner: asyncio.Task[None] | None = None
        self._server = self._build_server()

    def _build_server(self) -> FastMCP:
        mcp = FastMCP(
            "echo-control",
            instructions=(
                "Control the physical Echo Dot through EchoMuse. Prefer short, "
                "temporary LED animations and preserve the active conversation "
                "microphone unless the user explicitly asks otherwise."
            ),
        )

        @mcp.tool()
        async def echo_get_state() -> dict[str, object]:
            """Get Echo identity, capabilities, mute/volume, telemetry and recent Wi-Fi/BLE results."""
            return self._get_state()

        @mcp.tool()
        async def echo_set_volume(level: int) -> dict[str, object]:
            """Set the Echo speaker volume from 0 (silent) to 100 (maximum)."""
            level = max(0, min(100, int(level)))
            native_level = round(level * 127 / 100)
            await self._send_control(
                {"type": "volume_set", "level": native_level}
            )
            return {"ok": True, "volume": level}

        @mcp.tool()
        async def echo_set_led_solid(
            red: int,
            green: int,
            blue: int,
            listening: bool = False,
        ) -> dict[str, object]:
            """Set all 12 ring LEDs to one RGB color. Each channel is 0-255."""
            color = [_channel(red), _channel(green), _channel(blue)]
            await self._send_control(
                {
                    "type": "leds",
                    "listening": listening,
                    "leds": [
                        {"id": led_id, "r": color[0], "g": color[1], "b": color[2]}
                        for led_id in range(12)
                    ],
                }
            )
            return {"ok": True, "color": color}

        @mcp.tool()
        async def echo_set_led_pixels(
            colors: list[list[int]], listening: bool = False
        ) -> dict[str, object]:
            """Paint the 12-LED ring. Supply 1 RGB color for all LEDs or exactly 12 RGB colors clockwise."""
            palette = _palette(colors)
            if len(palette) == 1:
                palette *= 12
            if len(palette) != 12:
                raise ValueError("colors must contain 1 or exactly 12 RGB colors")
            await self._send_control(
                {
                    "type": "leds",
                    "listening": listening,
                    "leds": [
                        {"id": i, "r": rgb[0], "g": rgb[1], "b": rgb[2]}
                        for i, rgb in enumerate(palette)
                    ],
                }
            )
            return {"ok": True, "pixels": palette}

        @mcp.tool()
        async def echo_animate_led(
            pattern: Literal["off", "solid", "spin", "rotate", "pulse", "meter"],
            colors: list[list[int]],
            period_ms: int = 0,
            ttl_seconds: int = 30,
            listening: bool = False,
            attack: float | None = None,
            decay: float | None = None,
            floor: float | None = None,
            gamma: float | None = None,
            reference: float | None = None,
            curve: float | None = None,
        ) -> dict[str, object]:
            """Run a smooth device-rendered LED animation. Meter follows live speaker loudness; TTL 0 means no expiry."""
            anim: dict[str, object] = {
                "pattern": pattern,
                "colors": _palette(colors),
                "periodMs": max(0, min(60_000, int(period_ms))),
                "ttlSec": max(0, min(3_600, int(ttl_seconds))),
                "listening": listening,
            }
            for key, value in {
                "attack": attack,
                "decay": decay,
                "floor": floor,
                "gamma": gamma,
                "ref": reference,
                "curve": curve,
            }.items():
                if value is not None:
                    anim[key] = float(value)
            await self._send_control({"type": "led_anim", "anim": anim})
            return {"ok": True, "animation": anim}

        @mcp.tool()
        async def echo_clear_led() -> dict[str, object]:
            """Stop any animation and turn the entire LED ring off."""
            await self._send_control(
                {"type": "led_anim", "anim": {"pattern": "off", "colors": []}}
            )
            return {"ok": True}

        @mcp.tool()
        async def echo_microphone(
            action: Literal["start", "stop"], lock_beam: bool = False
        ) -> dict[str, object]:
            """Start or stop EchoMuse microphone streaming. Stopping it also stops Gemini hearing the room."""
            message: dict[str, object] = {"type": f"mic_{action}"}
            if action == "start":
                message["lock_mic"] = lock_beam
            await self._send_control(message)
            return {"ok": True, "microphone": action}

        @mcp.tool()
        async def echo_beam(
            action: Literal["lock", "unlock"]
        ) -> dict[str, object]:
            """Lock the microphone beam onto the current talker or return to automatic direction tracking."""
            await self._send_control({"type": f"beam_{action}"})
            return {"ok": True, "beam": action}

        @mcp.tool()
        async def echo_audio_buffers(
            action: Literal[
                "flush_voice", "flush_music", "duck_music", "unduck_music"
            ]
        ) -> dict[str, object]:
            """Flush buffered voice/music audio, or duck/restore music underneath Gemini speech."""
            messages = {
                "flush_voice": {"type": "speaker_flush"},
                "flush_music": {"type": "music_flush"},
                "duck_music": {"type": "duck", "on": True},
                "unduck_music": {"type": "duck", "on": False},
            }
            await self._send_control(messages[action])
            return {"ok": True, "action": action}

        @mcp.tool()
        async def echo_configure_audio(
            mic_gain_db: int | None = None,
            adc_digital_gain: int | None = None,
            adc_mic_gain: int | None = None,
            vad_threshold: float | None = None,
            vad_speech_ms: int | None = None,
            vad_silence_ms: int | None = None,
            beam_angle: float | None = None,
            beamforming_enabled: bool | None = None,
            agc_enabled: bool | None = None,
            aec_enabled: bool | None = None,
            aec_delay_ms: int | None = None,
            aec_tail_ms: int | None = None,
            barge_in_enabled: bool | None = None,
            barge_in_threshold: float | None = None,
            music_duck_db: float | None = None,
            wake_word_mode: Literal["off", "shadow", "on"] | None = None,
            wake_word_threshold: float | None = None,
            wake_word_model: str | None = None,
        ) -> dict[str, object]:
            """Tune EchoMuse microphone, VAD, beamforming, AGC, echo cancellation, barge-in and music ducking live."""
            supplied = {
                "micGainDb": mic_gain_db,
                "adcDigitalGain": adc_digital_gain,
                "adcMicpga": adc_mic_gain,
                "vadThreshold": vad_threshold,
                "vadSpeechMs": vad_speech_ms,
                "vadSilenceMs": vad_silence_ms,
                "beamAngle": beam_angle,
                "beamformingEnabled": beamforming_enabled,
                "agcEnabled": agc_enabled,
                "aecEnabled": aec_enabled,
                "aecDelayMs": aec_delay_ms,
                "aecTailMs": aec_tail_ms,
                "bargeInEnabled": barge_in_enabled,
                "bargeInThreshold": barge_in_threshold,
                "duckDb": music_duck_db,
                "owwOnDevice": wake_word_mode,
                "owwThreshold": wake_word_threshold,
                "owwModel": wake_word_model,
            }
            message: dict[str, object] = {"type": "config"}
            message.update({k: v for k, v in supplied.items() if v is not None})
            if len(message) == 1:
                raise ValueError("provide at least one audio setting")
            await self._send_control(message)
            return {"ok": True, "applied": {k: v for k, v in message.items() if k != "type"}}

        @mcp.tool()
        async def echo_wifi_scan() -> dict[str, object]:
            """Ask the Echo to scan nearby Wi-Fi networks. Poll echo_get_state for the result."""
            await self._send_control({"type": "wifi_scan"})
            return {"ok": True, "status": "scan requested"}

        @mcp.tool()
        async def echo_wifi_change(ssid: str, password: str) -> dict[str, object]:
            """Move the Echo to another Wi-Fi network with automatic rollback if the gateway cannot reconnect."""
            if not ssid.strip():
                raise ValueError("ssid is required")
            await self._send_control(
                {"type": "wifi_change", "ssid": ssid, "psk": password}
            )
            return {"ok": True, "status": "Wi-Fi change requested", "ssid": ssid}

        @mcp.tool()
        async def echo_ble_scan(enabled: bool) -> dict[str, object]:
            """Enable or disable EchoMuse passive BLE scanning. This is not classic Bluetooth speaker pairing."""
            await self._send_control(
                {"type": "config", "bleProxyEnabled": bool(enabled)}
            )
            return {"ok": True, "ble_scanning": bool(enabled)}

        @mcp.tool()
        async def echo_speak(text: str, voice: str | None = None) -> dict[str, object]:
            """Speak text aloud through the Echo speaker using the configured text-to-speech voice."""
            if self._tts is None or self._speak_pcm is None:
                raise RuntimeError("voice output is unavailable on this gateway")
            pcm, rate = await asyncio.to_thread(self._tts.synthesize, text, voice)
            await self._speak_pcm(pcm, rate)
            return {"ok": True, "spoke": text}

        @mcp.tool()
        async def echo_listen(
            timeout_ms: int = _DEFAULT_LISTEN_TIMEOUT_MS,
            silence_ms: int = _DEFAULT_SILENCE_MS,
        ) -> dict[str, object]:
            """Listen for one spoken turn on the Echo microphone and return the transcribed text. Ends on trailing silence or the timeout."""
            if self._stt is None or self._capture_pcm is None:
                raise RuntimeError("voice input is unavailable on this gateway")
            pcm, rate = await self._capture_pcm(timeout_ms, silence_ms)
            if not pcm:
                return {"text": "", "note": "no speech captured"}
            text = await asyncio.to_thread(self._stt.transcribe, pcm, rate)
            return {"text": text}

        @mcp.tool()
        async def echo_play(audio_b64: str, sample_rate: int) -> dict[str, object]:
            """Play raw mono PCM16 audio (base64-encoded) through the Echo speaker at the given sample rate."""
            if self._speak_pcm is None:
                raise RuntimeError("audio output is unavailable on this gateway")
            pcm = base64.b64decode(audio_b64)
            await self._speak_pcm(pcm, sample_rate)
            return {"ok": True, "played_bytes": len(pcm)}

        @mcp.tool()
        async def echo_music_play(query: str) -> dict[str, object]:
            """Search for music and play it on the Echo's own speaker. Ducks under your voice automatically. Pass a song, artist, or vibe."""
            if self._play_music is None:
                raise RuntimeError("music is unavailable on this gateway")
            return await self._play_music(query)

        @mcp.tool()
        async def echo_music_stop() -> dict[str, object]:
            """Stop the music playing on the Echo."""
            if self._stop_music is None:
                raise RuntimeError("music is unavailable on this gateway")
            return await self._stop_music()

        @mcp.tool()
        async def echo_capture(
            max_ms: int = _DEFAULT_LISTEN_TIMEOUT_MS,
            silence_ms: int = _DEFAULT_SILENCE_MS,
        ) -> dict[str, object]:
            """Capture one spoken turn from the Echo microphone and return it as raw base64 PCM16. Ends on trailing silence or the timeout."""
            if self._capture_pcm is None:
                raise RuntimeError("audio input is unavailable on this gateway")
            pcm, rate = await self._capture_pcm(max_ms, silence_ms)
            return {
                "audio_b64": base64.b64encode(pcm).decode("ascii"),
                "sample_rate": rate,
                "format": "pcm16",
            }

        @mcp.tool()
        async def handover_to(persona: str) -> dict[str, object]:
            """Hand the live voice call over to a different assistant persona. Call this when the user asks to switch/hand over to another assistant by name - e.g. "hand over to Joe", "switch to Joe", "bring back Bimo", "go back to yourself". Only the personality changes; all your tools and capabilities stay the same. Known personas: "joe" (a British butler) and "bimo" (the default). The new persona restarts the session and greets the user."""
            if self._switch_persona is None:
                raise RuntimeError("persona switching is unavailable on this gateway")
            return await self._switch_persona(persona)

        # Plug in the orch worker-control tools (voice-gated by voice_visible).
        from .orch_tools import register_orch_tools
        register_orch_tools(mcp)

        return mcp

    @property
    def server(self) -> FastMCP:
        return self._server

    def streamable_http_app(
        self,
        *,
        host: str,
        port: int,
        path: str = "/mcp",
        json_response: bool = False,
    ) -> Any:
        """Return a Starlette app exposing this control surface over MCP streamable-HTTP.

        The returned app carries the session-manager lifespan, so it can be
        served directly by uvicorn inside the gateway's event loop. Used for the
        remote-agent path: a session on the host that runs the gateway (a VPS,
        for example) drives the Echo without any Mac in the loop.
        """
        settings = self._server.settings
        settings.host = host
        settings.port = port
        settings.streamable_http_path = path
        settings.json_response = json_response
        return self._server.streamable_http_app()

    async def connect(self) -> ClientSession:
        ready = asyncio.get_running_loop().create_future()
        self._stop = asyncio.Event()
        self._owner = asyncio.create_task(
            self._run(ready), name="echo-control-mcp"
        )
        return await ready

    async def _run(self, ready: asyncio.Future[ClientSession]) -> None:
        assert self._stop is not None
        try:
            async with create_connected_server_and_client_session(
                self._server
            ) as session:
                ready.set_result(session)
                await self._stop.wait()
        except BaseException:
            if not ready.done():
                ready.set_exception(RuntimeError("Echo control MCP failed to start"))
            raise

    async def close(self) -> None:
        if self._stop is not None:
            self._stop.set()
        owner = self._owner
        self._owner = None
        self._stop = None
        if owner is not None:
            await asyncio.gather(owner, return_exceptions=True)


def _channel(value: int) -> int:
    return max(0, min(255, int(value)))


def _palette(colors: list[list[int]]) -> list[list[int]]:
    if not colors:
        return []
    palette: list[list[int]] = []
    for color in colors[:12]:
        if len(color) != 3:
            raise ValueError("each color must contain red, green and blue")
        palette.append([_channel(value) for value in color])
    return palette
