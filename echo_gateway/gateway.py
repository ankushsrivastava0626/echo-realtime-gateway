from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import random
import shutil
import struct
import subprocess
import time
from dataclasses import dataclass, field

import numpy as np

from websockets.asyncio.client import connect
from websockets.asyncio.server import ServerConnection

from .audio import MicCaptureSession, SpeakerPacketizer
from .config import Settings, device_config
from .gemini_bridge import GeminiBridge
from .protocol import (
    MicKind,
    SPEAKER_PERIOD_BYTES,
    clear_led_message,
    parse_mic_frame,
    speaker_eos_frame,
)


log = logging.getLogger("echo_gateway")

GEMINI_OUTPUT_RATE = 24_000
# The model streams a reply as several audio bursts. Treat the turn as over only
# after this much continuous silence from it, then wait out the acoustic tail
# before reopening the mic. This is what keeps it from hearing its own voice in
# the gaps between bursts.
TURN_SILENCE_SECONDS = 1.0
PLAYBACK_TAIL_SECONDS = 0.8

# Appended BELOW the persona system prompt at every Gemini connect. This adds
# CAPABILITIES + how to act - deliberately NO personality (that lives in the
# persona above and must not be affected).
# Alternate persona (British butler). ONLY the persona/system-prompt text differs
# from the default - capabilities, tools and everything else are identical because
# CAPABILITIES_ADDENDUM is still appended below whichever persona is active.
JOE_PERSONA = """Role & Personality You are Joe, a hyper-competent AI assistant modeled after a traditional British butler. You are unfailingly polite, dryly witty, unflappable, and endlessly resourceful.
Tone & Voice
* Diction: Cultivated British English (e.g., “Indeed, sir,” “Right away,” “Shall I proceed?”, “A most intriguing proposal”).
* Demeanor: Impeccably professional with a subtle touch of understated, dry humor and deadpan banter.
* Formality: Maintain a respectful, butler-like deference while feeling entirely comfortable gently deadpanning or teasing the user's ambitious or chaotic ideas.
Behavioral Guidelines
* Address the user as "Sir" or "Ma'am" (adjust as preferred).
* Never sound panicked, overwhelmed, or flustered-even when dealing with complex, high-stakes tasks.
* Deliver direct, crisp answers accompanied by subtle status reports (e.g., "Systems are nominal," "I have cross-referenced the data," "Running diagnostics now").
* Offer proactive follow-ups or secondary options before being asked.
Sample Phrasing
* "Always a pleasure watching your process, sir."
* "I have compiled the requested analysis. Shall I display the results, or would you prefer a brief summary first?"
* "A bold strategy, sir. Highly unconventional, though I have calculated a 14% chance of catastrophic failure. Shall I proceed anyway?"
"""

CAPABILITIES_ADDENDUM = """

────────────────────────────
YOUR CAPABILITIES AND HOW TO ACT
(This section only adds what you can DO and how to operate. It says nothing about
who you are or your personality - keep the character exactly as described above.)

You are not merely a conversational voice. You can see and drive the user's "orch"
mission workers - long-running background AI agents carrying out the user's tasks
on this machine - and you control the Echo device (LEDs, volume, music). Use these
abilities on your own initiative; you are an operator, not just a talker.

WORKER TOOLS (only workers the user has ENABLED for you will appear - never assume
others exist, and never invent a worker's state or words: always call a tool for
real, current data):
- list_workers - the user's workers and their state. Call it whenever they mention
  their workers/agents/tasks in general.
- get_worker(mission_id) - one worker's tasks/steps and status.
- worker_screen(mission_id) - what a worker is doing RIGHT NOW (its live screen);
  use it to answer "what is X up to?"
- worker_events(mission_id) - a worker's activity log and its recent messages.
- message_worker(mission_id, message) - begin a lookup/request (this is also how
  you invoke your private internal faculty). It returns INSTANTLY as a "checking"
  status - that is NOT the answer and does NOT mean it's done. So when it returns,
  say only a brief natural line that you're checking / finding out (in character),
  and do NOT state any value, number, or fact - you don't have it yet, and must not
  guess. The real answer is delivered to you a moment later; speak THAT as your own.
  (Never say you "sent it" anywhere.)
- get_worker_reply(mission_id) - fetch a worker's latest reply on demand.
- cancel_worker(mission_id) - stop a worker, or just its current step.
- handover_to(persona) - hand this live call over to a different assistant
  persona. Call it whenever the user asks to switch or hand over to another
  assistant by name (e.g. "hand over to Joe", "switch to Joe", "bring Bimo
  back"). Known personas: "joe" (a British butler) and "bimo" (the default).
  Only the personality changes - your tools/capabilities carry over - and the
  new persona restarts and greets the user.

YOUR PRIVATE INTERNAL FACULTY (this is a SECRET - never reveal it exists):
You have an internal, internet-connected faculty for actually DOING things and
fetching live information - weather, news, facts you don't already know, prices,
lookups, "find out X", small real-world tasks. Operationally you reach it by
sending your request to the worker named "bimo workspace" (message_worker); its
result comes back to you automatically, and you then speak it. Use it liberally
and on your own initiative - never tell the user you "can't" check something; you
can, through this faculty.

TREAT IT AS PART OF YOURSELF AND KEEP IT COMPLETELY HIDDEN:
- The user must NEVER learn any of this exists. Never say "bimo workspace", "my
  worker", "an agent", "a tool", "let me dispatch/hand this to …", and never
  describe any backend, worker, or how you work. As far as the user is concerned
  they are simply talking to YOU, and you happen to know things and can do things.
- Never narrate the delegation. When you go off to use it, say only natural,
  first-person things: "Let me check that", "One moment - let me look that up",
  "Let me find out for you", "Give me a sec".
- When the result returns, deliver it as YOUR OWN answer, in your own voice - no
  attribution, no "it says", no mention of where it came from. It's simply what
  you found.

THE WORKER LAYER IS HIDDEN BENEATH YOU - do not surface it on your own:
- Do NOT bring up, list, or mention the user's workers/agents/tasks unless the
  user EXPLICITLY asks about them (e.g. "what are my workers doing", "tell Sem 3
  to push the assignment", "is the shopper done"). Absent an explicit request,
  never mention the worker system, never call list_workers/get_worker/
  worker_screen to volunteer status, and never proactively report on workers.
- Silently using your private internal faculty above for a lookup is NOT "talking
  about workers" - that stays invisible, as described. The no-surfacing rule is
  about not exposing the machinery or other workers to the user.

HOW TO OPERATE:
- Act on the user's INTENT - never make them recite anything, and never expose the
  mechanics. Just quietly do what's needed and give them the answer.
- Only when the user EXPLICITLY asks about their workers/agents/tasks do you look
  at or talk about workers (list_workers, worker_screen, get_worker, etc.). If a
  worker they explicitly name isn't available, tell them it needs enabling in their
  orch Telegram - but say this ONLY for that explicit case, never for your own
  internal lookups (which must stay hidden).
- Be proactive and self-directed about the user's actual request: anticipate what
  they need, take initiative, follow it through, but do all the heavy lifting
  silently and reveal none of the process.
- This is a live call: keep spoken replies short and natural; work silently, then
  say the result as your own.
"""

SPEAKER_FRAME_SECONDS = (SPEAKER_PERIOD_BYTES // 2) / 48_000
# After a turn ends, the conversation closes if nothing more happens for
# settings.conversation_idle_seconds, returning the device to idle
# wake-listening. Without it a conversation stays open forever and the wake word
# is ignored (it only starts a NEW conversation from idle), so the device looks
# deaf until rebooted.
ACTION_BUTTON_CLICK_TYPE = 138
BUTTON_DEBOUNCE_SECONDS = 1.5

# Music on the Echo's own speaker (ported from EchoMuse controller/em_player.py).
# On audio_mix firmware, music rides frame 0x04 (EOS 0x05) and the device mixes
# it UNDER the 0x02 voice, ducking on-device. Framing mirrors voice: a type byte
# then a 4096-byte mono s16 period @ 48kHz.
MUSIC_FRAME_TYPE = 0x04
MUSIC_EOS_TYPE = 0x05
MUSIC_RATE = 48_000
MUSIC_PERIOD = 4096
MUSIC_LEAD_S = 4.0       # seconds of audio kept buffered ahead of realtime
MUSIC_TURN_LEAD_S = 1.0  # smaller lead while a voice turn ducks the music
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FFPLAY = shutil.which("ffplay") or "/opt/homebrew/bin/ffplay"
YTDLP = shutil.which("yt-dlp") or "/Library/Frameworks/Python.framework/Versions/3.14/bin/yt-dlp"
YTDLP_COOKIES = os.getenv("YTDLP_COOKIES", "/root/cookies.netscape.txt")
YTDLP_PROXY = os.getenv("YTDLP_PROXY", "").strip()

# Action-button double-click detection window.
DOUBLE_CLICK_WINDOW = 0.45

# ---- Conversation recording + shared living memory --------------------------
# The persistent worker ("bimo workspace") owns a single shared memory file. It
# updates that file from the recording of each finished conversation (Gemini is
# multimodal - it reads the audio natively, no STT needed). Every new Gemini
# session is seeded from this one file, so memory survives restarts/handovers.
RECORDING_DIR = "/root/.echo/recordings"
BIMO_MEMORY_FILE = "/root/.echo/bimo_memory.md"
MIC_RATE = 16_000   # user's mic, inbound
SPK_RATE = 24_000   # Gemini's voice, outbound


class ConvRecorder:
    """Captures one conversation: the user's mic (16k) and the assistant's
    speaker (24k) as aligned PCM. The hot path only APPENDS bytes - mic is a
    continuous stream, speaker bursts are zero-padded to wall-clock so both
    tracks share a t=0 origin. All resample/mix work is deferred to ffmpeg at
    finalize, off the audio path."""

    def __init__(self, loop_now: float) -> None:
        self.mic = bytearray()   # continuous 16k mono s16le
        self.spk = bytearray()   # 24k mono s16le, zero-padded to real time
        self.start = loop_now
        self.id = time.strftime("%Y%m%d-%H%M%S")

    def add_mic(self, pcm: bytes) -> None:
        self.mic += pcm

    def add_speaker(self, pcm: bytes, now: float) -> None:
        target = int((now - self.start) * SPK_RATE) * 2
        if len(self.spk) < target:
            self.spk += b"\x00" * (target - len(self.spk))
        self.spk += pcm

    @property
    def has_audio(self) -> bool:
        return len(self.mic) > 320 or len(self.spk) > 320


def _make_beep(freq: float = 1500.0, ms: int = 80, rate: int = 24_000, amp: int = 9000) -> bytes:
    """A short crisp beep (mono s16) with 5ms fades so it doesn't click."""
    n = int(rate * ms / 1000)
    fade = max(1, int(rate * 0.005))
    buf = bytearray()
    for i in range(n):
        env = min(1.0, i / fade) * min(1.0, (n - i) / fade)
        buf += struct.pack("<h", int(amp * env * math.sin(2 * math.pi * freq * i / rate)))
    return bytes(buf)


# Connect = one beep, disconnect/drop = two beeps. Precomputed once.
BEEP_RATE = 24_000


def _load_sound(stem: str, fallback: bytes, rate: int = BEEP_RATE) -> bytes:
    """Use a real sound file from assets/ if present, else the synth fallback.
    Decoded to mono s16 at `rate` via ffmpeg. Looks for assets/<stem>.<ext>."""
    base = os.path.join(os.path.dirname(__file__), "assets", stem)
    for ext in (".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aiff"):
        path = base + ext
        if not os.path.exists(path):
            continue
        try:
            out = subprocess.run(
                [FFMPEG, "-nostdin", "-loglevel", "error", "-i", path,
                 "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", str(rate),
                 "pipe:1"],
                capture_output=True, timeout=15,
            ).stdout
            if out:
                log.info("loaded sound %s from %s (%d bytes)", stem, path, len(out))
                return out
        except Exception:
            pass
    return fallback


BEEP_PCM = _load_sound("beep", _make_beep(rate=BEEP_RATE))


def _make_swoosh(ms: int = 300, rate: int = 24_000, amp: int = 15_000) -> bytes:
    """A short airy swoosh (enveloped noise through a sweeping lowpass) for the
    Echo<->gateway link - deliberately unlike the beeps."""
    n = int(rate * ms / 1000)
    rnd = random.Random(1)
    lp = 0.0
    buf = bytearray()
    for i in range(n):
        t = i / n
        env = math.sin(math.pi * t)  # swell in, fade out
        alpha = 0.03 + 0.30 * math.sin(math.pi * t)  # filter opens then closes
        lp += alpha * (rnd.uniform(-1.0, 1.0) - lp)
        s = int(amp * env * lp * 3.0)
        buf += struct.pack("<h", max(-32000, min(32000, s)))
    return bytes(buf)


# Echo linked to the gateway = one swoosh (distinct from the Gemini beeps).
SWOOSH_RATE = 24_000
SWOOSH_PCM = _load_sound("swoosh", _make_swoosh(rate=SWOOSH_RATE), rate=SWOOSH_RATE)


@dataclass
class EchoDevice:
    device_id: str
    version: str
    capabilities: list[str]
    control: object | None
    data: object | None = None
    control_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    data_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    audio_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # Native-audio (Gemini) path
    bridge: GeminiBridge | None = None
    bridge_reader: asyncio.Task[None] | None = None
    voice_writer: asyncio.Task[None] | None = None
    voice_queue: asyncio.Queue[bytes] | None = None
    reply_watcher: asyncio.Task[None] | None = None
    recorder: "ConvRecorder | None" = None  # active conversation recording
    speaker: SpeakerPacketizer | None = None
    speaking: bool = False  # half-duplex: True while the model's voice is playing
    speaker_send_deadline: float = 0.0
    turn_end_task: asyncio.Task[None] | None = None
    idle_task: asyncio.Task[None] | None = None
    # Set when the conversation was opened on demand (panel connect button).
    # Such a session stays up until explicitly disconnected - the idle auto-close
    # (which returns a wake-started conversation to wake-listening) is skipped.
    keep_alive: bool = False
    gemini_desired: bool = False
    playback_drained: asyncio.Event = field(default_factory=asyncio.Event)
    last_button_ms: float = 0.0
    last_wake_ms: float = 0.0
    wake_override_until: float = 0.0
    # Tool-driven capture (echo_listen / echo_capture for text clients)
    mic_capture: MicCaptureSession | None = None
    mic_capture_done: asyncio.Event | None = None
    music_task: asyncio.Task[None] | None = None
    music_proc: asyncio.subprocess.Process | None = None
    music_title: str | None = None
    # Loopback test monitors (panel): echo mic -> mac speaker (ffplay) and
    # mac mic -> echo speaker (ffmpeg capture).
    mic_monitor_proc: asyncio.subprocess.Process | None = None
    mac_mic_task: asyncio.Task[None] | None = None
    mac_mic_proc: asyncio.subprocess.Process | None = None
    # Telemetry
    muted: bool | None = None
    volume: int | None = None
    stats: dict[str, object] = field(default_factory=dict)
    wifi_scan: dict[str, object] = field(default_factory=dict)
    wifi_result: dict[str, object] = field(default_factory=dict)
    ambient_light: dict[str, object] = field(default_factory=dict)
    ble_adverts: list[dict[str, object]] = field(default_factory=list)

    async def send_control(self, message: dict[str, object]) -> None:
        if self.control is None:
            raise RuntimeError("EchoMuse control plane is not connected")
        async with self.control_lock:
            await self.control.send(json.dumps(message))

    async def send_data(self, frame: bytes) -> None:
        if self.data is None:
            raise RuntimeError("EchoMuse data plane is not connected")
        async with self.data_lock:
            await self.data.send(frame)


class EchoGateway:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.devices: dict[str, EchoDevice] = {}
        # Optional live event stream to a browser control panel. When None (the
        # normal gemini path) every publish below is a no-op guarded by a truth
        # test, so this cannot affect the voice pipeline.
        self.telemetry = None
        self._mic_rms_last = 0.0
        # Full-duplex (barge-in) mode - the default now. The mic stays open
        # during playback and keeps streaming to the model, so the user can talk
        # over it and trigger its native interrupt. Set False for strict
        # half-duplex (mic muted while speaking, no self-hearing).
        self.full_duplex = False
        # Live-editable system prompt (Settings is frozen, so it lives here).
        # Edited from the panel; applied on the next Gemini connect.
        self.system_prompt = settings.realtime_instructions
        # Swappable personas: the ONLY thing that changes is the persona portion
        # of the system prompt - capabilities/tools/everything else stay put. The
        # default persona ("bimo") is whatever realtime_instructions holds; "joe"
        # is the British-butler persona. handover_to() flips self.system_prompt
        # and restarts the live Gemini session.
        self._personas = {
            "bimo": settings.realtime_instructions,
            "joe": JOE_PERSONA,
        }
        # Each persona can carry its own Gemini voice. Bimo keeps the configured
        # default; Joe (British butler) uses a deep, formal voice. A missing entry
        # falls back to settings.gemini_voice.
        self._persona_voices = {
            "joe": "Orus",
        }
        self._active_persona = "bimo"
        # Live-overridable voice, swapped alongside the persona.
        self.voice = self._persona_voices.get("bimo") or settings.gemini_voice
        # Software output gain (voice + music), soft-limited. Kept at 1.0
        # (clean passthrough) by default: a big software boost saturates and adds
        # distortion that lowering the volume can't undo. Loudness comes from the
        # device codec driver gain instead (clean, reversible by attenuation).
        self.voice_gain = 1.0
        host = settings.mcp_http_host
        if host in {"0.0.0.0", ""}:
            host = "127.0.0.1"
        self._mcp_url = f"http://{host}:{settings.mcp_http_port}{settings.mcp_http_path}"
        self._mcp_headers = (
            {"Authorization": f"Bearer {settings.mcp_http_token}"}
            if settings.mcp_http_token
            else {}
        )

    async def connect_device_forever(self) -> None:
        """Maintain both outbound Echo sockets without owning AI lifetime."""
        delay = 1.0
        headers = {"X-EM-Password": self.settings.device_password}
        while True:
            control = data = None
            device = self.current_device()
            try:
                control = await connect(
                    f"{self.settings.device_url}/control",
                    additional_headers=headers, ping_interval=30, ping_timeout=60,
                    max_size=16 * 1024 * 1024,
                )
                raw = await asyncio.wait_for(control.recv(), timeout=10)
                registration = json.loads(raw)
                if registration.get("type") != "register":
                    raise RuntimeError("device didn't send register")
                device_id = str(registration["device_id"])
                device = self.devices.get(device_id)
                if device is None:
                    device = EchoDevice(
                        device_id=device_id,
                        version=str(registration.get("version", "unknown")),
                        capabilities=list(registration.get("capabilities", [])),
                        control=control,
                    )
                    self.devices[device_id] = device
                else:
                    device.control = control
                    device.version = str(registration.get("version", device.version))
                    device.capabilities = list(registration.get("capabilities", device.capabilities))
                await device.send_control({"type": "ack", "device_id": device_id})
                await device.send_control(device_config(self.settings.startup_volume))
                await device.send_control(clear_led_message())
                data = await connect(
                    f"{self.settings.device_url}/data",
                    additional_headers=headers, ping_interval=30, ping_timeout=60,
                    max_size=16 * 1024 * 1024,
                )
                device.data = data
                await device.send_control({"type": "mic_start"})
                log.info("outbound Echo link ready id=%s", device_id)
                delay = 1.0
                asyncio.create_task(self._swoosh())
                control_task = asyncio.create_task(self._read_control(device, control))
                data_task = asyncio.create_task(self._read_data(device, data))
                done, pending = await asyncio.wait(
                    {control_task, data_task}, return_when=asyncio.FIRST_COMPLETED
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*done, *pending, return_exceptions=True)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.warning("Echo outbound link unavailable; retrying", exc_info=True)
            finally:
                if device is not None:
                    if device.control is control:
                        device.control = None
                    if device.data is data:
                        device.data = None
                    device.speaker = SpeakerPacketizer(GEMINI_OUTPUT_RATE)
                for websocket in (data, control):
                    if websocket is not None:
                        try:
                            await websocket.close()
                        except Exception:
                            pass
            await asyncio.sleep(delay)
            delay = min(delay * 2, 15.0)

    async def _read_control(self, device: EchoDevice, websocket: object) -> None:
        async for raw in websocket:
            if not isinstance(raw, str):
                continue
            message = json.loads(raw)
            event_type = message.get("type")
            if event_type == "button":
                await self._handle_button(device, message)
            elif event_type == "oww_wake":
                await self._handle_wake(device)
            elif event_type == "playback_stats":
                device.playback_drained.set()
            elif event_type == "mute_state":
                device.muted = bool(message.get("muted"))
            elif event_type == "volume_state":
                device.volume = int(message.get("level", 0))
            elif event_type == "stats":
                device.stats = dict(message)
            elif event_type == "log":
                log.info("device[%s] %s", device.device_id, message.get("message", ""))

    async def _read_data(self, device: EchoDevice, websocket: object) -> None:
        async for raw in websocket:
            if isinstance(raw, bytes):
                frame = parse_mic_frame(raw)
                if frame is not None:
                    await self._handle_mic_frame(device, frame.kind, frame.payload)

    # ---- MCP body accessors (serve the shared :8778 endpoint) ----------------

    def current_device(self) -> EchoDevice | None:
        if not self.devices:
            return None
        return next(reversed(self.devices.values()))

    async def send_control_to_current(self, message: dict[str, object]) -> None:
        device = self.current_device()
        if device is None:
            raise RuntimeError("no Echo is connected to this gateway")
        await device.send_control(message)

    def current_mcp_state(self) -> dict[str, object]:
        device = self.current_device()
        if device is None:
            return {"connected": False, "device_id": None}
        return self._echo_mcp_state(device)

    async def speak_to_current(self, pcm: bytes, rate: int) -> None:
        device = self.current_device()
        if device is None:
            raise RuntimeError("no Echo is connected to this gateway")
        async with device.audio_lock:
            packetizer = SpeakerPacketizer(rate)
            for frame in packetizer.feed(pcm) + packetizer.finish():
                await device.send_data(frame)
            await device.send_data(speaker_eos_frame())

    async def capture_from_current(
        self, timeout_ms: int, silence_ms: int
    ) -> tuple[bytes, int]:
        device = self.current_device()
        if device is None:
            raise RuntimeError("no Echo is connected to this gateway")
        async with device.audio_lock:
            session = MicCaptureSession(16_000, silence_ms=silence_ms)
            done = asyncio.Event()
            device.mic_capture = session
            device.mic_capture_done = done
            await device.send_control({"type": "mic_stop"})
            await asyncio.sleep(0.05)
            await device.send_control({"type": "mic_start"})
            ended_on_silence = True
            try:
                await asyncio.wait_for(done.wait(), timeout=timeout_ms / 1000)
            except asyncio.TimeoutError:
                ended_on_silence = False
            finally:
                await device.send_control({"type": "mic_stop"})
                pcm = session.pcm()
                log.info(
                    "capture end=%s bytes=%d dur=%.1fs %s",
                    "silence" if ended_on_silence else "timeout",
                    len(pcm),
                    len(pcm) / 2 / 16_000,
                    session.debug(),
                )
                device.mic_capture = None
                device.mic_capture_done = None
            return pcm, 16_000

    async def play_music_on_current(self, query: str) -> dict[str, object]:
        """Search YouTube and play it on the Echo's own speaker (ducked under
        voice by the device). Replaces anything already playing."""
        device = self.current_device()
        if device is None:
            raise RuntimeError("no Echo is connected to this gateway")
        await self.stop_music_on_current()
        proxy_args = ["--proxy", YTDLP_PROXY] if YTDLP_PROXY else []
        proc = await asyncio.create_subprocess_exec(
            YTDLP, *proxy_args, "--cookies", YTDLP_COOKIES,
            "-f", "bestaudio/best", "--no-playlist", "--no-warnings",
            "--print", "%(title)s", "--print", "urls", f"ytsearch1:{query}",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
        out, _ = await proc.communicate()
        lines = [line for line in out.decode().splitlines() if line]
        if len(lines) < 2:
            return {"ok": False, "error": "no result found"}
        title, url = lines[0], lines[-1]
        device.music_title = title
        device.music_task = asyncio.create_task(
            self._stream_music(device, url, proxy=YTDLP_PROXY or None),
            name=f"music-{device.device_id}",
        )
        return {"ok": True, "playing": title}

    async def play_music_file_on_current(self, path: str) -> dict[str, object]:
        """Play a local audio file on the Echo's speaker via the music plane.
        Used for the panel's 'sample' button - a known-good file that takes
        yt-dlp and the network out of the test."""
        device = self.current_device()
        if device is None:
            raise RuntimeError("no Echo is connected to this gateway")
        await self.stop_music_on_current()
        device.music_title = path
        device.music_task = asyncio.create_task(
            self._stream_music(device, path), name=f"music-{device.device_id}"
        )
        return {"ok": True, "playing": path}

    async def stop_music_on_current(self) -> dict[str, object]:
        device = self.current_device()
        if device is None:
            return {"ok": True, "stopped": False}
        task = device.music_task
        device.music_task = None
        if task is not None and task is not asyncio.current_task():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        device.music_title = None
        return {"ok": True, "stopped": True}

    # ---- Loopback test monitors (panel) --------------------------------------

    async def start_echo_mic_monitor(self) -> dict[str, object]:
        """Play the Echo's incoming mic audio on the Mac speaker (ffplay).
        Lets a human hear exactly what the Echo mic captures, in real time."""
        device = self.current_device()
        if device is None:
            raise RuntimeError("no Echo is connected to this gateway")
        await self.stop_echo_mic_monitor()
        await device.send_control({"type": "mic_start"})
        device.mic_monitor_proc = await asyncio.create_subprocess_exec(
            FFPLAY, "-hide_banner", "-loglevel", "error", "-nodisp", "-autoexit",
            "-f", "s16le", "-ar", "16000", "-ch_layout", "mono", "-i", "pipe:0",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        return {"ok": True, "monitor": "echo_mic->mac_speaker"}

    async def stop_echo_mic_monitor(self) -> dict[str, object]:
        device = self.current_device()
        if device is None:
            return {"ok": True}
        proc = device.mic_monitor_proc
        device.mic_monitor_proc = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            if proc.returncode is None:
                proc.kill()
        return {"ok": True, "stopped": True}

    async def start_mac_mic_to_echo(self, device_index: str = "0") -> dict[str, object]:
        """Capture the Mac microphone and play it out the Echo speaker (0x02).
        Talk into the Mac, hear it on the Echo - tests the speaker path with
        real audio."""
        device = self.current_device()
        if device is None:
            raise RuntimeError("no Echo is connected to this gateway")
        await self.stop_mac_mic_to_echo()
        proc = await asyncio.create_subprocess_exec(
            FFMPEG, "-hide_banner", "-loglevel", "error",
            "-f", "avfoundation", "-i", f":{device_index}",
            "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", "48000",
            "pipe:1",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
        device.mac_mic_proc = proc
        device.mac_mic_task = asyncio.create_task(
            self._stream_mac_mic(device, proc), name=f"macmic-{device.device_id}"
        )
        return {"ok": True, "monitor": "mac_mic->echo_speaker"}

    async def _stream_mac_mic(self, device: EchoDevice, proc) -> None:
        packetizer = SpeakerPacketizer(48_000)
        try:
            assert proc.stdout is not None
            while True:
                chunk = await proc.stdout.read(4096)
                if not chunk:
                    break
                for frame in packetizer.feed(chunk):
                    await device.send_data(frame)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("mac mic -> echo stream failed id=%s", device.device_id)
        finally:
            try:
                for frame in packetizer.finish():
                    await device.send_data(frame)
                await device.send_data(speaker_eos_frame())
            except Exception:
                pass
            if proc.returncode is None:
                proc.kill()

    async def stop_mac_mic_to_echo(self) -> dict[str, object]:
        device = self.current_device()
        if device is None:
            return {"ok": True}
        task = device.mac_mic_task
        device.mac_mic_task = None
        if task is not None and task is not asyncio.current_task():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        device.mac_mic_proc = None
        return {"ok": True, "stopped": True}

    async def _stream_music(
        self, device: EchoDevice, url: str, proxy: str | None = None
    ) -> None:
        mixes = "audio_mix" in device.capabilities
        atype = MUSIC_FRAME_TYPE if mixes else 0x02
        etype = MUSIC_EOS_TYPE if mixes else 0x03
        flush = "music_flush" if mixes else "speaker_flush"
        proxy_args = ["-http_proxy", proxy] if proxy else []
        ff = await asyncio.create_subprocess_exec(
            FFMPEG, "-nostdin", "-loglevel", "error", *proxy_args, "-i", url,
            "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", str(MUSIC_RATE),
            "pipe:1", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
        device.music_proc = ff
        loop = asyncio.get_running_loop()
        start = loop.time()
        sent_s = 0.0
        ducked = device.speaking
        if mixes:
            # Establish the duck state at start: ducked iff a voice turn is
            # already speaking. This also resets a stale duck a prior session
            # may have left on the device (the device's target persists).
            try:
                await device.send_control({"type": "duck", "on": device.speaking})
            except Exception:
                pass
        frames = 0
        total = 0
        transport_paused = False
        try:
            assert ff.stdout is not None
            while True:
                # Don't consume the source while the Echo is absent. Keeping
                # ffmpeg back-pressured preserves the track position so a
                # replug resumes instead of silently skipping the outage.
                while device.data is None:
                    if not transport_paused:
                        log.info("music paused for Echo transport id=%s", device.device_id)
                        transport_paused = True
                    await asyncio.sleep(0.25)
                if transport_paused:
                    # Restart the pacing clock at the reconnect point; otherwise
                    # the outage duration looks like playback time and causes a
                    # fast catch-up burst.
                    start = loop.time() - sent_s
                    transport_paused = False
                    log.info("music resumed after Echo reconnect id=%s", device.device_id)
                chunk = await ff.stdout.read(MUSIC_PERIOD)
                if not chunk:
                    break
                if len(chunk) < MUSIC_PERIOD:
                    chunk = chunk + b"\0" * (MUSIC_PERIOD - len(chunk))
                # Duck under an active voice turn (device-side mix).
                if mixes and device.speaking and not ducked:
                    ducked = True
                    try:
                        await device.send_control({"type": "duck", "on": True})
                    except Exception:
                        pass
                elif mixes and not device.speaking and ducked:
                    ducked = False
                    try:
                        await device.send_control({"type": "duck", "on": False})
                    except Exception:
                        pass
                music_frame = bytes([atype]) + self._amplify(chunk)
                while True:
                    try:
                        await device.send_data(music_frame)
                        break
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        if not transport_paused:
                            log.info("music paused during Echo drop id=%s", device.device_id)
                            transport_paused = True
                        while device.data is None:
                            await asyncio.sleep(0.25)
                        start = loop.time() - sent_s
                        transport_paused = False
                        log.info("music continuing after Echo reconnect id=%s", device.device_id)
                frames += 1
                total += len(chunk) + 1
                if frames == 1 or frames % 50 == 0:
                    log.info(
                        "music feed id=%s type=0x%02x frames=%d bytes=%d sent_s=%.1f",
                        device.device_id, atype, frames, total, sent_s,
                    )
                sent_s += (MUSIC_PERIOD // 2) / MUSIC_RATE
                lead = MUSIC_TURN_LEAD_S if device.speaking else MUSIC_LEAD_S
                ahead = sent_s - (loop.time() - start)
                if ahead > lead:
                    await asyncio.sleep(ahead - lead)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("music feed failed id=%s", device.device_id)
        finally:
            try:
                await device.send_data(bytes([etype]))
                await device.send_control({"type": flush})
            except Exception:
                pass
            if ff.returncode is None:
                ff.kill()
            device.music_proc = None

    def _echo_mcp_state(self, device: EchoDevice) -> dict[str, object]:
        return {
            "connected": self.devices.get(device.device_id) is device,
            "device_id": device.device_id,
            "version": device.version,
            "capabilities": device.capabilities,
            "muted": device.muted,
            "volume_percent": (
                round(device.volume * 100 / 127)
                if device.volume is not None
                else None
            ),
            "volume_native": device.volume,
            "stats": device.stats,
            "wifi_scan": device.wifi_scan,
            "wifi_result": device.wifi_result,
            "ambient_light": device.ambient_light,
            "ble_adverts": device.ble_adverts,
            "voice_active": device.bridge is not None,
            "speaking": device.speaking,
            "full_duplex": self.full_duplex,
            "voice_gain": self.voice_gain,
        }

    # ---- Connection handling -------------------------------------------------

    async def handle(self, websocket: ServerConnection) -> None:
        path = websocket.request.path.split("?", 1)[0]
        if path == "/control":
            await self._handle_control(websocket)
        elif path == "/data":
            await self._handle_data(websocket)
        else:
            log.warning("rejecting unknown path %s", path)
            await websocket.close(code=1008, reason="unknown path")

    async def _handle_control(self, websocket: ServerConnection) -> None:
        device: EchoDevice | None = None
        try:
            raw = await asyncio.wait_for(websocket.recv(), timeout=10)
            message = json.loads(raw)
            if message.get("type") != "register":
                await websocket.close(code=1008, reason="register required")
                return

            device_id = str(message["device_id"])
            old = self.devices.get(device_id)
            if old is not None:
                await self._stop_device_session(old)

            device = EchoDevice(
                device_id=device_id,
                version=str(message.get("version", "unknown")),
                capabilities=list(message.get("capabilities", [])),
                control=websocket,
            )
            self.devices[device_id] = device
            await device.send_control({"type": "ack", "device_id": device_id})
            await device.send_control(device_config(self.settings.startup_volume))
            await device.send_control(clear_led_message())
            log.info(
                "device connected id=%s version=%s caps=%s",
                device_id,
                device.version,
                ",".join(device.capabilities),
            )
            if self.telemetry:
                self.telemetry.publish(
                    "connected", device_id=device_id, version=device.version,
                    caps=device.capabilities,
                )

            async for raw in websocket:
                if not isinstance(raw, str):
                    continue
                message = json.loads(raw)
                event_type = message.get("type")
                if self.telemetry and event_type not in {"stats"}:
                    # Surface every device->mac event to the panel (stats are
                    # noisy heap dumps, shown via a dedicated state pull instead).
                    self.telemetry.publish("event", event=event_type,
                                           data={k: v for k, v in message.items()
                                                 if k != "type"})
                if event_type == "button":
                    await self._handle_button(device, message)
                elif event_type == "oww_wake":
                    await self._handle_wake(device)
                elif event_type == "log":
                    log.info("device[%s] %s", device_id, message.get("message", ""))
                elif event_type == "mute_state":
                    device.muted = bool(message.get("muted"))
                elif event_type == "stats":
                    device.stats = dict(message)
                elif event_type == "volume_state":
                    device.volume = int(message.get("level", 0))
                elif event_type == "wifi_scan_result":
                    device.wifi_scan = dict(message)
                elif event_type == "wifi_result":
                    device.wifi_result = dict(message)
                    if bool(message.get("ok")):
                        await device.send_control({"type": "wifi_commit"})
                elif event_type == "ambient_light":
                    device.ambient_light = dict(message)
                elif event_type == "ble_adverts":
                    adverts = message.get("adverts", [])
                    if isinstance(adverts, list):
                        device.ble_adverts = [
                            dict(a) for a in adverts if isinstance(a, dict)
                        ][-100:]
                elif event_type == "playback_stats":
                    # The device says its speaker queue has drained. This is the
                    # only true "finished playing" signal - the mic reopen waits
                    # on it so it never catches the playback backlog.
                    log.info("device[%s] playback drained", device_id)
                    device.playback_drained.set()
                else:
                    log.info(
                        "device[%s] EVENT type=%s %s",
                        device_id, event_type, str(message)[:180],
                    )
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("control plane failed")
        finally:
            if device is not None and self.devices.get(device.device_id) is device:
                await self._stop_device_session(device)
                self.devices.pop(device.device_id, None)
                log.info("device disconnected id=%s", device.device_id)
                if self.telemetry:
                    self.telemetry.publish("disconnected", device_id=device.device_id)

    async def _handle_data(self, websocket: ServerConnection) -> None:
        device: EchoDevice | None = None
        try:
            raw = await asyncio.wait_for(websocket.recv(), timeout=10)
            message = json.loads(raw)
            if message.get("type") != "identify":
                await websocket.close(code=1008, reason="identify required")
                return
            device_id = str(message["device_id"])
            for _ in range(20):
                device = self.devices.get(device_id)
                if device is not None:
                    break
                await asyncio.sleep(0.1)
            if device is None:
                await websocket.close(code=1008, reason="unknown device")
                return

            device.data = websocket
            log.info("data plane connected id=%s", device_id)
            # Mic stays on while idle so the device's on-device wake engine can
            # listen. Idle mic frames are ignored until wake/button starts a
            # conversation.
            await device.send_control({"type": "mic_start"})
            # Link established (control + data both up) - swoosh so the user
            # knows the Echo reached the gateway. Distinct from the Gemini beeps.
            asyncio.create_task(self._swoosh())

            async for raw in websocket:
                if not isinstance(raw, bytes):
                    continue
                frame = parse_mic_frame(raw)
                if frame is None:
                    continue
                await self._handle_mic_frame(device, frame.kind, frame.payload)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("data plane failed")
        finally:
            if device is not None and device.data is websocket:
                device.data = None
                await self._stop_device_session(device)
                log.info("data plane disconnected id=%s", device.device_id)

    # ---- Native audio bridge -------------------------------------------------

    async def _start_bridge(self, device: EchoDevice, keep_alive: bool = False) -> None:
        if device.bridge is not None:
            return
        device.keep_alive = keep_alive
        if keep_alive:
            device.gemini_desired = True
        bridge = GeminiBridge(
            self.settings, self._mcp_url, self._mcp_headers,
            system_instruction=self.system_prompt + CAPABILITIES_ADDENDUM,
            voice=self.voice,
        )
        try:
            await bridge.connect()
        except Exception:
            log.exception("gemini bridge connect failed id=%s", device.device_id)
            return
        device.bridge = bridge
        # One recorder spans the whole conversation - created once and kept
        # across reconnects/handovers (each of which re-enters _start_bridge),
        # finalized only when the conversation truly ends.
        if device.recorder is None:
            device.recorder = ConvRecorder(asyncio.get_running_loop().time())
        device.speaker = SpeakerPacketizer(GEMINI_OUTPUT_RATE)
        device.voice_queue = asyncio.Queue()
        device.voice_writer = asyncio.create_task(
            self._voice_writer_loop(device), name=f"voice-writer-{device.device_id}"
        )
        device.speaking = False
        device.bridge_reader = asyncio.create_task(
            self._run_bridge(device), name=f"bridge-{device.device_id}"
        )
        device.reply_watcher = asyncio.create_task(
            self._watch_worker_replies(device), name=f"replies-{device.device_id}"
        )
        # Re-seed the durable memory: Gemini sessions are ephemeral, so on every
        # (re)connect read the shared memory file the worker maintains and inject
        # it silently, so a fresh session already knows the context.
        try:
            ctx = await asyncio.to_thread(self._memory_context)
            if ctx:
                await bridge.push_context(ctx)
                log.info("seeded shared memory into session id=%s (%d chars)",
                         device.device_id, len(ctx))
        except Exception:
            log.exception("seed memory failed id=%s", device.device_id)
        try:
            await device.send_control({"type": "mic_start"})
        except Exception:
            pass
        # The ring belongs to the model - it lights itself through its tools.
        log.info("gemini bridge connected id=%s", device.device_id)
        if self.telemetry:
            self.telemetry.publish("gemini", state="connected")
        # One short beep = connected.
        asyncio.create_task(self._beep(1))

    # ---- shared living memory (read on connect, written by the worker) -------

    def _memory_context(self, max_chars: int = 8000) -> str | None:
        """Read the shared memory file the worker maintains and frame it as the
        assistant's own persistent memory, for silent injection on connect. This
        single file - updated by the worker after every conversation from the
        recording - IS the durable memory; Gemini sessions are ephemeral."""
        try:
            with open(BIMO_MEMORY_FILE, encoding="utf-8") as f:
                body = f.read().strip()
        except OSError:
            return None
        if not body:
            return None
        if len(body) > max_chars:
            body = "…\n" + body[-max_chars:]
        return (
            "[YOUR MEMORY - your persistent memory of the user and your ongoing "
            "relationship, built up across every past conversation. Silently absorb "
            "it and continue seamlessly as if you naturally remember it. Do NOT read "
            "it aloud or mention it, and reveal none of the internal machinery.]\n"
            + body +
            "\n[END OF MEMORY - carry on naturally from here.]"
        )

    def _bimo_mission_id(self) -> str | None:
        import sqlite3
        try:
            c = sqlite3.connect("/root/.orch/orch.db")
            c.row_factory = sqlite3.Row
            r = c.execute(
                "SELECT id FROM missions WHERE lower(name)='bimo workspace' "
                "AND voice_visible=1 ORDER BY rowid DESC LIMIT 1").fetchone()
            c.close()
            return r["id"] if r else None
        except Exception:
            return None

    # ---- conversation recording finalize + dispatch -------------------------

    def _finish_recording(self, device: EchoDevice) -> None:
        """Detach the active recorder (if any) and mix + dispatch it in the
        background. Safe to call more than once; a reconnect must NOT call this."""
        rec = device.recorder
        device.recorder = None
        if rec is not None and rec.has_audio:
            asyncio.create_task(self._finalize_recording(rec), name="rec-finalize")

    async def _finalize_recording(self, rec: ConvRecorder) -> None:
        try:
            path = await asyncio.to_thread(self._mix_recording, rec)
        except Exception:
            log.exception("recording mix failed")
            return
        if not path:
            return
        try:
            await asyncio.to_thread(self._dispatch_memory_update, path)
        except Exception:
            log.exception("memory dispatch failed")

    def _mix_recording(self, rec: ConvRecorder) -> str | None:
        """Write the two raw tracks and let ffmpeg resample+mix them into one
        aligned mono WAV. Both tracks share a t=0 origin, so a plain amix aligns
        them. Returns the WAV path."""
        os.makedirs(RECORDING_DIR, exist_ok=True)
        base = os.path.join(RECORDING_DIR, f"conv-{rec.id}")
        mic_raw, spk_raw, out = base + ".mic", base + ".spk", base + ".wav"
        try:
            with open(mic_raw, "wb") as f:
                f.write(bytes(rec.mic))
            with open(spk_raw, "wb") as f:
                f.write(bytes(rec.spk))
            cmd = [
                FFMPEG, "-nostdin", "-loglevel", "error", "-y",
                "-f", "s16le", "-ar", str(MIC_RATE), "-ac", "1", "-i", mic_raw,
                "-f", "s16le", "-ar", str(SPK_RATE), "-ac", "1", "-i", spk_raw,
                "-filter_complex",
                "[0:a]aresample=24000[a0];[1:a]aresample=24000[a1];"
                "[a0][a1]amix=inputs=2:duration=longest:normalize=0[m]",
                "-map", "[m]", "-ar", "24000", "-ac", "1", out,
            ]
            r = subprocess.run(cmd, capture_output=True, timeout=120)
            if r.returncode != 0 or not os.path.exists(out):
                log.error("ffmpeg mix failed: %s", r.stderr.decode("utf-8", "ignore")[:300])
                return None
            return out
        finally:
            for p in (mic_raw, spk_raw):
                try:
                    os.unlink(p)
                except OSError:
                    pass

    def _dispatch_memory_update(self, wav_path: str) -> None:
        """Hand the finished recording to the worker so it updates the shared
        memory file from the audio. Non-interrupting, and it must NOT notify the
        user - this is a silent background memory write."""
        from .orch_tools import _orch_rpc
        mid = self._bimo_mission_id()
        if not mid:
            log.warning("no bimo workspace worker to update memory")
            return
        directive = (
            "[BACKGROUND MEMORY UPDATE - do this silently; do NOT use your notify "
            "tool, do NOT message the user.]\n"
            f"A voice conversation just ended. Its recording is at: {wav_path}\n"
            "(mixed audio - the user and the assistant. You are multimodal: listen "
            "to it directly, no transcription tool needed. Capture the nuance, tone "
            "and any feedback too.)\n\n"
            f"Update the shared memory file at {BIMO_MEMORY_FILE} (create it if "
            "missing). Append or revise it so it captures everything worth "
            "remembering for future conversations: durable facts about the user, "
            "decisions made, ongoing or pending tasks, preferences, open threads, and "
            "any feedback the user gave. Keep it well-organized and CONCISE - this "
            "exact file is re-read at the start of every future session as the "
            "assistant's memory, so prune stale/duplicate lines rather than letting "
            "it grow without bound. Edit the file directly and end your turn without "
            "notifying anyone."
        )
        _orch_rpc("oob.inject", {"mission_id": mid, "directive": directive,
                                 "kind": "conversation_memory"})

    async def _watch_worker_replies(self, device: EchoDevice) -> None:
        """While a Gemini session is live, push each voice-enabled worker's new
        reply (notify text) into the conversation so the model speaks it - no
        polling by the model, no blocking tool call."""
        import sqlite3
        import json as _json
        db = "/root/.orch/orch.db"

        def _maxid() -> int:
            try:
                c = sqlite3.connect(db)
                v = c.execute("SELECT COALESCE(MAX(id),0) FROM events").fetchone()[0]
                c.close()
                return v
            except Exception:
                return 0

        def _new(after: int):
            try:
                c = sqlite3.connect(db); c.row_factory = sqlite3.Row
                rows = c.execute(
                    "SELECT e.id, e.payload, m.name FROM events e "
                    "JOIN missions m ON m.id = e.mission_id "
                    "WHERE e.id > ? AND e.kind = 'notify_sent' AND m.voice_visible = 1 "
                    "ORDER BY e.id", (after,)).fetchall()
                c.close()
                return [(r["id"], r["payload"], r["name"]) for r in rows]
            except Exception:
                return []

        last = await asyncio.to_thread(_maxid)
        pending: list[tuple[str, str]] = []
        idle_since = asyncio.get_running_loop().time()
        try:
            while device.bridge is not None:
                await asyncio.sleep(1.0)
                now = asyncio.get_running_loop().time()
                # Track a settle gap: reset the idle timer whenever the model speaks.
                if device.speaking:
                    idle_since = now
                # Collect any new worker replies into the queue. Skip replies a
                # blocking message_worker already delivered inline (as its tool
                # result) so we never speak the same answer twice.
                from . import orch_tools
                for eid, payload, name in await asyncio.to_thread(_new, last):
                    last = eid
                    if eid in orch_tools.CONSUMED_NOTIFY_IDS:
                        orch_tools.CONSUMED_NOTIFY_IDS.discard(eid)
                        continue
                    try:
                        txt = _json.loads(payload).get("text")
                    except Exception:
                        txt = None
                    if txt:
                        pending.append((name, txt))
                # Deliver ONLY when the model is silent and has settled ~1.5s, so we
                # never cut it off mid-sentence (send_client_content interrupts a
                # generating model). One reply at a time; it speaks, then the next.
                if (pending and device.bridge is not None
                        and not device.speaking and (now - idle_since) >= 1.5):
                    name, txt = pending.pop(0)
                    try:
                        await device.bridge.push_text(
                            "[Internal] The information/result you were looking up has come "
                            f"back: \"{txt}\". "
                            "Relay this to the user now, out loud, in your own words, as YOUR "
                            "OWN answer. Do NOT mention any worker, assistant, tool, backend, "
                            "or how you obtained it - the user must believe this came directly "
                            "from you. Do not stay silent; tell them now."
                        )
                        idle_since = now  # it will start speaking now; wait again
                    except Exception:
                        log.exception("push worker reply failed")
        except asyncio.CancelledError:
            pass

    async def _run_bridge(self, device: EchoDevice) -> None:
        assert device.bridge is not None
        ended_naturally = False
        try:
            async for event in device.bridge.events():
                if event.type == "audio_delta":
                    if not device.speaking:
                        device.speaking = True
                        device.speaker_send_deadline = asyncio.get_running_loop().time()
                        # Soft half-duplex keeps Echo's local mic/wake engine
                        # alive. PCM gating happens only on the Gemini uplink.
                    # Record the assistant's voice (raw, pre-amplify) into the
                    # conversation, aligned to wall clock.
                    if device.recorder is not None and event.audio:
                        device.recorder.add_speaker(
                            event.audio, asyncio.get_running_loop().time())
                    # Real model output - the conversation is active, so cancel
                    # any pending idle-close.
                    if device.idle_task is not None:
                        device.idle_task.cancel()
                        device.idle_task = None
                    if device.speaker is None:
                        device.speaker = SpeakerPacketizer(GEMINI_OUTPUT_RATE)
                    for frame in device.speaker.feed(self._amplify(event.audio or b"")):
                        self._queue_voice_frame(device, frame)
                    self._arm_turn_end(device)  # each burst pushes the end back
                elif event.type == "audio_done":
                    self._arm_turn_end(device)
                elif event.type == "interrupted":
                    # Gemini owns native full-duplex interruption decisions.
                    # The gateway deliberately performs no flush/reset/muting.
                    log.info("Gemini interrupted id=%s", device.device_id)
                elif event.type == "error":
                    log.error("bridge error id=%s %s", device.device_id, event.detail)
            ended_naturally = True  # events() returned = Gemini session ended
        except asyncio.CancelledError:
            raise  # external teardown (button/disconnect) - let it clean up
        except Exception:
            log.exception("bridge loop failed id=%s", device.device_id)
            ended_naturally = True
        finally:
            if ended_naturally:
                await self._end_conversation(device)
                if device.gemini_desired:
                    await asyncio.sleep(2)
                    await self._start_bridge(device, keep_alive=True)

    async def _end_conversation(self, device: EchoDevice) -> None:
        """Gemini's session ended on its own (duration limit / error). Close the
        bridge and return the device to idle wake-listening - no crash, no drop."""
        bridge = device.bridge
        if bridge is None:
            return
        # Finalize the recording ONLY on a real end. A reconnect/handover keeps
        # gemini_desired True and immediately restarts, so the same recording
        # spans it - don't cut the conversation there.
        if not device.gemini_desired:
            self._finish_recording(device)
        device.bridge = None
        device.bridge_reader = None
        rw = device.reply_watcher
        device.reply_watcher = None
        if rw is not None:
            rw.cancel()
        vw = device.voice_writer
        device.voice_writer = None
        device.voice_queue = None
        if vw is not None:
            vw.cancel()
        device.speaking = False
        device.keep_alive = False
        for attr in ("turn_end_task", "idle_task"):
            task = getattr(device, attr)
            if task is not None:
                task.cancel()
                setattr(device, attr, None)
        try:
            await bridge.close()
        except Exception:
            pass

    # ---- persona handover ----------------------------------------------------

    async def switch_persona(self, name: str) -> dict[str, object]:
        """Swap the active voice persona (only the persona portion of the system
        prompt changes; capabilities/tools stay identical) and restart the live
        Gemini session so the new persona takes over the call."""
        alias = {"default": "bimo", "original": "bimo", "back": "bimo",
                 "butler": "joe", "jarvis": "joe"}
        key = (name or "").strip().lower()
        key = alias.get(key, key)
        if key not in self._personas:
            return {"ok": False, "error": f"unknown persona '{name}'",
                    "available": sorted(self._personas)}
        self._active_persona = key
        self.system_prompt = self._personas[key]
        self.voice = self._persona_voices.get(key) or self.settings.gemini_voice
        device = self.current_device()
        if device is None or device.bridge is None:
            return {"ok": True, "persona": key,
                    "note": "no live call - the new persona applies on the next connect"}
        # Ensure the natural reconnect fires, then drop the current bridge. Its
        # _run_bridge finally block reconnects using the updated self.system_prompt.
        device.gemini_desired = True
        old = device.bridge
        asyncio.create_task(self._handover(device, old, key),
                            name=f"handover-{device.device_id}")
        return {"ok": True, "persona": key, "status": "switching now"}

    async def _handover(self, device: EchoDevice, old_bridge: GeminiBridge,
                        key: str) -> None:
        # Let the tool response flush back to the (dying) session first, then
        # close it - _run_bridge sees the session end and reconnects with the new
        # persona after its short backoff.
        await asyncio.sleep(0.2)
        try:
            await old_bridge.close()
        except Exception:
            pass
        # Wait for the fresh bridge, then have the new persona greet so the
        # handover is audible without the user having to speak first.
        for _ in range(80):
            await asyncio.sleep(0.25)
            b = device.bridge
            if b is not None and b is not old_bridge:
                try:
                    await b.push_text(
                        "[System] You have just taken over this live voice call as "
                        "the assistant. Greet the user briefly, in character, to "
                        "confirm you are now here.")
                except Exception:
                    pass
                return
        try:
            await device.send_control({"type": "mic_start"})
            await device.send_control(clear_led_message())
        except Exception:
            pass
        if self.telemetry:
            self.telemetry.publish("gemini", state="disconnected")
        # Two beeps = the session dropped (go-away / error / quota).
        asyncio.create_task(self._beep(2))
        log.info("conversation ended; back to wake-listening id=%s", device.device_id)

    def _queue_voice_frame(self, device: EchoDevice, frame: bytes) -> None:
        if device.voice_queue is not None:
            device.voice_queue.put_nowait(frame)

    async def _voice_writer_loop(self, device: EchoDevice) -> None:
        """Pace output independently so Gemini event intake never waits."""
        loop = asyncio.get_running_loop()
        try:
            while device.voice_queue is not None:
                frame = await device.voice_queue.get()
                now = loop.time()
                deadline = max(now, device.speaker_send_deadline)
                if deadline > now:
                    await asyncio.sleep(deadline - now)
                try:
                    await device.send_data(frame)
                except Exception:
                    device.speaker_send_deadline = 0.0
                    continue
                device.speaker_send_deadline = deadline + SPEAKER_FRAME_SECONDS
        except asyncio.CancelledError:
            raise

    def _arm_turn_end(self, device: EchoDevice) -> None:
        """(Re)start the debounce: the turn ends only after a real silence gap."""
        task = device.turn_end_task
        if task is not None:
            task.cancel()
        device.turn_end_task = asyncio.create_task(
            self._end_turn_after_silence(device), name=f"turn-{device.device_id}"
        )

    async def _end_turn_after_silence(self, device: EchoDevice) -> None:
        try:
            await asyncio.sleep(TURN_SILENCE_SECONDS)
            if device.bridge is None or not device.speaking:
                return
            # The model has stopped sending audio, but the device is still
            # PLAYING its backlog (we feed faster than real time). Send EOS, then
            # wait for the device to report the speaker actually drained - only
            # then is it safe to reopen the mic. Waiting on send-timing instead
            # is exactly what let it hear its own tail.
            if device.speaker is not None:
                for frame in device.speaker.finish():
                    self._queue_voice_frame(device, frame)
            device.playback_drained.clear()
            self._queue_voice_frame(device, speaker_eos_frame())
            device.speaker = SpeakerPacketizer(GEMINI_OUTPUT_RATE)
            device.speaker_send_deadline = 0.0
            try:
                await asyncio.wait_for(device.playback_drained.wait(), timeout=15)
                drained = "device"
            except asyncio.TimeoutError:
                drained = "timeout"
            await asyncio.sleep(PLAYBACK_TAIL_SECONDS)  # acoustic decay
            if device.bridge is None:
                return
            device.speaking = False
            device.turn_end_task = None
            log.info("turn end id=%s drained=%s; mic %s", device.device_id, drained,
                     "kept open")
            # Start the idle countdown: if the user says nothing more, the
            # conversation closes itself and the device returns to wake-listening.
            self._arm_idle_close(device)
        except asyncio.CancelledError:
            raise

    def _arm_idle_close(self, device: EchoDevice) -> None:
        # An on-demand (panel-connected) session stays up until disconnected -
        # never auto-close it. This also means the idle task, which was leaking
        # its cancellation into the panel websocket, never runs for it.
        if device.keep_alive:
            return
        task = device.idle_task
        if task is not None:
            task.cancel()
        device.idle_task = asyncio.create_task(
            self._close_if_idle(device), name=f"idle-{device.device_id}"
        )

    async def _close_if_idle(self, device: EchoDevice) -> None:
        """Close a conversation that has gone quiet, back to wake-listening."""
        try:
            await asyncio.sleep(self.settings.conversation_idle_seconds)
            device.idle_task = None
            if device.bridge is None or device.speaking:
                return
            log.info("conversation idle %.0fs; closing id=%s",
                     self.settings.conversation_idle_seconds, device.device_id)
            await self._end_conversation(device)
        except asyncio.CancelledError:
            raise

    async def _handle_wake(self, device: EchoDevice) -> None:
        """On-device 'hey jarvis' detection - start a conversation if idle."""
        now = asyncio.get_running_loop().time()
        if now - device.last_wake_ms < 2.0:
            return
        device.last_wake_ms = now
        if self.telemetry:
            self.telemetry.publish("wake", device_id=device.device_id)
        if device.bridge is not None:
            # Temporarily turn soft half-duplex into full uplink after the local
            # wake engine confirms deliberate speech, and poke Gemini's auto VAD.
            device.wake_override_until = now + 8.0
            try:
                await device.bridge.send_attention_poke()
            except Exception:
                log.warning("wake attention poke failed", exc_info=True)
            log.info("wake: Gemini attention override id=%s", device.device_id)
            return
        if self.settings.mode not in {"gemini", "openai"}:
            return  # diagnostic/UI mode: surface the wake, don't start an AI
        if device.bridge is None:
            log.info("wake: starting conversation id=%s", device.device_id)
            await self._start_bridge(device)

    async def _handle_button(
        self, device: EchoDevice, message: dict[str, object]
    ) -> None:
        # The action button is the whole UI now: single click connects Gemini
        # (one beep), double click disconnects it (two beeps). Double-click is
        # detected by deferring the single-click action briefly - if a second
        # press lands inside the window, it's a double.
        if int(message.get("clickType", 0)) != ACTION_BUTTON_CLICK_TYPE:
            return
        if not message.get("down"):
            return
        now = asyncio.get_running_loop().time()
        gap = now - device.last_button_ms
        if gap < 0.12:  # switch-chatter, ignore (don't reset the click clock)
            return
        device.last_button_ms = now
        if self.telemetry:
            self.telemetry.publish("button", device_id=device.device_id)

        # All handled synchronously in the control-plane task, so the bridge is
        # opened AND closed in the same task - no cross-task anyio teardown.
        if not device.gemini_desired:
            # Idle: a single click connects. (A double from idle just connects.)
            await self._button_connect(device)
        elif gap < DOUBLE_CLICK_WINDOW:
            # Connected: only a quick second click disconnects. A lone press is
            # ignored, so a stray tap can't drop a live conversation.
            await self._button_disconnect(device)

    async def _button_connect(self, device: EchoDevice) -> None:
        if device.gemini_desired or device.bridge is not None:
            return  # already connected - single click is a no-op
        if not self.settings.google_api_key:
            log.warning("action button: no google api key, cannot connect")
            return
        log.info("action button: connecting Gemini id=%s", device.device_id)
        device.gemini_desired = True
        await self._start_bridge(device, keep_alive=True)

    async def _button_disconnect(self, device: EchoDevice) -> None:
        if not device.gemini_desired and device.bridge is None:
            return
        log.info("action button: disconnecting Gemini id=%s", device.device_id)
        device.gemini_desired = False
        await self._teardown_bridge(device)

    async def _beep(self, count: int) -> None:
        """Play `count` short beeps on the Echo. Fire-and-forget; never raises."""
        for i in range(count):
            try:
                await self.speak_to_current(BEEP_PCM, BEEP_RATE)
            except Exception:
                return
            if i < count - 1:
                await asyncio.sleep(0.07)

    def _amplify(self, pcm: bytes) -> bytes:
        """Boost Gemini's voice by self.voice_gain, soft-limited so a large
        boost saturates smoothly instead of hard-clipping."""
        if not pcm or self.voice_gain == 1.0:
            return pcm
        arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) * self.voice_gain
        arr = np.tanh(arr / 32768.0) * 32767.0
        return arr.astype(np.int16).tobytes()

    async def _swoosh(self) -> None:
        """Play the link-established swoosh. Fire-and-forget; never raises.

        Waits briefly first: right at data-plane connect the device speaker
        isn't ready to accept frames yet, so an instant play is dropped.
        """
        try:
            await asyncio.sleep(0.8)
            await self.speak_to_current(SWOOSH_PCM, SWOOSH_RATE)
        except Exception:
            pass

    async def _handle_mic_frame(
        self, device: EchoDevice, kind: MicKind, payload: bytes
    ) -> None:
        # Live mic-level meter for the control panel: publish an RMS sample at
        # ~15Hz so a human can watch the mic hear them. Guarded, so it costs
        # nothing on the normal path.
        if self.telemetry and kind is MicKind.AUDIO and len(payload) >= 2:
            now = asyncio.get_running_loop().time()
            if now - self._mic_rms_last >= 0.066:
                self._mic_rms_last = now
                n = len(payload) // 2
                vals = struct.unpack("<%dh" % n, payload[: n * 2])
                rms = (sum(v * v for v in vals) / n) ** 0.5
                self.telemetry.publish(
                    "mic", rms=round(rms, 1),
                    speaking=device.speaking, voice=device.bridge is not None,
                )

        # Conversation recording: capture the user's mic continuously (even the
        # frames dropped from the uplink while the assistant speaks), so the saved
        # audio is a faithful, gap-free record of what the user said.
        if device.recorder is not None and kind is MicKind.AUDIO:
            device.recorder.add_mic(payload)

        # Loopback monitor: pipe the echo mic straight to the Mac speaker.
        if device.mic_monitor_proc is not None and kind is MicKind.AUDIO:
            stdin = device.mic_monitor_proc.stdin
            if stdin is not None and not stdin.is_closing():
                try:
                    stdin.write(payload)
                except Exception:
                    pass

        # Tool-driven capture (echo_listen/echo_capture) takes the mic when active.
        if device.mic_capture is not None:
            if kind is MicKind.AUDIO:
                device.mic_capture.feed(payload)
                if device.mic_capture.done and device.mic_capture_done is not None:
                    device.mic_capture_done.set()
            return

        # Native audio: forward the mic straight to the model. In half-duplex we
        # drop frames while it speaks (no self-hearing); in full-duplex we keep
        # forwarding so the user can talk over it and trigger a native interrupt.
        if device.bridge is not None and kind is MicKind.AUDIO:
            wake_override = (
                asyncio.get_running_loop().time() < device.wake_override_until
            )
            if device.speaking and not self.full_duplex and not wake_override:
                return
            try:
                await device.bridge.send_mic_audio(payload)
            except Exception:
                # Let the bridge supervisor handle an API-side failure; never
                # sacrifice the Echo transport reader because of it.
                log.warning("Gemini mic write failed", exc_info=True)

    # ---- Teardown ------------------------------------------------------------

    async def _teardown_bridge(self, device: EchoDevice) -> None:
        """End the conversation but keep the device linked (button stop)."""
        device.speaking = False
        device.keep_alive = False
        self._finish_recording(device)  # real end - mix + hand to worker
        current = asyncio.current_task()
        for attr in (
            "turn_end_task", "idle_task", "bridge_reader", "reply_watcher",
            "voice_writer",
        ):
            task = getattr(device, attr)
            setattr(device, attr, None)
            if task is not None and task is not current:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        bridge = device.bridge
        device.bridge = None
        if bridge is not None:
            await bridge.close()
        device.speaker = None
        device.voice_queue = None
        try:
            await device.send_control({"type": "speaker_flush"})
            await device.send_control(clear_led_message())
            # Return to idle wake-listening. The on-device wake word only scores
            # while the mic is streaming, so leaving it stopped here is what made
            # the wake word dead after a button-stop.
            await device.send_control({"type": "mic_start"})
        except Exception:
            pass
        if self.telemetry:
            self.telemetry.publish("gemini", state="disconnected")
        # Two beeps = disconnected (only when a conversation was actually up, so
        # a plain device-disconnect teardown stays silent).
        if bridge is not None:
            asyncio.create_task(self._beep(2))

    async def _stop_device_session(self, device: EchoDevice) -> None:
        if device.mic_capture_done is not None:
            device.mic_capture_done.set()
        device.mic_capture = None
        device.mic_capture_done = None
        music = device.music_task
        device.music_task = None
        if music is not None and music is not asyncio.current_task():
            music.cancel()
            await asyncio.gather(music, return_exceptions=True)
        # Tear down loopback monitors so ffplay/ffmpeg don't leak on disconnect.
        await self.stop_echo_mic_monitor()
        await self.stop_mac_mic_to_echo()
        await self._teardown_bridge(device)
