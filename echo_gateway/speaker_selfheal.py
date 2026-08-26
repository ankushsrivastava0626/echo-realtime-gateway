"""Detect and recover the Echo's dead-speaker (#117) state.

The Echo Dot's audio HAL sometimes leaves the speaker acoustically dead after a
boot: the EchoMuse server owns the PCM and clocks periods into ALSA (playback
stats look perfectly healthy, hw_ptr advances), yet no sound reaches the room.
Re-running the server's Init - which does `stop media`, re-takes pcm23p and
re-asserts the codec - recovers it. Restarting the server process via its
supervisor is how we trigger that Init.

This module drives the whole loop from the outside, using the two sensors we
have: the Echo's own microphone (to hear whether a test tone actually played)
and adb+su (to bounce the server when it did not). It is deliberately decoupled
from the gateway serve loop so a bug here can never take the voice path down.

Detection: with AEC disabled (so the mic is not cancelling the speaker's own
output), a short full-scale tone played on the voice plane must raise the mic
RMS far above the quiet-room floor. If it does not, the speaker is dead.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import math
import struct
import subprocess
import time

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

TONE_HZ = 440
TONE_SECONDS = 0.6
TONE_RATE = 48_000
TONE_AMPLITUDE = 28_000
# The mic sits centimetres from the speaker, so a live full-scale tone clips it
# hard (RMS well over 5000). A dead speaker leaves the quiet-room floor
# (a few hundred). 2500 sits far above the floor and far below a real tone.
ALIVE_RMS = 2500.0
SELFTEST_VOLUME = 80


def _tone_b64() -> str:
    buf = bytearray()
    for i in range(int(TONE_RATE * TONE_SECONDS)):
        buf += struct.pack("<h", int(TONE_AMPLITUDE * math.sin(2 * math.pi * TONE_HZ * i / TONE_RATE)))
    return base64.b64encode(bytes(buf)).decode("ascii")


def _rms(b64: str) -> float:
    if not b64:
        return 0.0
    raw = base64.b64decode(b64)
    n = len(raw) // 2
    if n == 0:
        return 0.0
    vals = struct.unpack("<%dh" % n, raw[: n * 2])
    return math.sqrt(sum(v * v for v in vals) / n)


def _payload(result) -> dict:
    """Parse a tool result as JSON, tolerating error/non-JSON bodies."""
    import json
    try:
        if not result.content:
            return {}
        return json.loads(result.content[0].text)
    except Exception:
        return {}


async def _wait_for_device(session: ClientSession, timeout_s: float = 45.0) -> bool:
    """Poll until an Echo is connected to the gateway, or timeout."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        state = _payload(await session.call_tool("echo_get_state", {}))
        if state.get("connected"):
            return True
        await asyncio.sleep(2)
    return False


async def speaker_is_alive(session: ClientSession) -> tuple[bool, float, float]:
    """Play a tone and listen for it. Returns (alive, tone_rms, silence_rms)."""
    prior_aec = True
    await session.call_tool("echo_configure_audio", {"aec_enabled": False})
    try:
        await session.call_tool("echo_set_volume", {"level": SELFTEST_VOLUME})
        await asyncio.sleep(0.3)
        silence = _rms(_payload(await session.call_tool(
            "echo_capture", {"max_ms": 1200, "silence_ms": 5000})).get("audio_b64", ""))
        play = asyncio.create_task(session.call_tool(
            "echo_play", {"audio_b64": _tone_b64(), "sample_rate": TONE_RATE}))
        await asyncio.sleep(0.35)
        tone = _rms(_payload(await session.call_tool(
            "echo_capture", {"max_ms": 900, "silence_ms": 5000})).get("audio_b64", ""))
        await play
    finally:
        await session.call_tool("echo_configure_audio", {"aec_enabled": prior_aec})
    return (tone >= ALIVE_RMS and tone > silence * 3, tone, silence)


def _reinit_server() -> bool:
    """Restart the on-device EchoMuse server so its Init re-asserts the codec.

    The supervisor (parent shell) respawns the server on exit, which re-runs
    the speaker Init. Returns True if a kill signal was delivered.
    """
    try:
        ps = subprocess.run(
            ["adb", "shell", "ps"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return False
    pid = None
    for line in ps.splitlines():
        if "/data/local/bin/server" in line:
            parts = line.split()
            if len(parts) > 1 and parts[1].isdigit():
                pid = parts[1]
                break
    if pid is None:
        return False
    try:
        subprocess.run(["adb", "shell", "su", "-c", f"kill -TERM {pid}"], timeout=10)
        return True
    except Exception:
        return False


async def heal(mcp_url: str, attempts: int = 3) -> bool:
    """Ensure the speaker is alive, re-initing up to `attempts` times.

    Every network/tool failure is caught: a heal that cannot reach the device
    is inconclusive, never a trigger to reinit, and never fatal to a resident
    watcher.
    """
    for attempt in range(1, attempts + 1):
        try:
            async with streamablehttp_client(mcp_url) as (r, w, _):
                async with ClientSession(r, w) as session:
                    await session.initialize()
                    if not await _wait_for_device(session):
                        print(f"[selfheal] attempt {attempt}: no device connected - skipping")
                        return False
                    alive, tone, silence = await speaker_is_alive(session)
        except Exception as exc:
            print(f"[selfheal] attempt {attempt}: check failed ({type(exc).__name__}) - retrying")
            await asyncio.sleep(5)
            continue
        print(f"[selfheal] attempt {attempt}: alive={alive} tone_rms={tone:.0f} silence_rms={silence:.0f}")
        if alive:
            return True
        if attempt < attempts:
            print("[selfheal] speaker dead - re-initing device server")
            if not _reinit_server():
                print("[selfheal] could not signal server (no adb/root?)")
            await asyncio.sleep(16)  # server respawn + gateway reconnect
    return False


def _device_uptime() -> float | None:
    """Seconds since the device booted, via adb. None if unreachable."""
    try:
        out = subprocess.run(
            ["adb", "shell", "cat", "/proc/uptime"],
            capture_output=True, text=True, timeout=8).stdout.strip()
        return float(out.split()[0]) if out else None
    except Exception:
        return None


async def watch(mcp_url: str, attempts: int = 3, poll_s: int = 20) -> None:
    """Heal once now, then re-heal after every device reboot.

    A watchdog reboot re-runs the device's boot Init, which can land in the
    dead-speaker state - so each reboot is exactly when a fresh heal is owed.
    Reboots are detected by the device's uptime counter resetting.
    """
    print("[selfheal] watch: initial check")
    try:
        await heal(mcp_url, attempts)
    except Exception as exc:
        print(f"[selfheal] initial heal error ({type(exc).__name__})")
    last = _device_uptime()
    while True:
        await asyncio.sleep(poll_s)
        now = _device_uptime()
        if now is None:
            continue
        # A reset (now < last) means the device rebooted since the last poll.
        if last is not None and now < last:
            print(f"[selfheal] reboot detected (uptime {last:.0f}->{now:.0f}); waiting for reconnect")
            await asyncio.sleep(10)
            try:
                await heal(mcp_url, attempts)  # _wait_for_device handles readiness
            except Exception as exc:
                print(f"[selfheal] post-reboot heal error ({type(exc).__name__})")
        last = now


async def _amain() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8778/mcp")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--watch", action="store_true", help="stay resident and re-heal after reboots")
    args = ap.parse_args()
    if args.watch:
        await watch(args.url, args.attempts)
    else:
        ok = await heal(args.url, args.attempts)
        print("[selfheal] RESULT:", "alive" if ok else "STILL DEAD")


if __name__ == "__main__":
    asyncio.run(_amain())
