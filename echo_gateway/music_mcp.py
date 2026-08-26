"""A tiny music MCP: search YouTube with yt-dlp, play the audio with mpv.

Runs as a stdio MCP server the Gemini bridge spawns. Playback is on the host
that runs the gateway (the Mac now), separate from the model's own voice on the
Echo. Calls the yt-dlp and mpv binaries directly - no Python package deps.
"""
from __future__ import annotations

import atexit
import shutil
import signal
import subprocess
import sys

from mcp.server.fastmcp import FastMCP

YTDLP = shutil.which("yt-dlp") or "/Library/Frameworks/Python.framework/Versions/3.14/bin/yt-dlp"
MPV = shutil.which("mpv") or "/opt/homebrew/bin/mpv"

mcp = FastMCP(
    "echo-music",
    instructions="Search and play music from YouTube out loud on the host speaker.",
)

_player: subprocess.Popen | None = None


def _stop() -> None:
    global _player
    if _player is not None and _player.poll() is None:
        _player.terminate()
        try:
            _player.wait(timeout=3)
        except subprocess.TimeoutExpired:
            _player.kill()
    _player = None


@mcp.tool()
def music_play(query: str) -> dict:
    """Search YouTube for music and play it aloud. Replaces anything already playing. Pass a song, artist, or vibe (e.g. 'lofi beats', 'Miles Davis So What')."""
    global _player
    try:
        result = subprocess.run(
            [
                YTDLP, "-f", "bestaudio/best", "--no-playlist", "--no-warnings",
                "--print", "%(title)s", "--print", "urls", f"ytsearch1:{query}",
            ],
            capture_output=True, text=True, timeout=40,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "search timed out"}
    lines = [line for line in result.stdout.strip().splitlines() if line]
    if len(lines) < 2:
        return {"ok": False, "error": (result.stderr.strip()[:200] or "no result")}
    title, url = lines[0], lines[-1]
    _stop()
    _player = subprocess.Popen(
        [MPV, "--no-video", "--no-terminal", "--really-quiet", "--volume=85", url]
    )
    return {"ok": True, "playing": title}


@mcp.tool()
def music_stop() -> dict:
    """Stop any music that is currently playing."""
    _stop()
    return {"ok": True, "stopped": True}


def _shutdown(*_args) -> None:
    _stop()  # never leave music playing after the conversation ends
    sys.exit(0)


if __name__ == "__main__":
    atexit.register(_stop)
    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    mcp.run(transport="stdio")
