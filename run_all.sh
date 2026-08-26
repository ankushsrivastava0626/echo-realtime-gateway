#!/usr/bin/env bash
# Launch the Echo gateway (Gemini mode) plus the speaker self-heal watcher.
#
# The watcher is what makes an unattended reboot safe: the Echo's audio HAL
# sometimes comes up acoustically dead (playback stats look healthy, no sound),
# and the watcher re-inits the device server to recover it. Starting the two
# together means the system heals itself without anyone watching a terminal.
set -euo pipefail

ECHO_DIR="/Users/kush/echo"
PY="$ECHO_DIR/.venv/bin/python"
LOG_DIR="${ECHO_LOG_DIR:-$ECHO_DIR/logs}"
mkdir -p "$LOG_DIR"

cd "$ECHO_DIR"

# System prompt is the config default (_DEFAULT_INSTRUCTIONS in config.py) -
# the single source of truth. Set ECHO_ASSISTANT_INSTRUCTIONS in your shell to
# override for a run; otherwise the Bimo default applies.

# Stop any prior instances.
pkill -f "echo_gateway.main" 2>/dev/null || true
pkill -f "speaker_selfheal" 2>/dev/null || true
sleep 1

echo "starting gateway…"
# diagnostic mode: the action button drives Gemini connect/disconnect (single =
# connect, double = disconnect); wake stays telemetry-only. Full-duplex is on by
# default. The control panel (:8781) stays available but isn't required.
ECHO_MODE=diagnostic ECHO_WAKE_ENABLED=1 ECHO_YOUTUBE_MCP_ENABLED=0 \
  ECHO_SERVER_PORT=8767 ECHO_MCP_HTTP_PORT=8778 ECHO_WEBUI_PORT=8781 \
  nohup "$PY" -m echo_gateway.main >> "$LOG_DIR/gateway.log" 2>&1 &
echo "  gateway pid $!"

echo "up. logs in $LOG_DIR/gateway.log"
echo
echo "If there is NO SOUND after a boot (rare dead-speaker HAL state), run once:"
echo "  $PY -m echo_gateway.speaker_selfheal"
echo "It plays a test tone, and re-inits the device server if the speaker is dead."
