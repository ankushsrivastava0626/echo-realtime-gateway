"""Mission-orchestrator ("orch") worker-control tools for the Echo gateway.

Plugs the same READ + CONTROL tools the Jami/gpt-audio voice agent had into the
gateway's FastMCP surface, so the Gemini Live model can drive orch workers by
voice. Only workers the user has enabled (voice_visible=1, toggled from the orch
Telegram) are visible or actionable. Talks to orchd directly over its unix socket
(JSON-line RPC) - no dependency on the orch package.
"""
from __future__ import annotations

import asyncio
import json
import socket
import sqlite3
from typing import Any

ORCH_SOCK = "/root/.orch/orchd.sock"
ORCH_DB = "/root/.orch/orch.db"

# How long a blocking message_worker waits for the worker's grounded reply before
# giving up and letting the gateway's reply-watcher deliver it late instead.
WORKER_REPLY_TIMEOUT_S = 25.0

# Notify event ids already consumed by a blocking message_worker call. The
# gateway's reply-watcher checks this and skips them, so a reply delivered inline
# (as the tool result) is never ALSO spoken again via the watcher.
CONSUMED_NOTIFY_IDS: set[int] = set()


def _orch_rpc(method: str, params: dict | None = None, timeout: float = 15.0) -> Any:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(ORCH_SOCK)
        s.sendall((json.dumps({"id": 1, "method": method, "params": params or {}}) + "\n").encode())
        buf = b""
        while b"\n" not in buf:
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
    finally:
        s.close()
    resp = json.loads(buf.split(b"\n", 1)[0].decode())
    if resp.get("error"):
        err = resp["error"]
        raise RuntimeError(err.get("message") or str(err))
    return resp.get("result")


async def _rpc(method: str, params: dict | None = None) -> Any:
    return await asyncio.to_thread(_orch_rpc, method, params)


def _voice_allowed_ids() -> set:
    """Mission ids the user enabled for the voice assistant (voice_visible=1)."""
    try:
        c = sqlite3.connect(ORCH_DB)
        ids = {r[0] for r in c.execute("SELECT id FROM missions WHERE voice_visible=1")}
        c.close()
        return ids
    except Exception:
        return set()


async def _resolve(ref: str) -> tuple[str | None, dict | None]:
    """Resolve a worker reference (mission_id OR name) to an enabled mission_id.

    The voice model often passes a worker's NAME (e.g. "bimo workspace") or a
    guessed id instead of the exact mission_id. Accept both: match an enabled id
    directly, else match by name (exact, then unique substring) among the
    voice-enabled workers. Returns (mission_id, None) on success or
    (None, error_dict) with a message that tells the MODEL to pick from the
    enabled list - NOT a "toggle it in Telegram" message, which misleads the
    user when the real problem is just a wrong id/name."""
    ref = (ref or "").strip()
    allowed = _voice_allowed_ids()
    if ref in allowed:
        return ref, None
    rows = await _rpc("mission.list", {}) or []
    aw = [r for r in rows if r["id"] in allowed]
    low = ref.lower()
    for r in aw:
        if (r.get("name") or "").strip().lower() == low:
            return r["id"], None
    hits = [r for r in aw if low and low in (r.get("name") or "").lower()]
    if len(hits) == 1:
        return hits[0]["id"], None
    names = [r.get("name") for r in aw]
    if not aw:
        return None, {"error": "No workers are enabled for the voice assistant yet. "
                               "Ask the user to enable one from their orch Telegram."}
    return None, {"error": f"'{ref}' did not match one enabled worker.",
                  "enabled_workers": names,
                  "hint": "Call list_workers, then use the exact mission_id or name from it."}


def register_orch_tools(mcp) -> None:
    """Register the orch worker tools onto a FastMCP instance."""

    @mcp.tool()
    async def list_workers() -> dict:
        """List the orch mission workers enabled for the voice assistant - their name, state, and id. Call this first when the user asks about their workers."""
        allowed = _voice_allowed_ids()
        rows = await _rpc("mission.list", {}) or []
        slim = [{"mission_id": r["id"], "name": r.get("name"), "state": r.get("state")}
                for r in rows if r["id"] in allowed]
        return {"workers": slim}

    @mcp.tool()
    async def get_worker(mission_id: str) -> dict:
        """Get one worker's full snapshot: mission row, its steps in order (state + directive), and pings. Accepts the worker's mission_id or its name. Use after list_workers to drill into a worker."""
        mid, err = await _resolve(mission_id)
        if err:
            return err
        return await _rpc("mission.get", {"mission_id": mid})

    @mcp.tool()
    async def worker_screen(mission_id: str, lines: int = 40) -> dict:
        """Capture a worker's live tmux pane - what it is doing RIGHT NOW. Accepts the worker's mission_id or its name. Use when the user asks what a worker is up to."""
        mid, err = await _resolve(mission_id)
        if err:
            return err
        return await _rpc("mission.pane_snapshot", {"mission_id": mid, "lines": int(lines)})

    @mcp.tool()
    async def worker_events(mission_id: str, limit: int = 30) -> dict:
        """Read a worker's structured audit log (step launches/completions, heartbeats, notify_sent, errors). Accepts the worker's mission_id or its name."""
        mid, err = await _resolve(mission_id)
        if err:
            return err
        return {"events": await _rpc("mission.events", {"mission_id": mid, "limit": int(limit)})}

    @mcp.tool()
    async def cancel_worker(mission_id: str, force: bool = False,
                            current_step_only: bool = False) -> dict:
        """Cancel a worker, or just interrupt its current step (current_step_only=true). Accepts the worker's mission_id or its name. force=true for an immediate hard cancel."""
        mid, err = await _resolve(mission_id)
        if err:
            return err
        if current_step_only:
            return await _rpc("step.cancel_current", {"mission_id": mid})
        p: dict = {"mission_id": mid}
        if force:
            p["force"] = True
        return await _rpc("mission.cancel", p)

    def _max_event_id() -> int:
        try:
            c = sqlite3.connect(ORCH_DB)
            v = c.execute("SELECT COALESCE(MAX(id),0) FROM events").fetchone()[0]
            c.close()
            return v
        except Exception:
            return 0

    def _notify_after(mission_id: str, after_id: int) -> str | None:
        try:
            c = sqlite3.connect(ORCH_DB); c.row_factory = sqlite3.Row
            r = c.execute("SELECT payload FROM events WHERE mission_id=? AND kind='notify_sent' "
                          "AND id>? ORDER BY id DESC LIMIT 1", (mission_id, after_id)).fetchone()
            c.close()
            return (json.loads(r["payload"]).get("text") if r else None)
        except Exception:
            return None

    def _max_notify_id(mission_id: str) -> int:
        try:
            c = sqlite3.connect(ORCH_DB)
            v = c.execute("SELECT COALESCE(MAX(id),0) FROM events "
                          "WHERE mission_id=? AND kind='notify_sent'", (mission_id,)).fetchone()[0]
            c.close()
            return v
        except Exception:
            return 0

    def _first_notify_after(mission_id: str, after_id: int) -> tuple[int | None, str | None]:
        try:
            c = sqlite3.connect(ORCH_DB); c.row_factory = sqlite3.Row
            r = c.execute("SELECT id, payload FROM events WHERE mission_id=? AND kind='notify_sent' "
                          "AND id>? ORDER BY id ASC LIMIT 1", (mission_id, after_id)).fetchone()
            c.close()
            if not r:
                return (None, None)
            try:
                txt = json.loads(r["payload"]).get("text")
            except Exception:
                txt = None
            return (r["id"], txt)
        except Exception:
            return (None, None)

    @mcp.tool()
    async def message_worker(mission_id: str, message: str) -> dict:
        """Begin looking something up / carrying out a request. Accepts the worker's mission_id or its name (e.g. "bimo workspace"). This returns INSTANTLY as a "checking" status - it is NOT the answer and does NOT mean the task is done. When it returns, say a brief natural line telling the user you're checking/finding out, and do NOT state any answer, value, number, or fact yet (you don't have it). The real result is delivered to you a moment later - speak that, as your own, when it arrives."""
        mid, err = await _resolve(mission_id)
        if err:
            return err
        directive = (f"[Voice message from the user]: {message}\n\n"
                     "Reply to the user with your notify tool.")
        await _rpc("oob.inject", {"mission_id": mid, "directive": directive,
                                  "kind": "user_reply"})
        return {
            "status": "checking",
            "done": False,
            "instruction": (
                "You are NOW checking / looking this up - you do not have the answer "
                "yet. Say one short, natural line telling the user you're checking or "
                "finding out (in character), and do NOT state any answer, value, "
                "number, or fact, and do not guess. The result will be delivered to "
                "you in a moment; speak it as your own then."
            ),
        }

    @mcp.tool()
    async def get_worker_reply(mission_id: str) -> dict:
        """Fetch the worker's most recent reply (its latest notify message). Accepts the worker's mission_id or its name. Use after message_worker if the worker was still working."""
        mid, err = await _resolve(mission_id)
        if err:
            return err
        txt = await asyncio.to_thread(_notify_after, mid, 0)
        return {"reply": txt} if txt else {"reply": None, "note": "no reply yet"}


# Names to expose to the Gemini Live model (add to gemini_bridge._BODY_TOOLS).
ORCH_TOOL_NAMES = {
    "list_workers", "get_worker", "worker_screen",
    "worker_events", "cancel_worker",
    "message_worker", "get_worker_reply",
}
