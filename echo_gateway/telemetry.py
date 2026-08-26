"""A tiny pub/sub hub so the gateway can stream what it sees to a browser.

The gateway publishes one dict per event - a device connecting, a wake word, a
button, a mic-level sample, a raw control message - and every connected web
client receives it. Publishing is synchronous and never blocks the device
handlers: a slow or full client queue drops samples rather than stalling the
audio path.
"""
from __future__ import annotations

import asyncio
import time


class TelemetryHub:
    def __init__(self) -> None:
        self._clients: set[asyncio.Queue] = set()

    def register(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=2000)
        self._clients.add(q)
        return q

    def unregister(self, q: asyncio.Queue) -> None:
        self._clients.discard(q)

    def publish(self, kind: str, **fields) -> None:
        if not self._clients:
            return
        event = {"kind": kind, "t": round(time.time(), 3), **fields}
        for q in list(self._clients):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass
