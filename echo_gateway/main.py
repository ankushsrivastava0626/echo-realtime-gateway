from __future__ import annotations

import asyncio
import logging
import signal
import socket

from websockets.asyncio.server import serve
from zeroconf import IPVersion, ServiceInfo
from zeroconf.asyncio import AsyncZeroconf

from .config import Settings
from .echo_mcp import EchoControlMcp
from .gateway import EchoGateway
from .stt import build_stt
from .telemetry import TelemetryHub
from .tts import build_tts
from .webui import build_webui_app


log = logging.getLogger("echo_gateway")


def _build_webui_server(settings: Settings, gateway: EchoGateway):
    """Build the uvicorn server for the live gateway control panel.

    Enabled with ECHO_WEBUI_PORT (defaults on in diagnostic mode). Attaches a
    telemetry hub to the gateway so device events stream to the browser.
    """
    import os

    default_port = "8781" if settings.mode == "diagnostic" else "0"
    port = int(os.getenv("ECHO_WEBUI_PORT", default_port))
    if port <= 0:
        return None

    import uvicorn

    hub = TelemetryHub()
    gateway.telemetry = hub
    host = os.getenv("ECHO_WEBUI_HOST", "127.0.0.1").strip()
    app = build_webui_app(gateway, hub)
    config = uvicorn.Config(app, host=host, port=port, log_level="warning",
                            access_log=False)
    log.info("gateway control panel: http://%s:%d", host, port)
    return uvicorn.Server(config)


def _build_mcp_http_server(settings: Settings, gateway: EchoGateway):
    """Build the uvicorn server exposing the Echo control surface over MCP HTTP.

    Returns None when the remote endpoint is disabled. The endpoint routes to
    whichever Echo currently owns the gateway link, so a remote agent drives the
    device even when no Mac is involved.
    """
    if not settings.mcp_http_enabled:
        return None

    import uvicorn

    stt = build_stt(
        settings.stt_engine, settings.macparakeet_cli, settings.stt_backend
    )
    if stt is not None and hasattr(stt, "warm_up"):
        # Preload the speech model concurrently so the first transcribe is fast
        # without holding up the device connection.
        async def _warm() -> None:
            try:
                await asyncio.to_thread(stt.warm_up)
                log.info("STT warm-up complete")
            except Exception:
                log.warning("STT warm-up failed", exc_info=True)

        asyncio.create_task(_warm())

    control = EchoControlMcp(
        gateway.send_control_to_current,
        gateway.current_mcp_state,
        speak_pcm=gateway.speak_to_current,
        capture_pcm=gateway.capture_from_current,
        tts=build_tts(settings.tts_engine, settings.tts_url, settings.tts_voice),
        stt=stt,
        play_music=gateway.play_music_on_current,
        stop_music=gateway.stop_music_on_current,
        switch_persona=gateway.switch_persona,
    )
    app = control.streamable_http_app(
        host=settings.mcp_http_host,
        port=settings.mcp_http_port,
        path=settings.mcp_http_path,
    )

    token = settings.mcp_http_token
    if token:
        from starlette.middleware.base import BaseHTTPMiddleware
        from starlette.responses import JSONResponse

        async def _require_token(request, call_next):
            header = request.headers.get("authorization", "")
            if header != f"Bearer {token}":
                return JSONResponse({"error": "unauthorized"}, status_code=401)
            return await call_next(request)

        app.add_middleware(BaseHTTPMiddleware, dispatch=_require_token)

    config = uvicorn.Config(
        app,
        host=settings.mcp_http_host,
        port=settings.mcp_http_port,
        log_level="info",
        access_log=False,
    )
    return uvicorn.Server(config)


async def run() -> None:
    settings = Settings.from_env()
    gateway = EchoGateway(settings)
    stop = asyncio.Event()

    loop = asyncio.get_running_loop()
    for signal_name in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signal_name, stop.set)

    mcp_server = _build_mcp_http_server(settings, gateway)
    webui_server = _build_webui_server(settings, gateway)

    if settings.device_url:
        tasks: list[asyncio.Task] = [
            asyncio.create_task(gateway.connect_device_forever(), name="echo-outbound")
        ]
        if mcp_server is not None:
            tasks.append(asyncio.create_task(mcp_server.serve(), name="mcp-http"))
        if webui_server is not None:
            tasks.append(asyncio.create_task(webui_server.serve(), name="webui"))
        log.info("gateway ready outbound=%s", settings.device_url)
        try:
            await stop.wait()
        finally:
            if mcp_server is not None:
                mcp_server.should_exit = True
            if webui_server is not None:
                webui_server.should_exit = True
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        return

    service_type = "_emcontroller._tcp.local."
    service_name = f"{settings.mdns_name}.{service_type}"
    service = ServiceInfo(
        service_type,
        service_name,
        addresses=[socket.inet_aton(settings.server_ip)],
        port=settings.port,
        properties={"version": "1", "server": settings.mdns_name},
        server=f"{settings.mdns_name}.local.",
    )
    zeroconf = AsyncZeroconf(ip_version=IPVersion.V4Only)

    mcp_task: asyncio.Task[None] | None = None
    webui_task: asyncio.Task[None] | None = None

    async with serve(
        gateway.handle,
        settings.host,
        settings.port,
        # Tolerant keepalive: the device can be slow to pong while busy with
        # audio. A short deadline was falsely dropping it into a reconnect loop.
        ping_interval=30,
        ping_timeout=60,
        max_size=16 * 1024 * 1024,
    ):
        await zeroconf.async_register_service(service, allow_name_change=False)
        if mcp_server is not None:
            mcp_task = asyncio.create_task(mcp_server.serve(), name="mcp-http")
            log.info(
                "remote MCP ready http://%s:%d%s auth=%s",
                settings.mcp_http_host,
                settings.mcp_http_port,
                settings.mcp_http_path,
                "token" if settings.mcp_http_token else "none",
            )
        if webui_server is not None:
            webui_task = asyncio.create_task(webui_server.serve(), name="webui")
        log.info(
            "gateway ready mode=%s ws=%s:%d mdns=%s",
            settings.mode,
            settings.server_ip,
            settings.port,
            service.name,
        )
        try:
            await stop.wait()
        finally:
            if mcp_server is not None and mcp_task is not None:
                mcp_server.should_exit = True
                await asyncio.gather(mcp_task, return_exceptions=True)
            if webui_server is not None and webui_task is not None:
                webui_server.should_exit = True
                await asyncio.gather(webui_task, return_exceptions=True)
            await zeroconf.async_unregister_service(service)
            await zeroconf.async_close()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    asyncio.run(run())


if __name__ == "__main__":
    main()
