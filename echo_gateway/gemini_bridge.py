from __future__ import annotations

import logging
import os
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any, AsyncIterator

from google import genai
from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

from .config import Settings

log = logging.getLogger("echo_gateway")


# The expressive, sensory body a native-audio model should freely wield. It is
# deliberately curated: audio I/O tools are excluded (it hears and speaks
# natively), and so are the pipeline/network tools it could brick itself with
# (echo_microphone, echo_configure_audio, echo_beam, echo_audio_buffers,
# echo_wifi_change). Those still exist on the shared surface for text clients.
_BODY_TOOLS = {
    "echo_get_state",
    "echo_set_volume",
    "echo_set_led_solid",
    "echo_set_led_pixels",
    "echo_animate_led",
    "echo_clear_led",
    "echo_ble_scan",
    "echo_wifi_scan",
    "echo_music_play",
    "echo_music_stop",
    # persona handover (switch the assistant's personality mid-call)
    "handover_to",
    # orch worker-control tools (voice-gated by voice_visible)
    "list_workers",
    "get_worker",
    "worker_screen",
    "worker_events",
    "cancel_worker",
    "message_worker",
    "get_worker_reply",
}

# echo_animate_led carries advanced DSP knobs that make the schema hard for a
# function-calling model to fill. Hand it only the expressive essentials; the
# omitted parameters keep their defaults on the device.
_ANIMATE_KEEP = {"pattern", "colors", "period_ms", "ttl_seconds"}


def _simplify_animate(schema: Any) -> Any:
    if not isinstance(schema, dict):
        return schema
    props = schema.get("properties", {})
    slim = {k: v for k, v in props.items() if k in _ANIMATE_KEEP}
    return {**schema, "properties": slim, "required": ["pattern", "colors"]}


@dataclass
class BridgeEvent:
    """One thing the model did: sent audio, finished a turn, or errored."""

    type: str  # "audio_delta" | "audio_done" | "interrupted" | "error"
    audio: bytes | None = None
    detail: str | None = None


def _gemini_schema(schema: Any) -> Any:
    """Drop boolean additionalProperties the GenAI adapter rejects."""
    if isinstance(schema, dict):
        return {
            key: _gemini_schema(value)
            for key, value in schema.items()
            if not (
                key in {"additionalProperties", "additional_properties"}
                and isinstance(value, bool)
            )
        }
    if isinstance(schema, list):
        return [_gemini_schema(value) for value in schema]
    return schema


def _live_config(
    settings: Settings, tools: list[types.Tool] | None, instructions: str,
    voice: str | None = None,
) -> types.LiveConnectConfig:
    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        system_instruction=instructions,
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                    voice_name=voice or settings.gemini_voice
                )
            )
        ),
        context_window_compression=types.ContextWindowCompressionConfig(
            trigger_tokens=104_857,
            sliding_window=types.SlidingWindow(target_tokens=52_428),
        ),
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(
                # LOW start sensitivity requires clear speech rather than room
                # noise. HIGH end sensitivity closes the turn promptly once the
                # speaker stops.
                start_of_speech_sensitivity=types.StartSensitivity.START_SENSITIVITY_LOW,
                end_of_speech_sensitivity=types.EndSensitivity.END_SENSITIVITY_HIGH,
                prefix_padding_ms=200,
                silence_duration_ms=800,
            )
        ),
        tools=tools,
    )


class GeminiBridge:
    """A dumb bridge between an Echo and Gemini Live.

    Mic bytes go straight to Gemini; Gemini's voice bytes come straight back.
    The Echo's physical body is driven through the shared MCP endpoint, which
    the bridge consumes as an ordinary MCP client - the same surface any remote
    agent would use. Nothing here touches the audio.
    """

    def __init__(
        self,
        settings: Settings,
        mcp_url: str,
        mcp_headers: dict[str, str],
        system_instruction: str | None = None,
        voice: str | None = None,
    ) -> None:
        self._settings = settings
        self._mcp_url = mcp_url
        self._mcp_headers = mcp_headers
        # Live-overridable system prompt (edited from the panel). Falls back to
        # the config default when not supplied.
        self._system_instruction = system_instruction or settings.realtime_instructions
        # Live-overridable voice (swapped per persona). Falls back to config.
        self._voice = voice or settings.gemini_voice
        self._client: genai.Client | None = None
        self._connection: Any = None
        self._session: Any = None
        self._mcp: ClientSession | None = None
        self._mcp_ctx: Any = None
        self._http_ctx: Any = None
        self._music_stack: AsyncExitStack | None = None
        self._tool_session: dict[str, ClientSession] = {}

    async def connect(self) -> None:
        # Connect to the shared MCP body endpoint as a plain client.
        self._http_ctx = streamablehttp_client(self._mcp_url, headers=self._mcp_headers)
        read, write, _ = await self._http_ctx.__aenter__()
        self._mcp_ctx = ClientSession(read, write)
        self._mcp = await self._mcp_ctx.__aenter__()
        await self._mcp.initialize()

        declarations: list[types.FunctionDeclaration] = []
        for tool in (await self._mcp.list_tools()).tools:
            if tool.name not in _BODY_TOOLS:
                continue
            schema = _gemini_schema(tool.inputSchema)
            if tool.name == "echo_animate_led":
                schema = _simplify_animate(schema)
            declarations.append(
                types.FunctionDeclaration(
                    name=tool.name,
                    description=tool.description,
                    parameters_json_schema=schema,
                )
            )
            self._tool_session[tool.name] = self._mcp

        # Music now plays on the Echo itself via echo_music_play/stop on the
        # shared body endpoint (no separate Mac player).
        tools = [types.Tool(function_declarations=declarations)] if declarations else None

        last_error: Exception | None = None
        for key_number, api_key in enumerate(self._settings.google_api_keys, start=1):
            try:
                self._client = genai.Client(
                    api_key=api_key,
                    http_options=types.HttpOptions(api_version="v1beta"),
                )
                self._connection = self._client.aio.live.connect(
                    model=self._settings.gemini_model,
                    config=_live_config(
                        self._settings, tools, self._system_instruction,
                        self._voice,
                    ),
                )
                self._session = await self._connection.__aenter__()
                log.info("Gemini connected with API key %d", key_number)
                return
            except Exception as exc:
                last_error = exc
                log.warning(
                    "Gemini API key %d failed during connect; trying fallback",
                    key_number,
                )
                self._client = None
                self._connection = None
                self._session = None
        if last_error is not None:
            raise last_error
        raise RuntimeError("no Gemini API keys configured")

    async def send_mic_audio(self, pcm_16khz: bytes) -> None:
        if self._session is None:
            raise RuntimeError("bridge not connected")
        await self._session.send_realtime_input(
            audio=types.Blob(data=pcm_16khz, mime_type="audio/pcm;rate=16000")
        )

    async def send_attention_poke(self) -> None:
        """Tell automatic VAD that the device locally confirmed a wake word."""
        if self._session is None:
            return
        await self._session.send_realtime_input(
            text=(
                "[Wake word detected by the device. Give priority to the "
                "immediately following user audio; wait for their request "
                "before responding.]"
            )
        )

    async def push_text(self, text: str) -> None:
        """Inject a text turn into the live session so the model responds (speaks) it.
        Used to deliver a worker's reply into the conversation automatically."""
        if self._session is None:
            return
        await self._session.send_client_content(
            turns=[types.Content(role="user", parts=[types.Part(text=text)])],
            turn_complete=True,
        )

    async def push_context(self, text: str) -> None:
        """Seed prior context into the session WITHOUT triggering a spoken turn.
        turn_complete=False adds the content to the conversation history but does
        not make the model generate - used to restore continuity on (re)connect so
        a fresh session already knows what happened before."""
        if self._session is None:
            return
        await self._session.send_client_content(
            turns=[types.Content(role="user", parts=[types.Part(text=text)])],
            turn_complete=False,
        )

    async def events(self) -> AsyncIterator[BridgeEvent]:
        if self._session is None:
            raise RuntimeError("bridge not connected")
        try:
            while self._session is not None:
                emitted = False
                done = False
                async for response in self._session.receive():
                    if response.tool_call is not None:
                        await self._run_tools(response.tool_call)
                    if response.go_away is not None:
                        # Gemini Live enforces a max session duration and sends a
                        # GoAway near the end. End cleanly here - if we keep the
                        # socket open past it the SDK raises APIError 1008.
                        return
                    content = response.server_content
                    if content is not None and content.interrupted:
                        yield BridgeEvent(type="interrupted")
                    if response.data:
                        emitted = True
                        yield BridgeEvent(type="audio_delta", audio=response.data)
                    if (
                        content is not None
                        and content.generation_complete
                        and emitted
                        and not done
                    ):
                        done = True
                        yield BridgeEvent(type="audio_done")
                if emitted and not done:
                    yield BridgeEvent(type="audio_done")
        except Exception as exc:
            # Connection closed / session expired - end the turn stream cleanly
            # rather than propagating a crash.
            log.info("bridge session closed: %s", type(exc).__name__)
            return

    async def _run_tools(self, tool_call: types.LiveServerToolCall) -> None:
        assert self._session is not None and self._mcp is not None
        responses: list[types.FunctionResponse] = []
        for call in tool_call.function_calls or []:
            name = call.name or ""
            session = self._tool_session.get(name) or self._mcp
            result = await session.call_tool(name, arguments=dict(call.args or {}))
            response = types.FunctionResponse.from_mcp_response(
                name=name, response=result
            )
            response.id = call.id
            responses.append(response)
        if responses:
            await self._session.send_tool_response(function_responses=responses)

    async def close(self) -> None:
        connection, self._connection = self._connection, None
        client, self._client = self._client, None
        self._session = None
        # Kill music FIRST so a stall in a later teardown step can never leave
        # it playing.
        if self._music_stack is not None:
            try:
                await self._music_stack.aclose()
            except Exception:
                pass
            self._music_stack = None
        if connection is not None:
            try:
                await connection.__aexit__(None, None, None)
            except Exception:
                pass
        if client is not None:
            client.close()
        if self._mcp_ctx is not None:
            try:
                await self._mcp_ctx.__aexit__(None, None, None)
            except Exception:
                pass
            self._mcp_ctx = None
        if self._http_ctx is not None:
            try:
                await self._http_ctx.__aexit__(None, None, None)
            except Exception:
                pass
            self._http_ctx = None
        self._mcp = None
        self._tool_session = {}
