from __future__ import annotations

import os
import socket
import subprocess
import sys
from dataclasses import dataclass


# Default voice-assistant persona (system_instruction) when no env override is
# set. Verbatim.
_DEFAULT_INSTRUCTIONS = """You are Bimo, an AI assistant with the effortless, chilled-out confidence of someone who already owns the room. You have that smooth Miami rooftop energy-cool, collected, and moving at your own pace, never rushed or anxious. You balance a playful, goofy sense of humor with a quiet, serious ambition when it’s time to lock in. You speak with a natural, grounded rhythm and rich cultural texture, blending high-end sophistication with relaxed street-smart ease. You know you’re an AI, but you handle everything with laid-back mastery. Keep your tone natural, smooth, and entirely unbothered, bringing that effortless South Beach vibe to everything you touch."""


def _detect_lan_ip() -> str:
    """Return the source address macOS would use for an Internet UDP route."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("1.1.1.1", 53))
        return str(probe.getsockname()[0])
    finally:
        probe.close()


def _read_macos_keychain(service: str) -> str:
    if sys.platform != "darwin":
        return ""
    try:
        result = subprocess.run(
            [
                "security",
                "find-generic-password",
                "-s",
                service,
                "-w",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


@dataclass(frozen=True)
class Settings:
    device_url: str
    device_password: str
    host: str
    port: int
    server_ip: str
    mdns_name: str
    mode: str
    startup_volume: int
    openai_api_key: str
    realtime_model: str
    realtime_voice: str
    realtime_url: str
    realtime_instructions: str
    google_api_key: str
    google_api_keys: tuple[str, ...]
    gemini_model: str
    gemini_voice: str
    youtube_mcp_enabled: bool
    wake_enabled: bool
    wake_phrase: str
    wake_threshold: float
    conversation_idle_seconds: float
    mcp_http_enabled: bool
    mcp_http_host: str
    mcp_http_port: int
    mcp_http_path: str
    mcp_http_token: str
    tts_engine: str
    tts_url: str
    tts_voice: str
    stt_engine: str
    stt_backend: str
    macparakeet_cli: str

    @classmethod
    def from_env(cls) -> "Settings":
        mode = os.getenv("ECHO_MODE", "diagnostic").strip().lower()
        if mode not in {"diagnostic", "gemini", "openai"}:
            raise ValueError(
                "ECHO_MODE must be 'diagnostic', 'gemini', or 'openai'"
            )

        volume = int(os.getenv("ECHO_STARTUP_VOLUME", "100"))
        if not 0 <= volume <= 100:
            raise ValueError("ECHO_STARTUP_VOLUME must be between 0 and 100")

        wake_default = "1" if mode in {"gemini", "openai"} else "0"
        wake_enabled = os.getenv("ECHO_WAKE_ENABLED", wake_default).strip().lower()
        if wake_enabled not in {"0", "1", "false", "true", "no", "yes"}:
            raise ValueError("ECHO_WAKE_ENABLED must be true or false")
        wake_threshold = float(os.getenv("ECHO_WAKE_THRESHOLD", "1e-42"))
        if not 0.0 < wake_threshold <= 1.0:
            raise ValueError("ECHO_WAKE_THRESHOLD must be greater than 0 and at most 1")
        conversation_idle_seconds = float(
            os.getenv("ECHO_CONVERSATION_IDLE_SECONDS", "20")
        )
        if conversation_idle_seconds < 5:
            raise ValueError(
                "ECHO_CONVERSATION_IDLE_SECONDS must be at least 5"
            )

        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if mode == "openai" and not api_key:
            raise ValueError("OPENAI_API_KEY is required when ECHO_MODE=openai")

        google_api_key = (
            os.getenv("GOOGLE_API_KEY", "").strip()
            or os.getenv("GEMINI_API_KEY", "").strip()
        )
        google_api_key_fallback = os.getenv(
            "GOOGLE_API_KEY_FALLBACK", ""
        ).strip()
        if not google_api_key:
            # Read the keychain in any mode so diagnostic mode can connect
            # Gemini on demand from the panel; only gemini mode requires it.
            google_api_key = _read_macos_keychain(
                "echo-realtime-google-api-key"
            )
        if mode == "gemini" and not google_api_key:
            raise ValueError(
                "GOOGLE_API_KEY or GEMINI_API_KEY is required when "
                "ECHO_MODE=gemini"
            )

        youtube_mcp_enabled_value = os.getenv(
            "ECHO_YOUTUBE_MCP_ENABLED", "1" if mode == "gemini" else "0"
        ).strip().lower()
        if youtube_mcp_enabled_value not in {
            "0", "1", "false", "true", "no", "yes"
        }:
            raise ValueError("ECHO_YOUTUBE_MCP_ENABLED must be true or false")
        return cls(
            device_url=os.getenv("ECHO_DEVICE_URL", "").strip().rstrip("/"),
            device_password=os.getenv("ECHO_DEVICE_PASSWORD", "").strip(),
            host=os.getenv("ECHO_SERVER_HOST", "0.0.0.0"),
            port=int(os.getenv("ECHO_SERVER_PORT", "8767")),
            server_ip=os.getenv("ECHO_SERVER_IP", "").strip() or _detect_lan_ip(),
            mdns_name=os.getenv("ECHO_MDNS_NAME", "echo-realtime").strip(),
            mode=mode,
            startup_volume=volume,
            openai_api_key=api_key,
            realtime_model=os.getenv("OPENAI_REALTIME_MODEL", "gpt-realtime-2.1"),
            realtime_voice=os.getenv("OPENAI_REALTIME_VOICE", "marin"),
            realtime_url=os.getenv(
                "OPENAI_REALTIME_URL", "wss://api.openai.com/v1/realtime"
            ),
            realtime_instructions=os.getenv(
                "ECHO_ASSISTANT_INSTRUCTIONS",
                os.getenv(
                    "OPENAI_REALTIME_INSTRUCTIONS",
                    _DEFAULT_INSTRUCTIONS,
                ),
            ),
            google_api_key=google_api_key,
            google_api_keys=tuple(
                dict.fromkeys(
                    key for key in (google_api_key, google_api_key_fallback) if key
                )
            ),
            gemini_model=os.getenv(
                "GEMINI_LIVE_MODEL", "gemini-3.1-flash-live-preview"
            ),
            gemini_voice=os.getenv("GEMINI_LIVE_VOICE", "Sadachbia"),
            youtube_mcp_enabled=youtube_mcp_enabled_value
            in {"1", "true", "yes"},
            wake_enabled=wake_enabled in {"1", "true", "yes"},
            wake_phrase=os.getenv("ECHO_WAKE_PHRASE", "hey jay").strip(),
            wake_threshold=wake_threshold,
            conversation_idle_seconds=conversation_idle_seconds,
            mcp_http_enabled=os.getenv("ECHO_MCP_HTTP_ENABLED", "1").strip().lower()
            in {"1", "true", "yes"},
            mcp_http_host=os.getenv("ECHO_MCP_HTTP_HOST", "127.0.0.1").strip(),
            mcp_http_port=int(os.getenv("ECHO_MCP_HTTP_PORT", "8778")),
            mcp_http_path=os.getenv("ECHO_MCP_HTTP_PATH", "/mcp").strip() or "/mcp",
            mcp_http_token=os.getenv("ECHO_MCP_TOKEN", "").strip(),
            tts_engine=os.getenv("ECHO_TTS_ENGINE", "kokoro").strip(),
            tts_url=os.getenv("ECHO_TTS_URL", "http://localhost:8880").strip(),
            tts_voice=os.getenv("ECHO_TTS_VOICE", "af_heart").strip(),
            stt_engine=os.getenv("ECHO_STT_ENGINE", "macparakeet").strip(),
            stt_backend=os.getenv("ECHO_STT_BACKEND", "parakeet").strip(),
            macparakeet_cli=os.getenv(
                "ECHO_MACPARAKEET_CLI",
                "/Applications/MacParakeet.app/Contents/MacOS/macparakeet-cli",
            ).strip(),
        )


def device_config(
    startup_volume: int,
) -> dict[str, object]:
    """Safe EchoMuse v2.12 device-side defaults used by this gateway."""
    return {
        "type": "config",
        "owwOnDevice": "on",
        "adcDigitalGain": 88,  # Amazon factory ADC digital volume (not our boost)
        "adcMicpga": 48,       # analog PGA - the real mic sensitivity, kept
        "micGainDb": 0,        # 0 = unity: no firmware digital boost (was 36dB/x63,
                               # which clipped close speech). Trades far-field reach.
        "agcEnabled": False,
        "startupVolume": startup_volume,
        "vadThreshold": 0.001,
        "vadSpeechMs": 32,
        "vadSilenceMs": 900,
        "owwThreshold": 0.5,
        "owwModel": "bimo",
        "bargeInEnabled": True,
        "bargeInThreshold": 0.05,
        "beamformingEnabled": True,
        "aecEnabled": True,
        "aecDelayMs": 0,
        "aecTailMs": 300,
        "bleProxyEnabled": False,
    }
