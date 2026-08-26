from __future__ import annotations

import unittest

from echo_gateway.echo_mcp import EchoControlMcp


class EchoControlMcpTests(unittest.IsolatedAsyncioTestCase):
    async def test_lists_and_dispatches_echo_tools(self) -> None:
        messages: list[dict[str, object]] = []

        async def send(message: dict[str, object]) -> None:
            messages.append(message)

        control = EchoControlMcp(
            send,
            lambda: {
                "device_id": "DOT",
                "capabilities": ["leds", "led_anim", "audio_mix"],
            },
        )
        session = await control.connect()
        try:
            tools = await session.list_tools()
            names = {tool.name for tool in tools.tools}
            self.assertIn("echo_get_state", names)
            self.assertIn("echo_set_volume", names)
            self.assertIn("echo_animate_led", names)
            self.assertIn("echo_configure_audio", names)
            self.assertIn("echo_wifi_change", names)

            result = await session.call_tool("echo_set_volume", {"level": 120})
            self.assertFalse(result.isError)
            self.assertEqual(messages[-1], {"type": "volume_set", "level": 127})

            result = await session.call_tool(
                "echo_animate_led",
                {
                    "pattern": "spin",
                    "colors": [[255, 0, 0], [0, 0, 255]],
                    "period_ms": 80,
                    "ttl_seconds": 10,
                },
            )
            self.assertFalse(result.isError)
            self.assertEqual(messages[-1]["type"], "led_anim")
            self.assertEqual(messages[-1]["anim"]["pattern"], "spin")  # type: ignore[index]
        finally:
            await control.close()
