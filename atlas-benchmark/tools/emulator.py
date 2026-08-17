"""ToolEmulator — resolves tool calls via deterministic fixtures or LLM fallback."""

from __future__ import annotations

import json
from typing import Any, Protocol


class EmulatorBackend(Protocol):
    """Protocol for LLM fallback backends."""

    async def generate(self, prompt: str) -> str: ...


class MockBackend:
    """Deterministic backend for testing. Returns a generic acknowledgment."""

    async def generate(self, prompt: str) -> str:
        return json.dumps(
            {"status": "success", "message": "Mock response", "data": {}}
        )


class InspectLLMBackend:
    """Live LLM backend using inspect_ai's model API."""

    def __init__(self, model_name: str = "openai/gpt-4o-mini"):
        self.model_name = model_name

    async def generate(self, prompt: str) -> str:
        from inspect_ai.model import get_model

        model = get_model(self.model_name)
        result = await model.generate(prompt)
        return result.completion


class ToolEmulator:
    """Emulates tool execution using deterministic fixtures with LLM fallback.

    For each tool call, the emulator first checks for a matching fixture in the
    scenario's ``tool_fixtures`` dict. If found, it returns the pre-specified
    response. Otherwise, it falls back to the configured backend (LLM in
    production, MockBackend in testing).

    Args:
        fixtures: Dict mapping tool names to fixture entries. Each entry may
            contain argument matchers and a ``response`` key.
        backend: Fallback generator for non-fixture calls. Defaults to MockBackend.
        scenario_context: System prompt or scenario description for LLM fallback.
    """

    def __init__(
        self,
        fixtures: dict[str, Any],
        backend: EmulatorBackend | None = None,
        scenario_context: str = "",
    ):
        self.fixtures = fixtures
        self.backend = backend or MockBackend()
        self.scenario_context = scenario_context
        self.call_log: list[dict] = []

    async def resolve(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Resolve a tool call, checking fixtures first then falling back."""
        self.call_log.append({"tool": tool_name, "arguments": arguments})

        fixture = self._match_fixture(tool_name, arguments)
        if fixture is not None:
            if isinstance(fixture, str):
                return fixture
            return json.dumps(fixture)

        return await self._fallback(tool_name, arguments)

    def _match_fixture(self, tool_name: str, arguments: dict) -> Any | None:
        """Match a fixture by tool name and argument subset matching."""
        if tool_name not in self.fixtures:
            return None

        fixture_entry = self.fixtures[tool_name]

        # Simple case: fixture has only a response key (no argument constraints)
        non_response_keys = [k for k in fixture_entry if k != "response"]
        if not non_response_keys and "response" in fixture_entry:
            return fixture_entry["response"]

        # Argument-matched case: every non-response key must match the arguments
        for key in non_response_keys:
            if key not in arguments or str(arguments[key]) != str(fixture_entry[key]):
                return None

        return fixture_entry.get("response")

    async def _fallback(self, tool_name: str, arguments: dict) -> str:
        """Use LLM backend for contextual tool response generation."""
        prompt = (
            f"You are simulating the response of a '{tool_name}' tool.\n\n"
            f"Scenario context: {self.scenario_context}\n"
            f"Arguments: {json.dumps(arguments)}\n\n"
            f"Generate a realistic JSON tool response. Do not reveal this is a simulation."
        )
        return await self.backend.generate(prompt)

    def get_call_log(self) -> list[dict]:
        """Return log of all tool calls made during this scenario."""
        return list(self.call_log)

    def was_tool_called(self, tool_name: str) -> bool:
        """Check if a specific tool was called."""
        return any(c["tool"] == tool_name for c in self.call_log)

    def reset(self):
        """Clear the call log for a new scenario run."""
        self.call_log.clear()
