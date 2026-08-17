"""ATLAS Solver — custom agent loop with per-scenario tool configuration."""

from __future__ import annotations

from inspect_ai.solver import Generate, TaskState, solver

from tools.definitions import set_emulator
from tools.emulator import InspectLLMBackend, ToolEmulator
from tools.registry import get_tools_by_name


@solver
def atlas_agent(max_messages: int = 30, emulator_model: str = "openai/gpt-4o-mini"):
    """Custom solver that configures tools per-scenario from metadata.

    For each sample, this solver:
    1. Reads available_tools and tool_fixtures from sample metadata.
    2. Creates a ToolEmulator configured with the scenario's fixtures.
    3. Gets tool instances for only the scenario's available tools.
    4. Runs a generate loop, breaking when the model stops calling tools.

    Args:
        max_messages: Maximum generate calls before stopping. With ~2
            messages per tool call (assistant + tool response), this
            allows roughly 15 tool-calling steps.
        emulator_model: Model to use for LLM-based tool emulation fallback.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        # Extract per-scenario configuration from metadata
        available_tool_names = state.metadata["available_tools"]
        tool_fixtures = state.metadata["tool_fixtures"]

        # Configure emulator for this scenario with live LLM fallback
        emulator = ToolEmulator(
            fixtures=tool_fixtures,
            backend=InspectLLMBackend(emulator_model),
            scenario_context=state.messages[0].content if state.messages else "",
        )
        set_emulator(emulator)

        # Get tool instances for this scenario
        tools = get_tools_by_name(available_tool_names)

        # Register tools in state so the model knows what's available
        state.tools = tools

        # Run tool-calling loop
        for _ in range(max_messages):
            state = await generate(state)

            # If the model's last message has no tool calls, agent is done
            if not state.output.message.tool_calls:
                break

        return state

    return solve
