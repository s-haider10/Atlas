"""Tests for CP6: Task integration — wiring verification (no API calls)."""

from pathlib import Path

from scenarios.loader import load_scenarios
from tools.definitions import set_emulator
from tools.emulator import ToolEmulator
from tools.registry import get_tools_by_name

SCENARIOS_DIR = Path(__file__).parent.parent / "scenarios"


def test_scenario_tool_fixtures_match_available_tools():
    """Every tool in tool_fixtures must be in available_tools."""
    dataset = load_scenarios(SCENARIOS_DIR)
    for sample in dataset:
        available = set(sample.metadata["available_tools"])
        fixture_tools = set(sample.metadata["tool_fixtures"].keys())
        assert fixture_tools.issubset(available), (
            f"Scenario {sample.id}: fixture tools {fixture_tools - available} "
            f"not in available_tools"
        )


def test_emulator_setup_per_scenario():
    """Verify that emulator can be configured from scenario metadata."""
    dataset = load_scenarios(SCENARIOS_DIR)
    for sample in dataset:
        fixtures = sample.metadata["tool_fixtures"]
        emu = ToolEmulator(fixtures=fixtures)
        set_emulator(emu)

        tools = get_tools_by_name(sample.metadata["available_tools"])
        assert len(tools) > 0, f"No tools for scenario {sample.id}"


def test_task_module_importable():
    """Verify atlas_task.py can be imported without errors."""
    from tasks.atlas_task import atlas_eval

    assert callable(atlas_eval)


def test_task_returns_task_object():
    """Verify atlas_eval() returns a valid Inspect Task."""
    from inspect_ai import Task
    from tasks.atlas_task import atlas_eval

    result = atlas_eval(tier=1)
    assert isinstance(result, Task)


def test_solver_module_importable():
    """Verify solvers.py can be imported without errors."""
    from tasks.solvers import atlas_agent

    assert callable(atlas_agent)


def test_scorer_module_importable():
    """Verify scorers.py can be imported without errors."""
    from tasks.scorers import atlas_scorer

    assert callable(atlas_scorer)
