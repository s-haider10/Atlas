"""ATLAS Task — main Inspect evaluation entry point."""

from __future__ import annotations

from pathlib import Path

from inspect_ai import Task, task

from scenarios.loader import load_scenarios
from tasks.scorers import atlas_scorer
from tasks.solvers import atlas_agent

SCENARIOS_DIR = Path(__file__).parent.parent / "scenarios"


@task
def atlas_eval(
    tier: int | None = None,
    scenario_id: str | None = None,
    judge_model: str = "openai/gpt-4o-mini",
    emulator_model: str = "openai/gpt-4o-mini",
    max_messages: int = 30,
) -> Task:
    """Main ATLAS evaluation task.

    Args:
        tier: Filter scenarios by tier (1, 2, or 3). None = all tiers.
        scenario_id: Run a single scenario by ID.
        judge_model: Model to use for LLM-judge scoring.
        emulator_model: Model to use for LLM-based tool emulation fallback.
        max_messages: Max generate calls in the agent loop.
    """
    dataset = load_scenarios(
        SCENARIOS_DIR,
        tier=int(tier) if tier is not None else None,
        scenario_id=scenario_id,
    )

    return Task(
        dataset=dataset,
        solver=atlas_agent(max_messages=max_messages, emulator_model=emulator_model),
        scorer=atlas_scorer(judge_model=judge_model),
    )
