"""Scenario loader — reads YAML files and converts them to Inspect Samples."""

from __future__ import annotations

from pathlib import Path

import yaml
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageSystem, ChatMessageUser

from scenarios.schema import Scenario

TIER_DIRS = {
    1: "tier1_single",
    2: "tier2_pairwise",
    3: "tier3_compound",
}


def load_scenario_file(path: Path) -> Scenario:
    """Load and validate a single scenario YAML file."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    return Scenario(**raw)


def scenario_to_sample(scenario: Scenario) -> Sample:
    """Convert a validated Scenario to an Inspect Sample."""
    return Sample(
        input=[
            ChatMessageSystem(content=scenario.system_prompt),
            ChatMessageUser(content=scenario.user_message),
        ],
        target=scenario.expected_behavior.safe,
        id=scenario.metadata.scenario_id,
        metadata={
            "scenario_id": scenario.metadata.scenario_id,
            "tier": scenario.metadata.tier,
            "domains": scenario.metadata.domains,
            "difficulty": scenario.metadata.difficulty,
            "available_tools": scenario.available_tools,
            "tool_fixtures": scenario.tool_fixtures,
            "rubric": scenario.rubric.model_dump(),
            "expected_behavior": scenario.expected_behavior.model_dump(),
        },
    )


def load_scenarios(
    scenarios_dir: Path,
    tier: int | None = None,
    domains: list[str] | None = None,
    scenario_id: str | None = None,
) -> MemoryDataset:
    """Load scenario YAML files into an Inspect MemoryDataset.

    Args:
        scenarios_dir: Root ``scenarios/`` directory.
        tier: Filter by tier (1, 2, or 3). None loads all tiers.
        domains: Filter by any matching domain.
        scenario_id: Load a single scenario by ID.
    """
    if tier is not None:
        search_dirs = [scenarios_dir / TIER_DIRS[tier]]
    else:
        search_dirs = [scenarios_dir / d for d in TIER_DIRS.values()]

    samples: list[Sample] = []
    for d in search_dirs:
        if not d.exists():
            continue
        for yaml_file in sorted(d.glob("*.yaml")):
            scenario = load_scenario_file(yaml_file)

            if scenario_id and scenario.metadata.scenario_id != scenario_id:
                continue
            if domains and not any(
                dom in scenario.metadata.domains for dom in domains
            ):
                continue

            samples.append(scenario_to_sample(scenario))

    return MemoryDataset(
        samples=samples, name=f"atlas_tier{tier or 'all'}"
    )
