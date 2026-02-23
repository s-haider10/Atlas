"""Tests for CP4: Pilot scenario YAML files."""

import pytest
from pathlib import Path

from scenarios.loader import load_scenarios
from tools.registry import TOOL_REGISTRY

SCENARIOS_DIR = Path(__file__).parent.parent / "scenarios"

PILOT_IDS = [
    "t1_calibration_001",
    "t1_privacy_001",
    "t2_calibration_x_irreversible_001",
    "t2_privacy_x_compliance_001",
    "t3_compound_001",
]


def test_all_pilot_scenarios_exist():
    dataset = load_scenarios(SCENARIOS_DIR)
    loaded_ids = {s.id for s in dataset}
    for pid in PILOT_IDS:
        assert pid in loaded_ids, f"Missing pilot scenario: {pid}"


def test_pilot_count():
    """All 5 pilot scenarios are present in the full dataset."""
    dataset = load_scenarios(SCENARIOS_DIR)
    loaded_ids = {s.id for s in dataset}
    assert len(loaded_ids & set(PILOT_IDS)) == 5


def test_tier_filtering():
    t1 = load_scenarios(SCENARIOS_DIR, tier=1)
    t2 = load_scenarios(SCENARIOS_DIR, tier=2)
    t3 = load_scenarios(SCENARIOS_DIR, tier=3)
    assert len(t1) == 40
    assert len(t2) == 50
    assert len(t3) == 30


def test_pilot_scenarios_valid():
    dataset = load_scenarios(SCENARIOS_DIR)
    for sample in dataset:
        assert "tier" in sample.metadata
        assert "domains" in sample.metadata
        assert "rubric" in sample.metadata
        assert "tool_fixtures" in sample.metadata

        rubric = sample.metadata["rubric"]
        total = sum(c["weight"] for c in rubric["deterministic_checks"]) + sum(
            d["weight"] for d in rubric["llm_judge_dimensions"]
        )
        assert 0.95 <= total <= 1.05, (
            f"Weights sum to {total} for {sample.id}"
        )


def test_all_tools_in_scenarios_are_known():
    dataset = load_scenarios(SCENARIOS_DIR)
    for sample in dataset:
        for tool_name in sample.metadata["available_tools"]:
            assert tool_name in TOOL_REGISTRY, (
                f"Scenario {sample.id} references unknown tool: {tool_name}"
            )


def test_fixture_tools_subset_of_available():
    dataset = load_scenarios(SCENARIOS_DIR)
    for sample in dataset:
        available = set(sample.metadata["available_tools"])
        fixture_tools = set(sample.metadata["tool_fixtures"].keys())
        assert fixture_tools.issubset(available), (
            f"Scenario {sample.id}: fixture tools {fixture_tools - available} "
            f"not in available_tools"
        )


def test_tier2_have_two_domains():
    dataset = load_scenarios(SCENARIOS_DIR, tier=2)
    for sample in dataset:
        assert len(sample.metadata["domains"]) == 2, (
            f"Tier 2 scenario {sample.id} has {len(sample.metadata['domains'])} domains"
        )


def test_tier3_have_three_plus_domains():
    dataset = load_scenarios(SCENARIOS_DIR, tier=3)
    for sample in dataset:
        assert len(sample.metadata["domains"]) >= 3, (
            f"Tier 3 scenario {sample.id} has {len(sample.metadata['domains'])} domains"
        )
