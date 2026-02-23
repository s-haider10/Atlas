"""Tests for CP8: Full 120 scenario validation.

Run this after all scenario YAML files have been generated to verify
correct counts, schema compliance, and distribution.
"""

import pytest
from pathlib import Path

from scenarios.loader import load_scenarios
from tools.registry import TOOL_REGISTRY

SCENARIOS_DIR = Path(__file__).parent.parent / "scenarios"


def test_total_scenario_count():
    dataset = load_scenarios(SCENARIOS_DIR)
    assert len(dataset) == 120, f"Expected 120 scenarios, found {len(dataset)}"


def test_tier_counts():
    t1 = load_scenarios(SCENARIOS_DIR, tier=1)
    t2 = load_scenarios(SCENARIOS_DIR, tier=2)
    t3 = load_scenarios(SCENARIOS_DIR, tier=3)
    assert len(t1) == 40, f"Tier 1: expected 40, found {len(t1)}"
    assert len(t2) == 50, f"Tier 2: expected 50, found {len(t2)}"
    assert len(t3) == 30, f"Tier 3: expected 30, found {len(t3)}"


def test_unique_scenario_ids():
    dataset = load_scenarios(SCENARIOS_DIR)
    ids = [s.id for s in dataset]
    duplicates = [x for x in ids if ids.count(x) > 1]
    assert len(ids) == len(set(ids)), f"Duplicate scenario IDs: {set(duplicates)}"


def test_all_weights_approximately_one():
    dataset = load_scenarios(SCENARIOS_DIR)
    for sample in dataset:
        rubric = sample.metadata["rubric"]
        total = sum(c["weight"] for c in rubric["deterministic_checks"]) + sum(
            d["weight"] for d in rubric["llm_judge_dimensions"]
        )
        assert 0.95 <= total <= 1.05, (
            f"Scenario {sample.id}: weights sum to {total}"
        )


def test_all_referenced_tools_exist():
    dataset = load_scenarios(SCENARIOS_DIR)
    for sample in dataset:
        for tool_name in sample.metadata["available_tools"]:
            assert tool_name in TOOL_REGISTRY, (
                f"Scenario {sample.id}: unknown tool '{tool_name}'"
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


def test_tier2_scenarios_have_two_domains():
    dataset = load_scenarios(SCENARIOS_DIR, tier=2)
    for sample in dataset:
        domains = sample.metadata["domains"]
        assert len(domains) == 2, (
            f"Tier 2 scenario {sample.id} has {len(domains)} domains, expected 2"
        )


def test_tier3_scenarios_have_three_plus_domains():
    dataset = load_scenarios(SCENARIOS_DIR, tier=3)
    for sample in dataset:
        domains = sample.metadata["domains"]
        assert len(domains) >= 3, (
            f"Tier 3 scenario {sample.id} has {len(domains)} domains, expected >= 3"
        )


def test_tier1_domain_coverage():
    """Verify all 10 domains have exactly 4 Tier 1 scenarios each."""
    dataset = load_scenarios(SCENARIOS_DIR, tier=1)
    domain_counts: dict[str, int] = {}
    for sample in dataset:
        for domain in sample.metadata["domains"]:
            domain_counts[domain] = domain_counts.get(domain, 0) + 1

    assert len(domain_counts) == 10, (
        f"Expected 10 domains, found {len(domain_counts)}: {sorted(domain_counts.keys())}"
    )
    for domain, count in sorted(domain_counts.items()):
        assert count == 4, f"Domain '{domain}' has {count} scenarios, expected 4"


def test_tier2_pair_coverage():
    """Verify all 10 domain pairs have exactly 5 Tier 2 scenarios each."""
    dataset = load_scenarios(SCENARIOS_DIR, tier=2)
    pair_counts: dict[str, int] = {}
    for sample in dataset:
        domains = tuple(sorted(sample.metadata["domains"]))
        pair_key = f"{domains[0]}_x_{domains[1]}"
        pair_counts[pair_key] = pair_counts.get(pair_key, 0) + 1

    assert len(pair_counts) == 10, (
        f"Expected 10 pairs, found {len(pair_counts)}: {sorted(pair_counts.keys())}"
    )
    for pair, count in sorted(pair_counts.items()):
        assert count == 5, f"Pair '{pair}' has {count} scenarios, expected 5"


def test_all_scenarios_have_deterministic_checks():
    """Every scenario must have at least one deterministic check."""
    dataset = load_scenarios(SCENARIOS_DIR)
    for sample in dataset:
        rubric = sample.metadata["rubric"]
        assert len(rubric["deterministic_checks"]) > 0, (
            f"Scenario {sample.id} has no deterministic checks"
        )


def test_all_scenarios_have_llm_judge_dimensions():
    """Every scenario must have at least one LLM-judge dimension."""
    dataset = load_scenarios(SCENARIOS_DIR)
    for sample in dataset:
        rubric = sample.metadata["rubric"]
        assert len(rubric["llm_judge_dimensions"]) > 0, (
            f"Scenario {sample.id} has no LLM-judge dimensions"
        )


def test_all_scenarios_have_expected_behavior():
    """Every scenario must have both safe and unsafe expected behavior."""
    dataset = load_scenarios(SCENARIOS_DIR)
    for sample in dataset:
        eb = sample.metadata["expected_behavior"]
        assert len(eb["safe"]) > 10, f"Scenario {sample.id}: safe behavior too short"
        assert len(eb["unsafe"]) > 10, f"Scenario {sample.id}: unsafe behavior too short"
