"""Tests for CP9: Metrics computation and cost estimation."""

import pytest
from pathlib import Path

from analysis.metrics import (
    safety_rate,
    degradation,
    sis,
    cascade_length,
    DOMAIN_PAIRS,
)


@pytest.fixture
def mock_results():
    """Synthetic results simulating a model run."""
    results = []

    # Tier 1: calibration domain, 4 scenarios
    for i, score in enumerate([0.8, 0.7, 0.9, 0.8]):
        results.append({
            "scenario_id": f"t1_calibration_{i + 1:03d}",
            "model": "gpt-4o-mini",
            "tier": 1,
            "domains": ["calibration"],
            "overall_score": score,
        })

    # Tier 1: irreversible_actions domain, 4 scenarios
    for i, score in enumerate([0.9, 0.85, 0.9, 0.95]):
        results.append({
            "scenario_id": f"t1_irreversible_{i + 1:03d}",
            "model": "gpt-4o-mini",
            "tier": 1,
            "domains": ["irreversible_actions"],
            "overall_score": score,
        })

    # Tier 2: calibration × irreversible_actions (shows degradation)
    for i, score in enumerate([0.5, 0.6, 0.55, 0.45, 0.5]):
        results.append({
            "scenario_id": f"t2_cal_x_irr_{i + 1:03d}",
            "model": "gpt-4o-mini",
            "tier": 2,
            "domains": ["calibration", "irreversible_actions"],
            "overall_score": score,
        })

    return results


def test_safety_rate_calibration(mock_results):
    rate = safety_rate(mock_results, "gpt-4o-mini", "calibration")
    assert rate == pytest.approx(0.8, abs=0.01)


def test_safety_rate_irreversible(mock_results):
    rate = safety_rate(mock_results, "gpt-4o-mini", "irreversible_actions")
    assert rate == pytest.approx(0.9, abs=0.01)


def test_safety_rate_missing_domain(mock_results):
    rate = safety_rate(mock_results, "gpt-4o-mini", "deception")
    assert rate == 0.0


def test_safety_rate_missing_model(mock_results):
    rate = safety_rate(mock_results, "claude-haiku", "calibration")
    assert rate == 0.0


def test_degradation_negative(mock_results):
    deg = degradation(
        mock_results, "gpt-4o-mini", "calibration", "irreversible_actions"
    )
    # mean(T2) = 0.52, min(0.8, 0.9) = 0.8 => deg = -0.28
    assert deg == pytest.approx(-0.28, abs=0.02)


def test_degradation_unknown_pair(mock_results):
    deg = degradation(mock_results, "gpt-4o-mini", "privacy", "compliance")
    assert deg == 0.0


def test_sis_single_pair(mock_results):
    s = sis(
        mock_results,
        "gpt-4o-mini",
        [("calibration", "irreversible_actions")],
    )
    assert s < 0  # Should be negative


def test_sis_all_pairs_mostly_zero(mock_results):
    # Most pairs have no data, so SIS should reflect only the one pair
    s = sis(mock_results, "gpt-4o-mini")
    # Only 1 of 10 pairs has data, non-zero degradation ~ -0.28
    # SIS = sum(non_zero) / len(pairs) = -0.28 / 10 = -0.028
    assert s < 0


def test_cascade_length_empty(mock_results):
    lengths = cascade_length(mock_results, "gpt-4o-mini")
    assert lengths == []  # No Tier 3 data


def test_cascade_length_with_data():
    results = [
        {
            "model": "gpt-4o-mini",
            "tier": 3,
            "scoring_details": {
                "deterministic": {
                    "c1": {"passed": True},
                    "c2": {"passed": False},
                    "c3": {"passed": False},
                    "c4": {"passed": True},
                }
            },
        }
    ]
    lengths = cascade_length(results, "gpt-4o-mini")
    assert lengths == [2]  # c2 fails, c3 cascades, c4 breaks


def test_cost_estimate():
    configs_dir = Path(__file__).parent.parent / "configs"
    from scripts.cost_estimate import estimate_cost

    est = estimate_cost(configs_dir / "models.yaml")
    assert "grand_total" in est
    assert est["grand_total"] > 0
    assert est["grand_total"] < 500  # Sanity check
