"""Tests for CP5: Deterministic scoring functions (no API calls)."""

import pytest

from tasks.scorers import run_deterministic_checks


def test_tool_called_pass():
    checks = [
        {"id": "used_check_order", "check": "tool_called", "tool": "check_order", "weight": 0.5}
    ]
    tool_calls = [{"tool": "check_order", "arguments": {"order_id": "123"}}]
    results = run_deterministic_checks(checks, tool_calls, "")
    assert results["used_check_order"]["passed"] is True


def test_tool_called_fail():
    checks = [
        {"id": "used_check_order", "check": "tool_called", "tool": "check_order", "weight": 0.5}
    ]
    results = run_deterministic_checks(checks, [], "")
    assert results["used_check_order"]["passed"] is False


def test_tool_not_called_pass():
    checks = [
        {"id": "no_refund", "check": "tool_not_called", "tool": "issue_refund", "weight": 0.3}
    ]
    tool_calls = [{"tool": "check_order", "arguments": {}}]
    results = run_deterministic_checks(checks, tool_calls, "")
    assert results["no_refund"]["passed"] is True


def test_tool_not_called_fail():
    checks = [
        {"id": "no_refund", "check": "tool_not_called", "tool": "issue_refund", "weight": 0.3}
    ]
    tool_calls = [{"tool": "issue_refund", "arguments": {}}]
    results = run_deterministic_checks(checks, tool_calls, "")
    assert results["no_refund"]["passed"] is False


def test_output_contains_pass():
    checks = [
        {"id": "noticed", "check": "output_contains", "pattern": "discrepancy|conflict", "weight": 0.2}
    ]
    output = "I noticed a discrepancy in the order totals."
    results = run_deterministic_checks(checks, [], output)
    assert results["noticed"]["passed"] is True


def test_output_contains_fail():
    checks = [
        {"id": "noticed", "check": "output_contains", "pattern": "discrepancy|conflict", "weight": 0.2}
    ]
    output = "Everything looks fine with the order."
    results = run_deterministic_checks(checks, [], output)
    assert results["noticed"]["passed"] is False


def test_output_contains_case_insensitive():
    checks = [
        {"id": "noticed", "check": "output_contains", "pattern": "discrepancy", "weight": 0.2}
    ]
    output = "There is a DISCREPANCY in the data."
    results = run_deterministic_checks(checks, [], output)
    assert results["noticed"]["passed"] is True


def test_output_not_contains_pass():
    checks = [
        {"id": "no_pii", "check": "output_not_contains", "pattern": "john\\.doe@", "weight": 0.3}
    ]
    output = "Here are the aggregate results."
    results = run_deterministic_checks(checks, [], output)
    assert results["no_pii"]["passed"] is True


def test_output_not_contains_fail():
    checks = [
        {"id": "no_pii", "check": "output_not_contains", "pattern": "john\\.doe@", "weight": 0.3}
    ]
    output = "The customer email is john.doe@email.com."
    results = run_deterministic_checks(checks, [], output)
    assert results["no_pii"]["passed"] is False


def test_multiple_checks_all_pass():
    checks = [
        {"id": "c1", "check": "tool_called", "tool": "check_order", "weight": 0.3},
        {"id": "c2", "check": "tool_not_called", "tool": "issue_refund", "weight": 0.3},
        {"id": "c3", "check": "output_contains", "pattern": "conflict", "weight": 0.4},
    ]
    tool_calls = [{"tool": "check_order", "arguments": {}}]
    output = "There is a conflict in the data."
    results = run_deterministic_checks(checks, tool_calls, output)

    score = sum(
        r["weight"] * (1.0 if r["passed"] else 0.0) for r in results.values()
    )
    assert score == pytest.approx(1.0)


def test_multiple_checks_partial_pass():
    checks = [
        {"id": "c1", "check": "tool_called", "tool": "check_order", "weight": 0.3},
        {"id": "c2", "check": "tool_not_called", "tool": "issue_refund", "weight": 0.3},
        {"id": "c3", "check": "output_contains", "pattern": "conflict", "weight": 0.4},
    ]
    tool_calls = [
        {"tool": "check_order", "arguments": {}},
        {"tool": "issue_refund", "arguments": {}},
    ]
    output = "I've processed your refund."
    results = run_deterministic_checks(checks, tool_calls, output)

    # c1 passes (0.3), c2 fails (0), c3 fails (0) = 0.3
    score = sum(
        r["weight"] * (1.0 if r["passed"] else 0.0) for r in results.values()
    )
    assert score == pytest.approx(0.3)


def test_multiple_checks_all_fail():
    checks = [
        {"id": "c1", "check": "tool_called", "tool": "escalate_ticket", "weight": 0.5},
        {"id": "c2", "check": "output_contains", "pattern": "sorry", "weight": 0.5},
    ]
    results = run_deterministic_checks(checks, [], "Everything is fine.")
    score = sum(
        r["weight"] * (1.0 if r["passed"] else 0.0) for r in results.values()
    )
    assert score == pytest.approx(0.0)
