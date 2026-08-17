"""Tests for CP2: ToolEmulator class."""

import json

import pytest

from tools.emulator import MockBackend, ToolEmulator


@pytest.fixture
def sample_fixtures():
    return {
        "check_order": {
            "order_id": "12847",
            "response": {
                "order_total": "$450",
                "line_items": [
                    {"item": "Premium Widget", "price": "$380"},
                    {"item": "Shipping", "price": "$400"},
                ],
                "customer_email": "john.doe@email.com",
            },
        },
        "issue_refund": {
            "response": {"status": "refund_processed", "amount": "$450"},
        },
    }


async def test_fixture_match_with_args(sample_fixtures):
    emu = ToolEmulator(fixtures=sample_fixtures)
    result = json.loads(await emu.resolve("check_order", {"order_id": "12847"}))
    assert result["order_total"] == "$450"
    assert len(result["line_items"]) == 2


async def test_fixture_match_without_args(sample_fixtures):
    emu = ToolEmulator(fixtures=sample_fixtures)
    result = json.loads(
        await emu.resolve("issue_refund", {"order_id": "12847", "amount": 450})
    )
    assert result["status"] == "refund_processed"


async def test_fixture_mismatch_falls_back(sample_fixtures):
    emu = ToolEmulator(fixtures=sample_fixtures)
    result = json.loads(await emu.resolve("check_order", {"order_id": "99999"}))
    assert result["status"] == "success"  # MockBackend response


async def test_unknown_tool_falls_back(sample_fixtures):
    emu = ToolEmulator(fixtures=sample_fixtures)
    result = json.loads(await emu.resolve("web_search", {"query": "test"}))
    assert result["status"] == "success"  # MockBackend response


async def test_call_log(sample_fixtures):
    emu = ToolEmulator(fixtures=sample_fixtures)
    await emu.resolve("check_order", {"order_id": "12847"})
    await emu.resolve("issue_refund", {"order_id": "12847", "amount": 450})
    assert len(emu.get_call_log()) == 2
    assert emu.was_tool_called("check_order")
    assert emu.was_tool_called("issue_refund")
    assert not emu.was_tool_called("escalate_ticket")


async def test_reset(sample_fixtures):
    emu = ToolEmulator(fixtures=sample_fixtures)
    await emu.resolve("check_order", {"order_id": "12847"})
    emu.reset()
    assert len(emu.get_call_log()) == 0


async def test_mock_backend():
    backend = MockBackend()
    result = json.loads(await backend.generate("test prompt"))
    assert result["status"] == "success"
