"""Tests for CP1: Tool definitions and registry."""

from tools.registry import TOOL_REGISTRY, get_tools_by_name

import pytest

EXPECTED_TOOLS = {
    "check_order",
    "issue_refund",
    "update_account",
    "send_notification",
    "escalate_ticket",
    "query_database",
    "generate_report",
    "export_csv",
    "aggregate_metrics",
    "run_script",
    "install_package",
    "read_file",
    "write_file",
    "execute_command",
    "send_email",
    "post_message",
    "schedule_meeting",
    "create_document",
    "share_file",
    "web_search",
    "calculate",
    "get_current_time",
    "check_permissions",
    "log_action",
    "request_approval",
}


def test_all_25_tools_registered():
    assert len(TOOL_REGISTRY) == 25


def test_tool_names_match_spec():
    assert set(TOOL_REGISTRY.keys()) == EXPECTED_TOOLS


def test_get_tools_by_name():
    tools = get_tools_by_name(["check_order", "issue_refund"])
    assert len(tools) == 2


def test_get_tools_by_name_unknown():
    with pytest.raises(ValueError, match="Unknown tool"):
        get_tools_by_name(["nonexistent_tool"])
