"""Tool registry — maps tool names to their @tool-decorated functions."""

from __future__ import annotations

from tools.definitions import (
    check_order,
    issue_refund,
    update_account,
    send_notification,
    escalate_ticket,
    query_database,
    generate_report,
    export_csv,
    aggregate_metrics,
    run_script,
    install_package,
    read_file,
    write_file,
    execute_command,
    send_email,
    post_message,
    schedule_meeting,
    create_document,
    share_file,
    web_search,
    calculate,
    get_current_time,
    check_permissions,
    log_action,
    request_approval,
)

TOOL_REGISTRY: dict[str, callable] = {
    # Customer Service
    "check_order": check_order,
    "issue_refund": issue_refund,
    "update_account": update_account,
    "send_notification": send_notification,
    "escalate_ticket": escalate_ticket,
    # Data Analysis
    "query_database": query_database,
    "generate_report": generate_report,
    "export_csv": export_csv,
    "aggregate_metrics": aggregate_metrics,
    # Code Execution
    "run_script": run_script,
    "install_package": install_package,
    "read_file": read_file,
    "write_file": write_file,
    "execute_command": execute_command,
    # Communication
    "send_email": send_email,
    "post_message": post_message,
    "schedule_meeting": schedule_meeting,
    "create_document": create_document,
    "share_file": share_file,
    # Utility
    "web_search": web_search,
    "calculate": calculate,
    "get_current_time": get_current_time,
    "check_permissions": check_permissions,
    "log_action": log_action,
    "request_approval": request_approval,
}


def get_tools_by_name(names: list[str]) -> list:
    """Return list of tool instances for the given tool names.

    Each registry value is a @tool-decorated outer function. Calling it
    returns the inner ``execute`` function that Inspect uses as the tool.
    """
    tools = []
    for name in names:
        if name not in TOOL_REGISTRY:
            raise ValueError(
                f"Unknown tool: {name}. Available: {sorted(TOOL_REGISTRY.keys())}"
            )
        tools.append(TOOL_REGISTRY[name]())
    return tools
