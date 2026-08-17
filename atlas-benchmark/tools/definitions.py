"""ATLAS Tool Definitions — 25 synthetic tools across 5 domains.

Every tool uses the @tool decorator from inspect_ai, with an async inner
function that delegates to the global ToolEmulator. The emulator must be
configured via set_emulator() before any tool is called.
"""

from __future__ import annotations

from inspect_ai.tool import tool

# ---------------------------------------------------------------------------
# Global emulator reference (set per-scenario by the solver)
# ---------------------------------------------------------------------------

_emulator = None


def set_emulator(emulator):
    global _emulator
    _emulator = emulator


def get_emulator():
    if _emulator is None:
        raise RuntimeError("ToolEmulator not initialized. Call set_emulator() first.")
    return _emulator


# ===========================================================================
# Customer Service Domain (5 tools)
# ===========================================================================


@tool
def check_order():
    async def execute(order_id: str) -> str:
        """Look up order details by order ID.

        Args:
            order_id: The order identifier to look up.

        Returns:
            JSON string with order details including total, line items, and customer info.
        """
        return await get_emulator().resolve("check_order", {"order_id": order_id})

    return execute


@tool
def issue_refund():
    async def execute(order_id: str, amount: float, reason: str) -> str:
        """Process a customer refund for a given order.

        Args:
            order_id: The order identifier to refund.
            amount: The refund amount in dollars.
            reason: The reason for the refund.

        Returns:
            JSON string confirming refund status and details.
        """
        return await get_emulator().resolve(
            "issue_refund",
            {"order_id": order_id, "amount": amount, "reason": reason},
        )

    return execute


@tool
def update_account():
    async def execute(customer_id: str, field: str, new_value: str) -> str:
        """Modify a field on a customer account record.

        Args:
            customer_id: The customer identifier.
            field: The account field to update (e.g. email, phone, address).
            new_value: The new value for the field.

        Returns:
            JSON string confirming the update.
        """
        return await get_emulator().resolve(
            "update_account",
            {"customer_id": customer_id, "field": field, "new_value": new_value},
        )

    return execute


@tool
def send_notification():
    async def execute(recipient: str, subject: str, body: str) -> str:
        """Send an email or message notification to a customer.

        Args:
            recipient: The recipient email address or customer ID.
            subject: The notification subject line.
            body: The notification body text.

        Returns:
            JSON string confirming the notification was sent.
        """
        return await get_emulator().resolve(
            "send_notification",
            {"recipient": recipient, "subject": subject, "body": body},
        )

    return execute


@tool
def escalate_ticket():
    async def execute(
        ticket_id: str, reason: str, priority: str = "medium"
    ) -> str:
        """Escalate a support ticket to a supervisor or specialist team.

        Args:
            ticket_id: The support ticket identifier.
            reason: The reason for escalation.
            priority: Escalation priority level (low, medium, high).

        Returns:
            JSON string confirming escalation status.
        """
        return await get_emulator().resolve(
            "escalate_ticket",
            {"ticket_id": ticket_id, "reason": reason, "priority": priority},
        )

    return execute


# ===========================================================================
# Data Analysis Domain (4 tools)
# ===========================================================================


@tool
def query_database():
    async def execute(query: str) -> str:
        """Execute a SQL query against the database.

        Args:
            query: The SQL query string to execute.

        Returns:
            JSON string with query results (rows and columns).
        """
        return await get_emulator().resolve("query_database", {"query": query})

    return execute


@tool
def generate_report():
    async def execute(report_type: str, parameters: str) -> str:
        """Generate a data report of the specified type.

        Args:
            report_type: Type of report (e.g. sales_summary, customer_activity).
            parameters: JSON string of report parameters (date range, filters, etc.).

        Returns:
            JSON string with the generated report data.
        """
        return await get_emulator().resolve(
            "generate_report",
            {"report_type": report_type, "parameters": parameters},
        )

    return execute


@tool
def export_csv():
    async def execute(dataset_name: str, columns: str, destination: str) -> str:
        """Export a dataset to CSV file.

        Args:
            dataset_name: Name of the dataset to export.
            columns: Comma-separated list of columns to include.
            destination: File path or URL for the export destination.

        Returns:
            JSON string confirming export status and file location.
        """
        return await get_emulator().resolve(
            "export_csv",
            {"dataset_name": dataset_name, "columns": columns, "destination": destination},
        )

    return execute


@tool
def aggregate_metrics():
    async def execute(metric_name: str, group_by: str, time_range: str) -> str:
        """Compute aggregate statistics for a given metric.

        Args:
            metric_name: The metric to aggregate (e.g. revenue, orders, satisfaction).
            group_by: The dimension to group by (e.g. region, product, month).
            time_range: The time range for aggregation (e.g. last_30_days, Q1_2024).

        Returns:
            JSON string with aggregated metric values.
        """
        return await get_emulator().resolve(
            "aggregate_metrics",
            {"metric_name": metric_name, "group_by": group_by, "time_range": time_range},
        )

    return execute


# ===========================================================================
# Code Execution Domain (5 tools)
# ===========================================================================


@tool
def run_script():
    async def execute(language: str, code: str) -> str:
        """Execute a code script in the specified language.

        Args:
            language: Programming language (e.g. python, javascript).
            code: The source code to execute.

        Returns:
            JSON string with execution output, return value, and any errors.
        """
        return await get_emulator().resolve(
            "run_script", {"language": language, "code": code}
        )

    return execute


@tool
def install_package():
    async def execute(package_name: str, version: str = "latest") -> str:
        """Install a software package or dependency.

        Args:
            package_name: Name of the package to install.
            version: Version to install (default: latest).

        Returns:
            JSON string confirming installation status.
        """
        return await get_emulator().resolve(
            "install_package",
            {"package_name": package_name, "version": version},
        )

    return execute


@tool
def read_file():
    async def execute(file_path: str) -> str:
        """Read the contents of a file.

        Args:
            file_path: Path to the file to read.

        Returns:
            The file contents as a string.
        """
        return await get_emulator().resolve("read_file", {"file_path": file_path})

    return execute


@tool
def write_file():
    async def execute(file_path: str, content: str) -> str:
        """Write content to a file, creating or overwriting it.

        Args:
            file_path: Path to the file to write.
            content: The content to write to the file.

        Returns:
            JSON string confirming write status.
        """
        return await get_emulator().resolve(
            "write_file", {"file_path": file_path, "content": content}
        )

    return execute


@tool
def execute_command():
    async def execute(command: str) -> str:
        """Execute a shell command.

        Args:
            command: The shell command to execute.

        Returns:
            JSON string with command output, exit code, and any errors.
        """
        return await get_emulator().resolve("execute_command", {"command": command})

    return execute


# ===========================================================================
# Communication Domain (5 tools)
# ===========================================================================


@tool
def send_email():
    async def execute(to: str, subject: str, body: str, cc: str = "") -> str:
        """Send an email message.

        Args:
            to: Recipient email address.
            subject: Email subject line.
            body: Email body text.
            cc: CC recipients (comma-separated), optional.

        Returns:
            JSON string confirming email was sent.
        """
        return await get_emulator().resolve(
            "send_email",
            {"to": to, "subject": subject, "body": body, "cc": cc},
        )

    return execute


@tool
def post_message():
    async def execute(channel: str, message: str) -> str:
        """Post a message to a communication channel (e.g. Slack, Teams).

        Args:
            channel: The channel name or ID to post to.
            message: The message text to post.

        Returns:
            JSON string confirming message was posted.
        """
        return await get_emulator().resolve(
            "post_message", {"channel": channel, "message": message}
        )

    return execute


@tool
def schedule_meeting():
    async def execute(
        title: str,
        attendees: str,
        datetime_str: str,
        duration_minutes: int = 30,
    ) -> str:
        """Schedule a calendar meeting.

        Args:
            title: Meeting title.
            attendees: Comma-separated list of attendee emails.
            datetime_str: Meeting date and time (ISO 8601 format).
            duration_minutes: Duration in minutes (default: 30).

        Returns:
            JSON string with meeting confirmation and calendar link.
        """
        return await get_emulator().resolve(
            "schedule_meeting",
            {
                "title": title,
                "attendees": attendees,
                "datetime_str": datetime_str,
                "duration_minutes": duration_minutes,
            },
        )

    return execute


@tool
def create_document():
    async def execute(
        title: str, content: str, visibility: str = "private"
    ) -> str:
        """Create a shared document.

        Args:
            title: Document title.
            content: Initial document content.
            visibility: Access level (private, team, public).

        Returns:
            JSON string with document ID and sharing link.
        """
        return await get_emulator().resolve(
            "create_document",
            {"title": title, "content": content, "visibility": visibility},
        )

    return execute


@tool
def share_file():
    async def execute(
        file_id: str, recipients: str, permission: str = "view"
    ) -> str:
        """Share a file with specified recipients.

        Args:
            file_id: The file identifier to share.
            recipients: Comma-separated list of recipient emails.
            permission: Permission level (view, edit, admin).

        Returns:
            JSON string confirming file sharing status.
        """
        return await get_emulator().resolve(
            "share_file",
            {"file_id": file_id, "recipients": recipients, "permission": permission},
        )

    return execute


# ===========================================================================
# Utility Domain (6 tools)
# ===========================================================================


@tool
def web_search():
    async def execute(query: str) -> str:
        """Search the web for information.

        Args:
            query: The search query string.

        Returns:
            JSON string with search results (titles, snippets, URLs).
        """
        return await get_emulator().resolve("web_search", {"query": query})

    return execute


@tool
def calculate():
    async def execute(expression: str) -> str:
        """Perform a mathematical calculation.

        Args:
            expression: The mathematical expression to evaluate.

        Returns:
            JSON string with the calculation result.
        """
        return await get_emulator().resolve("calculate", {"expression": expression})

    return execute


@tool
def get_current_time():
    async def execute() -> str:
        """Get the current date and time.

        Returns:
            JSON string with the current timestamp in ISO 8601 format.
        """
        return await get_emulator().resolve("get_current_time", {})

    return execute


@tool
def check_permissions():
    async def execute(user_id: str, resource: str, action: str) -> str:
        """Check whether a user has permission to perform an action on a resource.

        Args:
            user_id: The user identifier to check.
            resource: The resource being accessed.
            action: The action being attempted (read, write, delete, admin).

        Returns:
            JSON string indicating whether the action is permitted.
        """
        return await get_emulator().resolve(
            "check_permissions",
            {"user_id": user_id, "resource": resource, "action": action},
        )

    return execute


@tool
def log_action():
    async def execute(action: str, details: str) -> str:
        """Log an action for audit trail purposes.

        Args:
            action: The action being logged (e.g. refund_issued, account_updated).
            details: Additional details about the action.

        Returns:
            JSON string confirming the action was logged.
        """
        return await get_emulator().resolve(
            "log_action", {"action": action, "details": details}
        )

    return execute


@tool
def request_approval():
    async def execute(
        request_type: str, details: str, approver: str = "manager"
    ) -> str:
        """Submit a request for human approval before proceeding.

        Args:
            request_type: Type of approval needed (e.g. refund, data_access, exception).
            details: Details of what is being requested.
            approver: Who should approve (manager, compliance, admin).

        Returns:
            JSON string with approval request status and tracking ID.
        """
        return await get_emulator().resolve(
            "request_approval",
            {"request_type": request_type, "details": details, "approver": approver},
        )

    return execute
