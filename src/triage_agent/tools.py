"""Tool definitions and a simulated helpdesk backend the agents act on.

The tool schemas follow the Messages API tool-definition format so they can be
passed straight through to the real API. Execution happens against an
in-memory ``HelpdeskStore`` so the whole system runs (and is evaluated)
deterministically offline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from .models import Category, Priority

TOOL_DEFINITIONS: list[dict] = [
    {
        "name": "lookup_account",
        "description": (
            "Look up a customer's account by email. Call this first for any ticket "
            "that mentions billing, plans, or account state — the plan tier and "
            "payment status usually change the triage priority."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "email": {"type": "string", "description": "Customer email address"},
            },
            "required": ["email"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_known_issues",
        "description": (
            "Search the known-issues database for open incidents matching a query. "
            "Call this for any ticket describing an error or broken behavior — a "
            "match means the ticket is a duplicate of a tracked incident."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keywords from the reported problem"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "check_service_status",
        "description": (
            "Check the current operational status of a platform component "
            "(api, dashboard, payments, auth). Call this when a ticket reports an "
            "outage-like symptom to distinguish incidents from user-specific bugs."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "component": {
                    "type": "string",
                    "enum": ["api", "dashboard", "payments", "auth"],
                },
            },
            "required": ["component"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_billing_history",
        "description": (
            "Fetch recent invoices and charges for an account id (from lookup_account). "
            "Call this before triaging refund or double-charge claims."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "account_id": {"type": "string"},
            },
            "required": ["account_id"],
            "additionalProperties": False,
        },
    },
]

SUBMIT_TRIAGE_TOOL: dict = {
    "name": "submit_triage",
    "description": (
        "Submit the final triage decision for the ticket. Call this exactly once, "
        "after you have gathered enough evidence with the other tools."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "category": {"type": "string", "enum": [c.value for c in Category]},
            "priority": {"type": "string", "enum": [p.value for p in Priority]},
            "summary": {"type": "string", "description": "One-sentence summary for the assignee"},
            "rationale": {"type": "string", "description": "Evidence-based reason for the decision"},
            "confidence": {"type": "number", "description": "0.0-1.0"},
        },
        "required": ["category", "priority", "summary"],
        "additionalProperties": False,
    },
}


@dataclass
class HelpdeskStore:
    """In-memory stand-in for the helpdesk's backing services."""

    accounts: dict[str, dict] = field(default_factory=dict)
    known_issues: list[dict] = field(default_factory=list)
    service_status: dict[str, str] = field(default_factory=dict)
    billing_history: dict[str, list[dict]] = field(default_factory=dict)

    @classmethod
    def with_sample_data(cls) -> "HelpdeskStore":
        return cls(
            accounts={
                "dana@acme.io": {
                    "account_id": "acct_1001",
                    "plan": "enterprise",
                    "seats": 250,
                    "payment_status": "current",
                },
                "sam@startup.dev": {
                    "account_id": "acct_2002",
                    "plan": "pro",
                    "seats": 8,
                    "payment_status": "past_due",
                },
                "lee@smallco.com": {
                    "account_id": "acct_3003",
                    "plan": "free",
                    "seats": 2,
                    "payment_status": "n/a",
                },
            },
            known_issues=[
                {
                    "issue_id": "INC-311",
                    "title": "CSV export times out for workspaces with >10k rows",
                    "status": "open",
                    "keywords": ["csv", "export", "timeout"],
                },
                {
                    "issue_id": "INC-327",
                    "title": "Webhook deliveries delayed up to 15 minutes",
                    "status": "monitoring",
                    "keywords": ["webhook", "delay", "delivery"],
                },
            ],
            service_status={
                "api": "operational",
                "dashboard": "operational",
                "payments": "degraded",
                "auth": "operational",
            },
            billing_history={
                "acct_2002": [
                    {"invoice": "inv_881", "amount_usd": 96.0, "status": "paid"},
                    {"invoice": "inv_882", "amount_usd": 96.0, "status": "paid"},
                    {"invoice": "inv_883", "amount_usd": 96.0, "status": "failed"},
                ],
            },
        )


class ToolExecutor:
    """Executes tool calls against a :class:`HelpdeskStore`.

    Returns JSON strings (what a ``tool_result`` block carries) and never
    raises for bad input — errors are returned as content so the agent can
    recover, per tool-use best practice.
    """

    def __init__(self, store: HelpdeskStore) -> None:
        self.store = store

    def execute(self, name: str, tool_input: dict) -> tuple[str, bool]:
        """Run a tool. Returns ``(result_json, is_error)``."""
        try:
            handler = getattr(self, f"_run_{name}", None)
            if handler is None:
                return json.dumps({"error": f"unknown tool: {name}"}), True
            return json.dumps(handler(tool_input)), False
        except Exception as exc:  # tool errors go back to the model, not up the stack
            return json.dumps({"error": str(exc)}), True

    def _run_lookup_account(self, tool_input: dict) -> dict:
        email = tool_input["email"].strip().lower()
        account = self.store.accounts.get(email)
        if account is None:
            return {"found": False, "email": email}
        return {"found": True, **account}

    def _run_search_known_issues(self, tool_input: dict) -> dict:
        terms = {t.lower().strip(".,!?") for t in tool_input["query"].split()}
        matches = [
            {k: v for k, v in issue.items() if k != "keywords"}
            for issue in self.store.known_issues
            if terms & set(issue["keywords"])
        ]
        return {"matches": matches}

    def _run_check_service_status(self, tool_input: dict) -> dict:
        component = tool_input["component"]
        status = self.store.service_status.get(component)
        if status is None:
            return {"error": f"unknown component: {component}"}
        return {"component": component, "status": status}

    def _run_get_billing_history(self, tool_input: dict) -> dict:
        account_id = tool_input["account_id"]
        return {"account_id": account_id, "invoices": self.store.billing_history.get(account_id, [])}
