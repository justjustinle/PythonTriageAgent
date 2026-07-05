"""Router/classifier pattern — the simplest triage architecture.

One schema-constrained LLM call maps a ticket to a category + priority, and
plain code routes it to the right queue. No tools, no loop. This is the
baseline the agentic architectures are measured against: cheapest and fastest,
but it cannot gather evidence (account tier, known incidents, service status)
before deciding.
"""

from __future__ import annotations

import json

from .llm import LLMBackend
from .models import AgentResult, Category, Priority, Ticket, TriageDecision

TRIAGE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": [c.value for c in Category]},
        "priority": {"type": "string", "enum": [p.value for p in Priority]},
        "summary": {"type": "string"},
        "rationale": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["category", "priority", "summary", "rationale", "confidence"],
    "additionalProperties": False,
}

ROUTER_SYSTEM_PROMPT = """\
You are a support-ticket triage classifier for a B2B SaaS product.

Classify each ticket into exactly one category and assign a priority:
- billing: charges, invoices, refunds, plan changes
- bug: product behaving incorrectly (errors, broken features)
- account_access: login problems, lockouts, password/SSO issues
- feature_request: asking for new functionality
- security: vulnerabilities, suspected breaches, data exposure
- other: anything that fits none of the above

Priority guidance: urgent = active security issue or a whole-product outage for
a paying customer; high = paying customer blocked from core functionality;
medium = degraded experience or billing disputes; low = feature requests and
questions.

Respond with the classification only."""


class TriageRouter:
    def __init__(self, backend: LLMBackend) -> None:
        self.backend = backend

    def route(self, ticket: Ticket) -> AgentResult:
        response = self.backend.complete(
            system=ROUTER_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": ticket.render()}],
            output_schema=TRIAGE_SCHEMA,
            max_tokens=1024,
        )
        decision = TriageDecision.from_dict(json.loads(response.text))
        return AgentResult(
            decision=decision,
            steps=[],
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            llm_calls=1,
        )

    # Satisfies the TriageStrategy protocol so the router composes with
    # ReflectionAgent and the eval harness like the agentic architectures.
    run = route
