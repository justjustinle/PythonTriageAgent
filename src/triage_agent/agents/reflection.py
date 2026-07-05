"""Reflection pattern: draft, critique, revise.

Wraps any inner triage strategy (router, ReAct, plan-and-execute) and adds a
critic pass: a second schema-constrained call reviews the draft decision
against the gathered evidence and either approves it or supplies a revision.

This buys accuracy on the failure mode where the drafting pass anchors on the
ticket's surface wording (e.g. "billing page is broken" → billing, when the
evidence shows a product bug) at the cost of one extra LLM call per ticket.
"""

from __future__ import annotations

import json
from typing import Protocol

from ..llm import LLMBackend
from ..models import AgentResult, Ticket, TriageDecision
from ..router import TRIAGE_SCHEMA


class TriageStrategy(Protocol):
    def run(self, ticket: Ticket) -> AgentResult: ...


CRITIQUE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["approve", "revise"]},
        "critique": {"type": "string"},
        "revision": {
            "anyOf": [TRIAGE_SCHEMA, {"type": "null"}],
        },
    },
    "required": ["verdict", "critique", "revision"],
    "additionalProperties": False,
}

CRITIC_SYSTEM_PROMPT = """\
You are a senior support-triage reviewer. You receive a ticket, the evidence
gathered while triaging it, and a draft triage decision.

Check the draft against the evidence, not the ticket's surface wording:
- Is the category what the evidence shows, or what the customer assumed?
- Does the priority match the account tier and blast radius?
- Would the assigned queue actually own this problem?

If the draft holds up, verdict "approve" with revision null. If it doesn't,
verdict "revise" with a corrected decision in revision. Revise only for
substantive errors — do not churn wording."""


class ReflectionAgent:
    def __init__(self, inner: TriageStrategy, backend: LLMBackend) -> None:
        self.inner = inner
        self.backend = backend

    def run(self, ticket: Ticket) -> AgentResult:
        result = self.inner.run(ticket)
        draft = result.decision

        evidence = "\n".join(
            f"[{s.tool}({json.dumps(s.tool_input)})] -> {s.result}" for s in result.steps
        ) or "(no tools were used)"
        draft_json = json.dumps(
            {
                "category": draft.category.value,
                "priority": draft.priority.value,
                "summary": draft.summary,
                "rationale": draft.rationale,
            }
        )

        critique_response = self.backend.complete(
            system=CRITIC_SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"{ticket.render()}\n\n--- Evidence ---\n{evidence}"
                        f"\n\n--- Draft decision ---\n{draft_json}"
                    ),
                }
            ],
            output_schema=CRITIQUE_SCHEMA,
            max_tokens=1024,
        )
        result.llm_calls += 1
        result.input_tokens += critique_response.input_tokens
        result.output_tokens += critique_response.output_tokens

        critique = json.loads(critique_response.text)
        if critique["verdict"] == "revise" and critique.get("revision"):
            result.decision = TriageDecision.from_dict(critique["revision"])
        return result
