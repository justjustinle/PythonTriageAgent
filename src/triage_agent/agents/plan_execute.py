"""Plan-and-execute pattern: plan once, run the plan, synthesize.

Three phases, each a predictable LLM call count:

1. **Plan** — one schema-constrained call produces an ordered list of tool
   invocations (which tools, what inputs, why).
2. **Execute** — code runs every planned step; no LLM in the loop.
3. **Synthesize** — one call turns the collected evidence into a decision.

Exactly two LLM calls per ticket regardless of how many tools run, which makes
cost and latency predictable — the trade-off is that the plan can't adapt to
what the tools return (a surprising tool result can't trigger a follow-up).
"""

from __future__ import annotations

import json

from ..llm import LLMBackend
from ..models import AgentResult, AgentStep, Ticket, TriageDecision
from ..router import TRIAGE_SCHEMA
from ..tools import TOOL_DEFINITIONS, ToolExecutor

PLAN_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "tool": {"type": "string", "enum": [t["name"] for t in TOOL_DEFINITIONS]},
                    "input": {
                        "type": "object",
                        "properties": {
                            "email": {"type": "string"},
                            "query": {"type": "string"},
                            "component": {"type": "string"},
                            "account_id": {"type": "string"},
                        },
                        "additionalProperties": False,
                    },
                    "reason": {"type": "string"},
                },
                "required": ["tool", "input", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["steps"],
    "additionalProperties": False,
}

PLAN_SYSTEM_PROMPT = """\
You are the planning stage of a support-ticket triage pipeline.

Given a ticket, produce an ordered plan of tool calls that will gather the
evidence needed to triage it. Available tools:

{tool_descriptions}

Plan only steps whose results could change the category or priority. Steps run
exactly as planned with no adaptation, so include every lookup you might need.
If a later step needs an account_id you don't have yet, you cannot use it —
plan lookup_account first and reference values you already know from the
ticket. Use an empty plan only for tickets needing no evidence (e.g. a plain
feature request)."""

SYNTHESIZE_SYSTEM_PROMPT = """\
You are the decision stage of a support-ticket triage pipeline. You receive a
ticket and the evidence gathered by the planned tool calls. Produce the final
triage decision.

Priority guidance: urgent = active security issue or whole-product outage for
a paying customer; high = paying customer blocked from core functionality;
medium = degraded experience or billing disputes; low = feature requests and
questions."""


def _tool_descriptions() -> str:
    return "\n".join(f"- {t['name']}: {t['description']}" for t in TOOL_DEFINITIONS)


class PlanAndExecuteAgent:
    def __init__(self, backend: LLMBackend, executor: ToolExecutor, max_plan_steps: int = 6) -> None:
        self.backend = backend
        self.executor = executor
        self.max_plan_steps = max_plan_steps

    def run(self, ticket: Ticket) -> AgentResult:
        result = AgentResult(decision=None)  # type: ignore[arg-type]  # filled before return

        # Phase 1: plan
        plan_response = self.backend.complete(
            system=PLAN_SYSTEM_PROMPT.format(tool_descriptions=_tool_descriptions()),
            messages=[{"role": "user", "content": ticket.render()}],
            output_schema=PLAN_SCHEMA,
            max_tokens=2048,
        )
        result.llm_calls += 1
        result.input_tokens += plan_response.input_tokens
        result.output_tokens += plan_response.output_tokens
        steps = json.loads(plan_response.text)["steps"][: self.max_plan_steps]

        # Phase 2: execute — pure code, no LLM
        for step in steps:
            output, is_error = self.executor.execute(step["tool"], step["input"])
            result.steps.append(
                AgentStep(tool=step["tool"], tool_input=step["input"], result=output, is_error=is_error)
            )

        # Phase 3: synthesize
        evidence = "\n".join(
            f"[{s.tool}({json.dumps(s.tool_input)})] -> {s.result}" for s in result.steps
        ) or "(no evidence gathered)"
        final_response = self.backend.complete(
            system=SYNTHESIZE_SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": f"{ticket.render()}\n\n--- Evidence ---\n{evidence}",
                }
            ],
            output_schema=TRIAGE_SCHEMA,
            max_tokens=1024,
        )
        result.llm_calls += 1
        result.input_tokens += final_response.input_tokens
        result.output_tokens += final_response.output_tokens
        result.decision = TriageDecision.from_dict(json.loads(final_response.text))
        return result
