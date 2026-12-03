"""Plan-and-execute pattern: plan once, run the plan, synthesize.

1. **Plan** — one schema-constrained call produces an ordered list of tool
   invocations (which tools, what inputs, why).
2. **Execute** — code runs every planned step; no LLM in the loop.
3. **Synthesize** — one call turns the collected evidence into the answer.

Exactly two LLM calls per question regardless of how many tools run —
predictable cost and latency. The trade-off: the plan can't react to what the
tools return. If ``lookup_service`` reveals the owning team, there is no
second chance to then fetch that team's quota unless the planner guessed it.
"""

from __future__ import annotations

import json

from ..baselines import PLATFORM_OVERVIEW
from ..knowledge import ANSWER_GUIDELINES, ANSWER_SCHEMA, TOOL_DEFINITIONS, ToolExecutor
from ..llm import LLMBackend
from ..models import AgentResult, AgentStep, ChatAnswer, Question, render_evidence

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
                            "query": {"type": "string"},
                            "service": {"type": "string"},
                            "component": {"type": "string"},
                            "team": {"type": "string"},
                            "run_id": {"type": "string"},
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
You are the planning stage of a platform enablement assistant for an internal
developer platform. Given an engineer's question, produce an ordered plan of
tool calls that gathers the evidence needed to answer it. Available tools:

{tool_descriptions}

Steps run exactly as planned with no adaptation, so include every lookup you
might need, using only values you already know from the question. Use an empty
plan only for questions needing no evidence (e.g. clearly out of scope)."""

SYNTHESIZE_SYSTEM_PROMPT = f"""\
{PLATFORM_OVERVIEW}

You are the answer stage. You receive the question and the evidence gathered
by the planned tool calls. Answer from the evidence.

{ANSWER_GUIDELINES}"""


def _tool_descriptions() -> str:
    return "\n".join(f"- {t['name']}: {t['description']}" for t in TOOL_DEFINITIONS)


class PlanAndExecuteAgent:
    def __init__(self, backend: LLMBackend, executor: ToolExecutor, max_plan_steps: int = 6) -> None:
        self.backend = backend
        self.executor = executor
        self.max_plan_steps = max_plan_steps

    def run(self, question: Question) -> AgentResult:
        result = AgentResult(answer=None)  # type: ignore[arg-type]  # filled before return

        # Phase 1: plan
        plan_response = self.backend.complete(
            system=PLAN_SYSTEM_PROMPT.format(tool_descriptions=_tool_descriptions()),
            messages=[{"role": "user", "content": question.render()}],
            output_schema=PLAN_SCHEMA,
        )
        result.add_usage(plan_response)
        steps = json.loads(plan_response.text)["steps"][: self.max_plan_steps]

        # Phase 2: execute — pure code, no LLM (parallelizable in production)
        for step in steps:
            output, is_error = self.executor.execute(step["tool"], step["input"])
            result.steps.append(
                AgentStep(tool=step["tool"], tool_input=step["input"], result=output, is_error=is_error)
            )

        # Phase 3: synthesize
        final_response = self.backend.complete(
            system=SYNTHESIZE_SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": f"{question.render()}\n\n--- Evidence ---\n{render_evidence(result.steps)}",
                }
            ],
            output_schema=ANSWER_SCHEMA,
        )
        result.add_usage(final_response)
        result.answer = ChatAnswer.from_dict(json.loads(final_response.text))
        return result
