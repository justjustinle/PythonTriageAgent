"""Reflection pattern: draft, critique, revise.

Wraps any inner architecture (closed-book, RAG, ReAct, plan-and-execute) and
adds a critic pass: a second schema-constrained call reviews the draft answer
against the gathered evidence and either approves it or supplies a revision.

For a chatbot the critic targets the failure modes that hurt most: commands or
doc ids that aren't in the evidence (hallucination), following a wrong premise
("upgrade to Java 21" when it isn't supported), and missing policy constraints
(approvals, deploy windows). Cost: +1 LLM call per question.
"""

from __future__ import annotations

import json
from typing import Protocol

from ..knowledge import ANSWER_GUIDELINES, ANSWER_SCHEMA
from ..llm import LLMBackend
from ..models import AgentResult, ChatAnswer, Question, render_evidence


class AssistantStrategy(Protocol):
    def run(self, question: Question) -> AgentResult: ...


CRITIQUE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["approve", "revise"]},
        "critique": {"type": "string"},
        "revision": {"anyOf": [ANSWER_SCHEMA, {"type": "null"}]},
    },
    "required": ["verdict", "critique", "revision"],
    "additionalProperties": False,
}

CRITIC_SYSTEM_PROMPT = f"""\
You are a senior platform engineer reviewing a draft reply from the platform
enablement assistant. You receive the engineer's question, the evidence the
assistant gathered, and the draft.

Check the draft against the evidence:
- Is every command, path, channel and doc id supported by the evidence? Remove
  or correct anything invented.
- Does it follow a false premise the evidence contradicts?
- Does it miss a constraint from the evidence (approvals, windows, limits)?
- Are intent and escalation right?

If the draft holds up, verdict "approve" with revision null. Otherwise verdict
"revise" with the corrected full answer in revision. Revise only for
substantive errors — do not churn wording.

{ANSWER_GUIDELINES}"""


class ReflectionAgent:
    def __init__(self, inner: AssistantStrategy, backend: LLMBackend) -> None:
        self.inner = inner
        self.backend = backend

    def run(self, question: Question) -> AgentResult:
        result = self.inner.run(question)
        draft_json = json.dumps(result.answer.to_dict())
        evidence = render_evidence(result.steps, empty="(no evidence was gathered)")

        critique_response = self.backend.complete(
            system=CRITIC_SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"{question.render()}\n\n--- Evidence ---\n{evidence}"
                        f"\n\n--- Draft answer ---\n{draft_json}"
                    ),
                }
            ],
            output_schema=CRITIQUE_SCHEMA,
        )
        result.add_usage(critique_response)

        critique = json.loads(critique_response.text)
        if critique["verdict"] == "revise" and critique.get("revision"):
            result.answer = ChatAnswer.from_dict(critique["revision"])
            result.route.append("reflection:revised")
        else:
            result.route.append("reflection:approved")
        return result
