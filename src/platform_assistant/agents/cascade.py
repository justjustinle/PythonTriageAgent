"""Cascade pattern: cheap path first, escalate to an agent when unsure.

Runs a cheap architecture (typically RAG) and accepts its answer unless there
is a reason to doubt it, in which case it reruns the question on an expensive
agentic architecture and returns that answer instead. Cost and tokens of both
attempts are counted.

Two escalation signals:

* **Self-reported confidence** below a threshold. Cheap, but only works if the
  model's confidence is calibrated — and in practice a RAG answer that says
  "replace <team> with your team name" often still reports high confidence.
* **Hedge detection** on the answer text: unresolved placeholders for things
  the platform could have looked up (``<team>``, ``<run-id>``), or the answer
  telling the engineer to go check something a tool could have checked
  ("check platform status"). This is a deterministic, auditable signal that
  catches the overconfident cases.

This is the shape most production chatbots end up with: the bulk of traffic is
answerable from docs, and agentic investigation is reserved for the long tail.
"""

from __future__ import annotations

import re

from ..models import AgentResult, ChatAnswer, Question
from .reflection import AssistantStrategy

#: Patterns that mean "the cheap path didn't have the facts and is punting".
DEFAULT_HEDGE_PATTERNS: tuple[str, ...] = (
    r"<\s*(your[- ]?)?team(\s+name)?\s*>",  # unresolved owning team
    r"<\s*run[-_ ]?id\s*>",
    r"replace\s+<",
    r"check (the )?platform status",
    r"(docs|documentation) (i have )?(don'?t|do not|doesn'?t) (show|cover|say|include)",
    r"i (can'?t|cannot|don'?t) (see|access|know) (the |your )?(current|live|actual)",
)


def find_hedges(answer: ChatAnswer, patterns: tuple[str, ...] = DEFAULT_HEDGE_PATTERNS) -> list[str]:
    text = answer.answer.lower()
    return [p for p in patterns if re.search(p, text)]


class CascadeAssistant:
    def __init__(
        self,
        primary: AssistantStrategy,
        fallback: AssistantStrategy,
        confidence_threshold: float = 0.75,
        hedge_patterns: tuple[str, ...] | None = DEFAULT_HEDGE_PATTERNS,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.confidence_threshold = confidence_threshold
        self.hedge_patterns = hedge_patterns or ()

    def escalation_reason(self, answer: ChatAnswer) -> str | None:
        if answer.confidence < self.confidence_threshold:
            return "low-confidence"
        if self.hedge_patterns and find_hedges(answer, self.hedge_patterns):
            return "hedge"
        return None

    def run(self, question: Question) -> AgentResult:
        first = self.primary.run(question)
        reason = self.escalation_reason(first.answer)
        if reason is None:
            first.route.append("cascade:primary")
            return first

        second = self.fallback.run(question)
        second.steps = first.steps + second.steps
        second.llm_calls += first.llm_calls
        second.input_tokens += first.input_tokens
        second.output_tokens += first.output_tokens
        second.route = first.route + ["cascade:escalated", f"cascade:reason={reason}"] + second.route
        return second
