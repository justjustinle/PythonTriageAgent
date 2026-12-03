"""Cascade pattern: cheap path first, escalate to an agent when unsure.

Runs a cheap architecture (typically RAG) and accepts its answer when the
model is confident. Otherwise it reruns the question on an expensive agentic
architecture (typically ReAct) and returns that answer instead. Cost and tokens
of both attempts are counted.

This is the shape most production chatbots end up with: the bulk of traffic is
answerable from docs, and agentic investigation is reserved for the long tail.
Its quality depends on the cheap path's confidence being *calibrated* — the
eval harness tells you whether it is, and where to put the threshold.
"""

from __future__ import annotations

from ..models import AgentResult, Question
from .reflection import AssistantStrategy


class CascadeAssistant:
    def __init__(
        self,
        primary: AssistantStrategy,
        fallback: AssistantStrategy,
        confidence_threshold: float = 0.75,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.confidence_threshold = confidence_threshold

    def run(self, question: Question) -> AgentResult:
        first = self.primary.run(question)
        if first.answer.confidence >= self.confidence_threshold:
            first.route.append("cascade:primary")
            return first

        second = self.fallback.run(question)
        second.steps = first.steps + second.steps
        second.llm_calls += first.llm_calls
        second.input_tokens += first.input_tokens
        second.output_tokens += first.output_tokens
        second.route = first.route + ["cascade:escalated"] + second.route
        return second
