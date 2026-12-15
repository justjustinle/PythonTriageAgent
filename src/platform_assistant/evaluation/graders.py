"""Grading free-text chatbot answers.

Two graders, used together:

* :func:`grade` — deterministic and free. Checks required facts, forbidden
  claims, intent, escalation, citation recall and invented citations. Catches
  the objective failures (wrong command, missing step, hallucinated doc id) and
  is stable across runs, so it is the headline metric.
* :class:`LLMJudge` — optional. Scores the answer 1-5 against a reference
  answer for the things string matching can't see (tone, clarity, whether a
  premise was actually corrected). Costs one LLM call per answer and has its
  own variance; use it as a secondary signal, ideally with a different (or at
  least fixed) model from the ones being compared.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..llm import LLMBackend
from ..models import ChatAnswer
from .dataset import LabeledQuestion


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("`", "").lower()).strip()


#: A negation within the two words before a forbidden phrase, as in "**no**
#: standing access is granted" or "don't commit it".
_NEGATED_PREFIX = re.compile(
    r"\b(no|not|never|don'?t|do not|doesn'?t|does not|isn'?t|is not|without)\s+(\S+\s+){0,1}$"
)


def _asserts(text: str, phrase: str) -> bool:
    """True if ``phrase`` appears in ``text`` at least once without a negation just before it."""
    phrase = _normalize(phrase)
    start = text.find(phrase)
    while start != -1:
        if not _NEGATED_PREFIX.search(text[max(0, start - 30):start]):
            return True
        start = text.find(phrase, start + 1)
    return False


@dataclass
class Grade:
    question_id: str
    answer: str = ""
    latency_s: float = 0.0
    route: list[str] = field(default_factory=list)
    facts_hit: int = 0
    facts_total: int = 0
    missing_facts: list[str] = field(default_factory=list)
    forbidden_hits: list[str] = field(default_factory=list)
    intent_correct: bool = False
    escalation_correct: bool = False
    sources_hit: int = 0
    sources_total: int = 0
    invented_sources: list[str] = field(default_factory=list)
    judge_score: int | None = None
    judge_notes: str = ""
    failed: bool = False
    error: str = ""

    @property
    def correct(self) -> bool:
        """All required facts present and no forbidden claims."""
        return not self.failed and self.facts_hit == self.facts_total and not self.forbidden_hits

    @property
    def fact_recall(self) -> float:
        return self.facts_hit / self.facts_total if self.facts_total else 1.0


def grade(example: LabeledQuestion, answer: ChatAnswer, known_doc_ids: set[str]) -> Grade:
    text = _normalize(answer.answer)
    g = Grade(question_id=example.question.id, answer=answer.answer)

    g.facts_total = len(example.required_facts)
    for alternatives in example.required_facts:
        if any(_normalize(alt) in text for alt in alternatives):
            g.facts_hit += 1
        else:
            g.missing_facts.append(" / ".join(alternatives))

    g.forbidden_hits = [f for f in example.forbidden if _asserts(text, f)]
    g.intent_correct = answer.intent == example.expected_intent
    g.escalation_correct = answer.escalate == example.should_escalate

    cited = {s.strip().upper() for s in answer.sources}
    g.sources_total = len(example.expected_sources)
    g.sources_hit = sum(1 for s in example.expected_sources if s in cited)
    g.invented_sources = sorted(s for s in cited if s not in known_doc_ids)
    return g


JUDGE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "notes": {"type": "string"},
    },
    "required": ["score", "notes"],
    "additionalProperties": False,
}

JUDGE_SYSTEM_PROMPT = """\
You grade replies from an internal developer-platform assistant. You get the
engineer's question, a reference answer written by the platform team, and the
assistant's reply.

Score 1-5:
5 = fully correct and actionable; matches the reference on every substantive point
4 = correct, minor omission that wouldn't block the engineer
3 = partially correct; engineer would need to ask again
2 = mostly wrong or missing the key step
1 = wrong, invented commands/policies, or harmful advice

Judge substance, not style or length. A reply that adds plausible but
unsupported commands should lose points even if the rest is right."""


class LLMJudge:
    def __init__(self, backend: LLMBackend) -> None:
        self.backend = backend

    def judge(self, example: LabeledQuestion, answer: ChatAnswer) -> tuple[int, str]:
        response = self.backend.complete(
            system=JUDGE_SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"{example.question.render()}\n\n"
                        f"--- Reference answer ---\n{example.reference}\n\n"
                        f"--- Assistant reply ---\n{answer.answer}"
                    ),
                }
            ],
            output_schema=JUDGE_SCHEMA,
        )
        data = json.loads(response.text)
        return int(data["score"]), data["notes"]
