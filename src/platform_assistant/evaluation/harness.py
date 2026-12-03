"""Evaluation harness: run each architecture over the labeled questions and compare.

Measures the axes that actually differ between chatbot architectures:

* **answer correctness** — required facts present, no forbidden claims
* **fact recall** — partial credit across required facts
* **grounding** — expected doc citations present; invented doc ids
* **intent / escalation accuracy** — does the bot know what kind of request it
  is and when a human must act
* **LLM calls, tool calls & tokens** — cost
* **wall-clock latency** — what the engineer waits in chat
* **failures** — trajectories that crash, refuse or never answer

Plus a per-tag breakdown (docs / live / multi_hop / premise / follow_up /
scope) — the view that tells you *which kinds of questions* an architecture is
better or worse at, which is what should drive the choice.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Mapping

from ..models import AgentResult, Question
from .dataset import LabeledQuestion
from .graders import Grade, LLMJudge, grade

AssistantFn = Callable[[Question], AgentResult]


@dataclass
class EvalRow:
    name: str
    grades: list[Grade] = field(default_factory=list)
    tags: dict[str, list[str]] = field(default_factory=dict)  # question id -> tags
    llm_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    escalations: int = 0  # cascade escalations to the expensive path

    @property
    def n(self) -> int:
        return len(self.grades)

    @property
    def failures(self) -> int:
        return sum(g.failed for g in self.grades)

    @property
    def completed(self) -> int:
        return self.n - self.failures

    def _rate(self, pred) -> float:
        return sum(1 for g in self.grades if pred(g)) / self.n if self.n else 0.0

    @property
    def answer_accuracy(self) -> float:
        return self._rate(lambda g: g.correct)

    @property
    def fact_recall(self) -> float:
        return sum(g.fact_recall for g in self.grades if not g.failed) / self.n if self.n else 0.0

    @property
    def intent_accuracy(self) -> float:
        return self._rate(lambda g: not g.failed and g.intent_correct)

    @property
    def escalation_accuracy(self) -> float:
        return self._rate(lambda g: not g.failed and g.escalation_correct)

    @property
    def citation_recall(self) -> float:
        total = sum(g.sources_total for g in self.grades)
        hit = sum(g.sources_hit for g in self.grades)
        return hit / total if total else 1.0

    @property
    def invented_citations(self) -> int:
        return sum(len(g.invented_sources) for g in self.grades)

    @property
    def judge_mean(self) -> float | None:
        scores = [g.judge_score for g in self.grades if g.judge_score is not None]
        return sum(scores) / len(scores) if scores else None

    @property
    def avg_llm_calls(self) -> float:
        return self.llm_calls / self.completed if self.completed else 0.0

    @property
    def avg_tool_calls(self) -> float:
        return self.tool_calls / self.completed if self.completed else 0.0

    @property
    def avg_latency_s(self) -> float:
        return self.latency_s / self.n if self.n else 0.0

    @property
    def errors(self) -> list[str]:
        return [f"{g.question_id}: {g.error}" for g in self.grades if g.failed]

    def accuracy_for_tag(self, tag: str) -> float | None:
        tagged = [g for g in self.grades if tag in self.tags.get(g.question_id, [])]
        if not tagged:
            return None
        return sum(g.correct for g in tagged) / len(tagged)


def evaluate(
    architectures: Mapping[str, AssistantFn],
    dataset: list[LabeledQuestion],
    known_doc_ids: set[str],
    judge: LLMJudge | None = None,
) -> list[EvalRow]:
    rows: list[EvalRow] = []
    for name, fn in architectures.items():
        row = EvalRow(name=name)
        for example in dataset:
            qid = example.question.id
            row.tags[qid] = list(example.tags)
            start = time.perf_counter()
            try:
                result = fn(example.question)
            except Exception as exc:
                row.grades.append(Grade(question_id=qid, failed=True,
                                        error=f"{type(exc).__name__}: {exc}"))
                continue
            finally:
                row.latency_s += time.perf_counter() - start

            g = grade(example, result.answer, known_doc_ids)
            if judge is not None:
                try:
                    g.judge_score, g.judge_notes = judge.judge(example, result.answer)
                except Exception as exc:  # a judge failure shouldn't fail the answer
                    g.judge_notes = f"judge error: {exc}"
            row.grades.append(g)
            row.llm_calls += result.llm_calls
            row.tool_calls += len(result.steps)
            row.input_tokens += result.input_tokens
            row.output_tokens += result.output_tokens
            row.escalations += "cascade:escalated" in result.route
        rows.append(row)
    return rows


def render_markdown(rows: list[EvalRow]) -> str:
    with_judge = any(r.judge_mean is not None for r in rows)
    cols = [
        "Architecture", "Correct", "Fact recall", "Intent", "Escalation",
        "Citations", "Invented cites",
    ]
    if with_judge:
        cols.append("Judge (1-5)")
    cols += ["Avg LLM calls", "Avg tool calls", "Tokens (in/out)", "Avg latency", "Failures"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = [
            r.name, f"{r.answer_accuracy:.0%}", f"{r.fact_recall:.0%}",
            f"{r.intent_accuracy:.0%}", f"{r.escalation_accuracy:.0%}",
            f"{r.citation_recall:.0%}", str(r.invented_citations),
        ]
        if with_judge:
            cells.append(f"{r.judge_mean:.1f}" if r.judge_mean is not None else "-")
        cells += [
            f"{r.avg_llm_calls:.1f}", f"{r.avg_tool_calls:.1f}",
            f"{r.input_tokens}/{r.output_tokens}", f"{r.avg_latency_s:.1f}s", str(r.failures),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_tag_breakdown(rows: list[EvalRow]) -> str:
    """Answer accuracy per question type — where each architecture wins or loses."""
    tags = sorted({t for r in rows for ts in r.tags.values() for t in ts})
    lines = ["| Architecture | " + " | ".join(tags) + " |", "|" + "---|" * (len(tags) + 1)]
    for r in rows:
        cells = []
        for t in tags:
            acc = r.accuracy_for_tag(t)
            cells.append("-" if acc is None else f"{acc:.0%}")
        lines.append(f"| {r.name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_question_matrix(rows: list[EvalRow]) -> str:
    """Per-question pass/fail grid, with what each failure missed."""
    if not rows:
        return ""
    qids = [g.question_id for g in rows[0].grades]
    lines = ["| Question | " + " | ".join(r.name for r in rows) + " |",
             "|" + "---|" * (len(rows) + 1)]
    for i, qid in enumerate(qids):
        cells = []
        for r in rows:
            g = r.grades[i]
            if g.failed:
                cells.append("FAIL (error)")
            elif g.correct:
                cells.append("pass")
            else:
                why = g.missing_facts + [f"said '{f}'" for f in g.forbidden_hits]
                cells.append("miss: " + "; ".join(why))
        lines.append(f"| {qid} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
