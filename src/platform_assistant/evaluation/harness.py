"""Evaluation harness: run each architecture over the labeled questions and compare.

Measures the axes that actually differ between chatbot architectures:

* **answer correctness** — required facts present, no forbidden claims
* **fact recall** — partial credit across required facts
* **grounding** — expected doc citations present; invented doc ids
* **intent / escalation accuracy** — does the bot know what kind of request it
  is and when a human must act
* **cost** — LLM calls, tool calls, tokens, and estimated dollars per question
* **latency** — mean and p50/p95 per question (what the engineer waits in chat)
* **failures** — trajectories that crash, refuse or never answer

Plus a per-tag breakdown (docs / live / dependent / multi_hop / premise /
follow_up / scope) — the view that tells you *which kinds of questions* an
architecture is better or worse at — and a repeat-run summary, because a
single run of an LLM system is one sample, not a measurement.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Mapping

from ..models import AgentResult, Question
from .dataset import LabeledQuestion
from .graders import Grade, LLMJudge, grade

AssistantFn = Callable[[Question], AgentResult]

#: Standard API list prices, USD per million tokens (input, output). Output
#: tokens include thinking tokens. Ignores prompt-caching discounts, so these
#: are upper bounds for the cache-friendly architectures.
PRICING_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-fable-5-2": (8.00, 40.00),
}


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * pct
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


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
    price_per_mtok: tuple[float, float] | None = None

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
    def p50_latency_s(self) -> float:
        return _percentile([g.latency_s for g in self.grades], 0.50)

    @property
    def p95_latency_s(self) -> float:
        return _percentile([g.latency_s for g in self.grades], 0.95)

    @property
    def cost_usd(self) -> float | None:
        if self.price_per_mtok is None:
            return None
        in_price, out_price = self.price_per_mtok
        return (self.input_tokens * in_price + self.output_tokens * out_price) / 1_000_000

    @property
    def cost_per_question_usd(self) -> float | None:
        cost = self.cost_usd
        return cost / self.n if cost is not None and self.n else None

    @property
    def cost_per_correct_answer_usd(self) -> float | None:
        cost = self.cost_usd
        correct = sum(g.correct for g in self.grades)
        return cost / correct if cost is not None and correct else None

    @property
    def errors(self) -> list[str]:
        return [f"{g.question_id}: {g.error}" for g in self.grades if g.failed]

    def accuracy_for_tag(self, tag: str) -> float | None:
        tagged = [g for g in self.grades if tag in self.tags.get(g.question_id, [])]
        if not tagged:
            return None
        return sum(g.correct for g in tagged) / len(tagged)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "summary": {
                "n": self.n,
                "answer_accuracy": self.answer_accuracy,
                "fact_recall": self.fact_recall,
                "intent_accuracy": self.intent_accuracy,
                "escalation_accuracy": self.escalation_accuracy,
                "citation_recall": self.citation_recall,
                "invented_citations": self.invented_citations,
                "judge_mean": self.judge_mean,
                "avg_llm_calls": self.avg_llm_calls,
                "avg_tool_calls": self.avg_tool_calls,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "cost_usd": self.cost_usd,
                "cost_per_question_usd": self.cost_per_question_usd,
                "cost_per_correct_answer_usd": self.cost_per_correct_answer_usd,
                "avg_latency_s": self.avg_latency_s,
                "p50_latency_s": self.p50_latency_s,
                "p95_latency_s": self.p95_latency_s,
                "failures": self.failures,
                "escalations": self.escalations,
            },
            "by_tag": {
                t: self.accuracy_for_tag(t)
                for t in sorted({t for ts in self.tags.values() for t in ts})
            },
            "questions": [asdict(g) for g in self.grades],
        }


def evaluate(
    architectures: Mapping[str, AssistantFn],
    dataset: list[LabeledQuestion],
    known_doc_ids: set[str],
    judge: LLMJudge | None = None,
    model: str | None = None,
) -> list[EvalRow]:
    price = PRICING_PER_MTOK.get(model) if model else None
    rows: list[EvalRow] = []
    for name, fn in architectures.items():
        row = EvalRow(name=name, price_per_mtok=price)
        for example in dataset:
            qid = example.question.id
            row.tags[qid] = list(example.tags)
            start = time.perf_counter()
            try:
                result = fn(example.question)
            except Exception as exc:
                elapsed = time.perf_counter() - start
                row.latency_s += elapsed
                row.grades.append(Grade(question_id=qid, failed=True, latency_s=elapsed,
                                        error=f"{type(exc).__name__}: {exc}"))
                continue
            elapsed = time.perf_counter() - start
            row.latency_s += elapsed

            g = grade(example, result.answer, known_doc_ids)
            g.latency_s = elapsed
            g.route = list(result.route)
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
    with_cost = any(r.cost_usd is not None for r in rows)
    cols = [
        "Architecture", "Correct", "Fact recall", "Intent", "Escalation",
        "Citations", "Invented cites",
    ]
    if with_judge:
        cols.append("Judge (1-5)")
    cols += ["Avg LLM calls", "Avg tool calls", "Tokens (in/out)"]
    if with_cost:
        cols += ["$/question", "$/correct answer"]
    cols += ["Latency p50/p95", "Failures"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = [
            r.name, f"{r.answer_accuracy:.0%}", f"{r.fact_recall:.0%}",
            f"{r.intent_accuracy:.0%}", f"{r.escalation_accuracy:.0%}",
            f"{r.citation_recall:.0%}", str(r.invented_citations),
        ]
        if with_judge:
            cells.append(f"{r.judge_mean:.1f}" if r.judge_mean is not None else "-")
        cells += [f"{r.avg_llm_calls:.1f}", f"{r.avg_tool_calls:.1f}",
                  f"{r.input_tokens}/{r.output_tokens}"]
        if with_cost:
            per_q, per_ok = r.cost_per_question_usd, r.cost_per_correct_answer_usd
            cells += [f"${per_q:.4f}" if per_q is not None else "-",
                      f"${per_ok:.4f}" if per_ok is not None else "-"]
        cells += [f"{r.p50_latency_s:.1f}s / {r.p95_latency_s:.1f}s", str(r.failures)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_tag_breakdown(rows: list[EvalRow]) -> str:
    """Answer accuracy per question type — where each architecture wins or loses."""
    tags = sorted({t for r in rows for ts in r.tags.values() for t in ts})
    counts = {t: sum(t in ts for ts in rows[0].tags.values()) for t in tags} if rows else {}
    header = [f"{t} (n={counts[t]})" for t in tags]
    lines = ["| Architecture | " + " | ".join(header) + " |", "|" + "---|" * (len(tags) + 1)]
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


def summarize_repeats(runs: list[list[EvalRow]]) -> str:
    """Mean and min-max of key metrics across repeated runs of the same eval.

    LLM outputs vary run to run; differences smaller than the spread here are
    noise, not a ranking.
    """
    if not runs:
        return ""
    names = [r.name for r in runs[0]]
    lines = [
        f"| Architecture | Correct (mean, min-max over {len(runs)} runs) | "
        "$/question (mean) | Latency p50 (mean) |",
        "|---|---|---|---|",
    ]
    for i, name in enumerate(names):
        accs = [run[i].answer_accuracy for run in runs]
        costs = [run[i].cost_per_question_usd for run in runs if run[i].cost_per_question_usd is not None]
        p50s = [run[i].p50_latency_s for run in runs]
        cost_cell = f"${statistics.mean(costs):.4f}" if costs else "-"
        lines.append(
            f"| {name} | {statistics.mean(accs):.0%} ({min(accs):.0%}-{max(accs):.0%}) | "
            f"{cost_cell} | {statistics.mean(p50s):.1f}s |"
        )
    return "\n".join(lines)


def to_json(runs: list[list[EvalRow]], meta: dict | None = None) -> str:
    return json.dumps(
        {"meta": meta or {}, "runs": [[row.to_dict() for row in run] for run in runs]},
        indent=2,
    )
