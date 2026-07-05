"""Evaluation harness: run each architecture over the labeled set and compare.

Measures the axes that actually differ between architectures:

* **category / priority accuracy** — decision quality
* **LLM calls & tokens** — cost
* **tool calls** — external load and a proxy for latency
* **wall-clock latency** — end-to-end responsiveness
* **failure rate** — trajectories that crash or never submit

Accuracy alone doesn't pick an architecture; the trade-off surface does. The
README discusses how to read these numbers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Mapping

from ..models import AgentResult, Ticket
from .dataset import LabeledTicket

TriageFn = Callable[[Ticket], AgentResult]


@dataclass
class EvalRow:
    name: str
    n: int = 0
    failures: int = 0
    category_correct: int = 0
    priority_correct: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    errors: list[str] = field(default_factory=list)

    @property
    def category_accuracy(self) -> float:
        return self.category_correct / self.n if self.n else 0.0

    @property
    def priority_accuracy(self) -> float:
        return self.priority_correct / self.n if self.n else 0.0

    @property
    def avg_llm_calls(self) -> float:
        completed = self.n - self.failures
        return self.llm_calls / completed if completed else 0.0

    @property
    def avg_tool_calls(self) -> float:
        completed = self.n - self.failures
        return self.tool_calls / completed if completed else 0.0


def evaluate(
    architectures: Mapping[str, TriageFn],
    dataset: list[LabeledTicket],
) -> list[EvalRow]:
    rows: list[EvalRow] = []
    for name, fn in architectures.items():
        row = EvalRow(name=name)
        for example in dataset:
            row.n += 1
            start = time.perf_counter()
            try:
                result = fn(example.ticket)
            except Exception as exc:
                row.failures += 1
                row.errors.append(f"{example.ticket.id}: {exc}")
                continue
            finally:
                row.latency_s += time.perf_counter() - start

            if result.decision.category == example.expected_category:
                row.category_correct += 1
            if result.decision.priority == example.expected_priority:
                row.priority_correct += 1
            row.llm_calls += result.llm_calls
            row.tool_calls += len(result.steps)
            row.input_tokens += result.input_tokens
            row.output_tokens += result.output_tokens
        rows.append(row)
    return rows


def render_markdown(rows: list[EvalRow]) -> str:
    header = (
        "| Architecture | Category acc. | Priority acc. | Avg LLM calls | "
        "Avg tool calls | Tokens (in/out) | Latency | Failures |\n"
        "|---|---|---|---|---|---|---|---|"
    )
    lines = [header]
    for r in rows:
        lines.append(
            f"| {r.name} | {r.category_accuracy:.0%} | {r.priority_accuracy:.0%} | "
            f"{r.avg_llm_calls:.1f} | {r.avg_tool_calls:.1f} | "
            f"{r.input_tokens}/{r.output_tokens} | {r.latency_s:.1f}s | {r.failures} |"
        )
    return "\n".join(lines)
