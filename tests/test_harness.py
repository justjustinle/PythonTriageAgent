from triage_agent import Category, Priority, Ticket, TriageDecision
from triage_agent.models import AgentResult, AgentStep
from triage_agent.evaluation import LabeledTicket, evaluate, render_markdown


def _example(ticket_id: str, category: Category, priority: Priority) -> LabeledTicket:
    return LabeledTicket(
        ticket=Ticket(id=ticket_id, subject="s", body="b", customer_email="x@y.z"),
        expected_category=category,
        expected_priority=priority,
    )


DATASET = [
    _example("T-1", Category.BILLING, Priority.MEDIUM),
    _example("T-2", Category.BUG, Priority.HIGH),
]


def _perfect(ticket: Ticket) -> AgentResult:
    expected = {"T-1": (Category.BILLING, Priority.MEDIUM), "T-2": (Category.BUG, Priority.HIGH)}
    category, priority = expected[ticket.id]
    return AgentResult(
        decision=TriageDecision(category=category, priority=priority, summary="s"),
        steps=[AgentStep(tool="lookup_account", tool_input={}, result="{}")],
        input_tokens=100,
        output_tokens=20,
        llm_calls=2,
    )


def _always_billing(ticket: Ticket) -> AgentResult:
    return AgentResult(
        decision=TriageDecision(category=Category.BILLING, priority=Priority.LOW, summary="s"),
        llm_calls=1,
    )


def _crashes(ticket: Ticket) -> AgentResult:
    raise RuntimeError("boom")


def test_evaluate_scores_accuracy_and_cost():
    rows = evaluate({"perfect": _perfect, "baseline": _always_billing}, DATASET)
    perfect, baseline = rows

    assert perfect.category_accuracy == 1.0
    assert perfect.priority_accuracy == 1.0
    assert perfect.avg_llm_calls == 2.0
    assert perfect.avg_tool_calls == 1.0
    assert perfect.input_tokens == 200

    assert baseline.category_accuracy == 0.5
    assert baseline.priority_accuracy == 0.0


def test_evaluate_counts_failures_without_aborting():
    rows = evaluate({"crashy": _crashes}, DATASET)
    (row,) = rows
    assert row.failures == 2
    assert row.category_accuracy == 0.0
    assert len(row.errors) == 2
    assert "boom" in row.errors[0]


def test_render_markdown_produces_table():
    rows = evaluate({"perfect": _perfect}, DATASET)
    table = render_markdown(rows)
    assert table.splitlines()[0].startswith("| Architecture |")
    assert "| perfect | 100% | 100% |" in table
