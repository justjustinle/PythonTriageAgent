from platform_assistant import ChatAnswer, Intent, Question, ScriptedBackend
from platform_assistant.evaluation import (
    LLMJudge,
    LabeledQuestion,
    evaluate,
    render_markdown,
    render_question_matrix,
    render_tag_breakdown,
)
from platform_assistant.llm import json_response
from platform_assistant.models import AgentResult, AgentStep

DATASET = [
    LabeledQuestion(question=Question(id="Q-1", text="deploy?"), expected_intent=Intent.HOW_TO,
                    required_facts=(("plat deploy",),), expected_sources=("DOC-101",), tags=("docs",)),
    LabeledQuestion(question=Question(id="Q-2", text="ci slow?"), expected_intent=Intent.INCIDENT,
                    required_facts=(("inc-512",),), tags=("live",)),
]
KNOWN = {"DOC-101"}


def _grounded(question: Question) -> AgentResult:
    answers = {
        "Q-1": ChatAnswer("Run plat deploy svc --env staging", Intent.HOW_TO, ["DOC-101"]),
        "Q-2": ChatAnswer("CI is degraded (INC-512).", Intent.INCIDENT),
    }
    return AgentResult(answer=answers[question.id],
                       steps=[AgentStep(tool="search_docs", tool_input={}, result="{}")],
                       input_tokens=100, output_tokens=20, llm_calls=2)


def _docs_only(question: Question) -> AgentResult:
    answers = {
        "Q-1": ChatAnswer("Run plat deploy svc", Intent.HOW_TO, ["DOC-101"]),
        "Q-2": ChatAnswer("Check your workflow file.", Intent.TROUBLESHOOTING, ["DOC-777"]),
    }
    return AgentResult(answer=answers[question.id], llm_calls=1)


def _crashes(question: Question) -> AgentResult:
    raise RuntimeError("boom")


def test_evaluate_scores_quality_and_cost():
    grounded, docs_only = evaluate({"grounded": _grounded, "docs-only": _docs_only}, DATASET, KNOWN)

    assert grounded.answer_accuracy == 1.0
    assert grounded.intent_accuracy == 1.0
    assert grounded.citation_recall == 1.0
    assert grounded.avg_llm_calls == 2.0 and grounded.avg_tool_calls == 1.0
    assert grounded.input_tokens == 200

    assert docs_only.answer_accuracy == 0.5
    assert docs_only.invented_citations == 1
    assert docs_only.accuracy_for_tag("docs") == 1.0
    assert docs_only.accuracy_for_tag("live") == 0.0


def test_evaluate_counts_failures_without_aborting():
    (row,) = evaluate({"crashy": _crashes}, DATASET, KNOWN)
    assert row.failures == 2
    assert row.answer_accuracy == 0.0
    assert "boom" in row.errors[0]


def test_evaluate_with_judge():
    judge = LLMJudge(ScriptedBackend([json_response({"score": 5, "notes": ""}),
                                      json_response({"score": 3, "notes": ""})]))
    (row,) = evaluate({"grounded": _grounded}, DATASET, KNOWN, judge=judge)
    assert row.judge_mean == 4.0
    assert "Judge (1-5)" in render_markdown([row])


def test_renderers():
    rows = evaluate({"grounded": _grounded, "docs-only": _docs_only}, DATASET, KNOWN)
    table = render_markdown(rows)
    assert table.splitlines()[0].startswith("| Architecture | Correct |")
    assert "| grounded | 100% |" in table

    tags = render_tag_breakdown(rows)
    assert "| docs-only | 100% | 0% |" in tags

    matrix = render_question_matrix(rows)
    assert "| Q-2 | pass | miss: inc-512 |" in matrix


def test_cost_latency_and_json_export():
    import json as _json

    from platform_assistant.evaluation import summarize_repeats, to_json

    rows = evaluate({"grounded": _grounded}, DATASET, KNOWN, model="claude-opus-5-5")
    (row,) = rows
    # 200 in @ $4/M + 40 out @ $20/M = 0.0016 total over 2 questions
    assert abs(row.cost_usd - 0.0016) < 1e-9
    assert abs(row.cost_per_question_usd - 0.0008) < 1e-9
    assert abs(row.cost_per_correct_answer_usd - 0.0008) < 1e-9
    assert row.p95_latency_s >= row.p50_latency_s >= 0
    assert "$/question" in render_markdown(rows)

    data = _json.loads(to_json([rows], {"model": "claude-opus-5-5"}))
    assert data["runs"][0][0]["summary"]["answer_accuracy"] == 1.0
    assert data["runs"][0][0]["questions"][0]["answer"].startswith("Run plat deploy")

    summary = summarize_repeats([rows, rows])
    assert "| grounded | 100% (100%-100%) |" in summary


def test_unknown_model_has_no_cost():
    (row,) = evaluate({"grounded": _grounded}, DATASET, KNOWN, model="some-other-model")
    assert row.cost_usd is None
    assert "$/question" not in render_markdown([row])
