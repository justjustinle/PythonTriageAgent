from platform_assistant import ChatAnswer, Intent, Question, ScriptedBackend
from platform_assistant.evaluation import LLMJudge, LabeledQuestion, grade
from platform_assistant.llm import json_response

EXAMPLE = LabeledQuestion(
    question=Question(id="Q-1", text="I need prod access"),
    expected_intent=Intent.ACCESS_REQUEST,
    required_facts=(("plat access request prod",), ("on-call", "oncall")),
    forbidden=("standing access is granted",),
    expected_sources=("DOC-106",),
    reference="plat access request prod; on-call approves.",
)
KNOWN = {"DOC-106", "DOC-101"}


def test_grade_correct_answer_ignores_backticks_and_case():
    answer = ChatAnswer(answer="Run `plat access request prod --reason x`. The On-Call approves.",
                        intent=Intent.ACCESS_REQUEST, sources=["DOC-106"])
    g = grade(EXAMPLE, answer, KNOWN)
    assert g.correct
    assert g.intent_correct and g.escalation_correct
    assert g.sources_hit == 1 and g.invented_sources == []


def test_grade_flags_missing_facts_forbidden_and_invented_citations():
    answer = ChatAnswer(answer="Standing access is granted via the admin portal.",
                        intent=Intent.HOW_TO, sources=["DOC-555"], escalate=True)
    g = grade(EXAMPLE, answer, KNOWN)
    assert not g.correct
    assert g.facts_hit == 0 and len(g.missing_facts) == 2
    assert g.forbidden_hits == ["standing access is granted"]
    assert g.invented_sources == ["DOC-555"]
    assert not g.intent_correct and not g.escalation_correct


def test_llm_judge_sends_reference_and_parses_score():
    backend = ScriptedBackend([json_response({"score": 4, "notes": "minor omission"})])
    answer = ChatAnswer(answer="Use plat access request prod.", intent=Intent.ACCESS_REQUEST)
    score, notes = LLMJudge(backend).judge(EXAMPLE, answer)
    assert score == 4 and notes == "minor omission"
    content = backend.calls[0].messages[0]["content"]
    assert "--- Reference answer ---" in content and "Use plat access request prod." in content


def test_negated_policy_is_not_flagged_and_answer_kept():
    from platform_assistant.evaluation import LABELED_QUESTIONS

    q07 = next(q for q in LABELED_QUESTIONS if q.question.id == "Q-07")
    answer = ChatAnswer(
        answer="Run plat access request prod --reason x. On-call approves; it expires after 4 hours. "
               "Standing production access is not granted.",
        intent=Intent.ACCESS_REQUEST, sources=["DOC-106"])
    g = grade(q07, answer, {"DOC-106"})
    assert g.correct
    assert g.answer.startswith("Run plat access")


def test_missing_fact_alternatives_do_not_break_markdown_tables():
    answer = ChatAnswer(answer="nothing useful", intent=Intent.ACCESS_REQUEST)
    g = grade(EXAMPLE, answer, KNOWN)
    assert all("|" not in m for m in g.missing_facts)


def _q(qid):
    from platform_assistant.evaluation import LABELED_QUESTIONS

    return next(q for q in LABELED_QUESTIONS if q.question.id == qid)


def test_forbidden_phrase_preceded_by_no_is_not_flagged():
    answer = ChatAnswer(
        answer="Production kubectl access is just-in-time only; no standing access is granted. "
               "Run plat access request prod --reason x. On-call approves; it expires after 4 hours.",
        intent=Intent.ACCESS_REQUEST, sources=["DOC-106"])
    g = grade(_q("Q-07"), answer, {"DOC-106"})
    assert g.forbidden_hits == []
    assert g.correct


def test_forbidden_phrase_is_flagged_when_asserted_even_if_also_negated_elsewhere():
    answer = ChatAnswer(answer="No standing access is granted by default, but standing access is "
                               "granted to tier-1 owners.", intent=Intent.ACCESS_REQUEST)
    g = grade(EXAMPLE, answer, KNOWN)
    assert g.forbidden_hits == ["standing access is granted"]


def test_premise_accepts_doesnt_support_phrasings():
    for text in ("The platform doesn't support Java 21.",
                 "Java 21 is not a supported runtime on the platform.",
                 "Java 21 isn't a supported runtime (DOC-108)."):
        answer = ChatAnswer(answer=text, intent=Intent.HOW_TO, sources=["DOC-108"])
        assert grade(_q("Q-08"), answer, {"DOC-108"}).correct, text
