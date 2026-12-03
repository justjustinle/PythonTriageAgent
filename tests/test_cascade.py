from conftest import answer_payload

from platform_assistant import CascadeAssistant, ClosedBookAssistant, ScriptedBackend
from platform_assistant.llm import json_response


def test_cascade_accepts_confident_primary(question):
    cheap = ScriptedBackend([json_response(answer_payload(confidence=0.9), input_tokens=100)])
    expensive = ScriptedBackend([])
    result = CascadeAssistant(ClosedBookAssistant(cheap), ClosedBookAssistant(expensive)).run(question)
    assert result.route == ["cascade:primary"]
    assert expensive.calls == []


def test_cascade_escalates_and_sums_cost(question):
    cheap = ScriptedBackend([json_response(answer_payload(confidence=0.3, answer="unsure"), input_tokens=100)])
    expensive = ScriptedBackend([json_response(answer_payload(confidence=0.95), input_tokens=900)])
    result = CascadeAssistant(
        ClosedBookAssistant(cheap), ClosedBookAssistant(expensive), confidence_threshold=0.75
    ).run(question)
    assert result.route == ["cascade:escalated", "cascade:reason=low-confidence"]
    assert result.answer.answer != "unsure"
    assert result.llm_calls == 2
    assert result.input_tokens == 1000


def test_cascade_escalates_confident_answer_that_hedges(question):
    """The failure seen live: RAG says 'replace <team>' but reports 0.9 confidence."""
    hedged = answer_payload(confidence=0.9,
                            answer="vault kv put secret/<team>/notif-service KEY=v (replace <team> with your team name)")
    cheap = ScriptedBackend([json_response(hedged)])
    expensive = ScriptedBackend([json_response(answer_payload(confidence=0.95))])
    result = CascadeAssistant(ClosedBookAssistant(cheap), ClosedBookAssistant(expensive)).run(question)
    assert "cascade:reason=hedge" in result.route
    assert "secret/growth/notif-service" in result.answer.answer


def test_hedge_detection_ignores_generic_placeholders():
    from platform_assistant import ChatAnswer, Intent
    from platform_assistant.agents.cascade import find_hedges

    generic = ChatAnswer("Run plat deploy <service> --env staging.", Intent.HOW_TO)
    assert find_hedges(generic) == []
    punting = ChatAnswer("I can't see the current CI state; check platform status.", Intent.INCIDENT)
    assert len(find_hedges(punting)) == 2


def test_cascade_hedge_detection_can_be_disabled(question):
    hedged = answer_payload(confidence=0.9, answer="use secret/<team>/x")
    result = CascadeAssistant(
        ClosedBookAssistant(ScriptedBackend([json_response(hedged)])),
        ClosedBookAssistant(ScriptedBackend([])),
        hedge_patterns=None,
    ).run(question)
    assert result.route == ["cascade:primary"]
