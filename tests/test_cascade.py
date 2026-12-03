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
    assert result.route == ["cascade:escalated"]
    assert result.answer.answer != "unsure"
    assert result.llm_calls == 2
    assert result.input_tokens == 1000
