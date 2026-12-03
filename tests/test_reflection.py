from conftest import answer_payload

from platform_assistant import ClosedBookAssistant, Intent, ReflectionAgent, ScriptedBackend
from platform_assistant.llm import json_response


def test_reflection_keeps_approved_draft(question):
    backend = ScriptedBackend(
        [
            json_response(answer_payload()),
            json_response({"verdict": "approve", "critique": "Supported.", "revision": None}),
        ]
    )
    result = ReflectionAgent(inner=ClosedBookAssistant(backend), backend=backend).run(question)

    assert result.llm_calls == 2
    assert result.route == ["reflection:approved"]
    prompt = backend.calls[1].messages[0]["content"]
    assert "--- Draft answer ---" in prompt
    assert "(no evidence was gathered)" in prompt


def test_reflection_applies_revision(question):
    hallucinated = answer_payload(answer="Run `plat secrets add --service notif-service`.",
                                  sources=["DOC-999"])
    backend = ScriptedBackend(
        [
            json_response(hallucinated),
            json_response(
                {
                    "verdict": "revise",
                    "critique": "`plat secrets add` and DOC-999 are not in the evidence.",
                    "revision": answer_payload(),
                }
            ),
        ]
    )
    result = ReflectionAgent(inner=ClosedBookAssistant(backend), backend=backend).run(question)

    assert result.answer.intent is Intent.HOW_TO
    assert result.answer.sources == ["DOC-103"]
    assert result.route == ["reflection:revised"]
