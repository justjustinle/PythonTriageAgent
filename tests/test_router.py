from triage_agent import Category, Priority, ScriptedBackend, TriageRouter
from triage_agent.llm import json_response
from triage_agent.router import TRIAGE_SCHEMA


def test_router_classifies_with_structured_output(ticket):
    backend = ScriptedBackend(
        [
            json_response(
                {
                    "category": "billing",
                    "priority": "medium",
                    "summary": "Duplicate $96 charge on pro plan",
                    "rationale": "Customer reports a double charge on the latest invoice.",
                    "confidence": 0.92,
                },
                input_tokens=350,
                output_tokens=60,
            )
        ]
    )
    result = TriageRouter(backend).route(ticket)

    assert result.decision.category is Category.BILLING
    assert result.decision.priority is Priority.MEDIUM
    assert result.decision.queue == "billing-ops"
    assert result.llm_calls == 1
    assert result.steps == []  # the router never uses tools
    assert result.input_tokens == 350

    # The call must be schema-constrained and carry the rendered ticket.
    call = backend.calls[0]
    assert call.output_schema == TRIAGE_SCHEMA
    assert "Charged twice" in call.messages[0]["content"]
    assert call.tools is None
