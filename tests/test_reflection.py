from triage_agent import Category, Priority, ReflectionAgent, ScriptedBackend, TriageRouter
from triage_agent.llm import json_response


def _router_draft(category="billing", priority="medium"):
    return json_response(
        {
            "category": category,
            "priority": priority,
            "summary": "Draft summary",
            "rationale": "Draft rationale",
            "confidence": 0.7,
        }
    )


def test_reflection_keeps_approved_draft(ticket):
    backend = ScriptedBackend(
        [
            _router_draft(),
            json_response({"verdict": "approve", "critique": "Evidence supports it.", "revision": None}),
        ]
    )
    agent = ReflectionAgent(inner=TriageRouter(backend), backend=backend)
    result = agent.run(ticket)

    assert result.decision.category is Category.BILLING
    assert result.llm_calls == 2  # draft + critique

    critic_call = backend.calls[1]
    prompt = critic_call.messages[0]["content"]
    assert "--- Draft decision ---" in prompt
    assert "Charged twice" in prompt


def test_reflection_applies_revision(ticket):
    backend = ScriptedBackend(
        [
            _router_draft(category="billing", priority="medium"),
            json_response(
                {
                    "verdict": "revise",
                    "critique": "Payments component is degraded — this is a product incident.",
                    "revision": {
                        "category": "bug",
                        "priority": "high",
                        "summary": "Billing page failing due to degraded payments component",
                        "rationale": "Service status shows payments degraded.",
                        "confidence": 0.9,
                    },
                }
            ),
        ]
    )
    agent = ReflectionAgent(inner=TriageRouter(backend), backend=backend)
    result = agent.run(ticket)

    assert result.decision.category is Category.BUG
    assert result.decision.priority is Priority.HIGH
    assert result.decision.queue == "engineering"
