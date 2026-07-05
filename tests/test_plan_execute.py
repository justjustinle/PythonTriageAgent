from triage_agent import Category, PlanAndExecuteAgent, Priority, ScriptedBackend
from triage_agent.llm import json_response
from triage_agent.agents.plan_execute import PLAN_SCHEMA
from triage_agent.router import TRIAGE_SCHEMA


def test_plan_execute_runs_plan_then_synthesizes(executor, ticket):
    backend = ScriptedBackend(
        [
            json_response(
                {
                    "steps": [
                        {
                            "tool": "lookup_account",
                            "input": {"email": "sam@startup.dev"},
                            "reason": "Plan tier affects priority",
                        },
                        {
                            "tool": "get_billing_history",
                            "input": {"account_id": "acct_2002"},
                            "reason": "Verify the double-charge claim",
                        },
                    ]
                },
                input_tokens=300,
                output_tokens=90,
            ),
            json_response(
                {
                    "category": "billing",
                    "priority": "medium",
                    "summary": "Claimed duplicate charge; history shows one failed retry",
                    "rationale": "Invoices show paid/paid/failed — not a double charge.",
                    "confidence": 0.85,
                },
                input_tokens=700,
                output_tokens=70,
            ),
        ]
    )
    result = PlanAndExecuteAgent(backend, executor).run(ticket)

    assert result.decision.category is Category.BILLING
    assert result.decision.priority is Priority.MEDIUM
    # Exactly two LLM calls regardless of plan length — the architecture's point.
    assert result.llm_calls == 2
    assert [s.tool for s in result.steps] == ["lookup_account", "get_billing_history"]

    plan_call, synth_call = backend.calls
    assert plan_call.output_schema == PLAN_SCHEMA
    assert synth_call.output_schema == TRIAGE_SCHEMA
    # Synthesis prompt must carry the gathered evidence.
    assert "acct_2002" in synth_call.messages[0]["content"]
    assert "--- Evidence ---" in synth_call.messages[0]["content"]


def test_plan_execute_handles_empty_plan(executor, ticket):
    backend = ScriptedBackend(
        [
            json_response({"steps": []}),
            json_response(
                {
                    "category": "feature_request",
                    "priority": "low",
                    "summary": "Feature ask",
                    "rationale": "No evidence needed.",
                    "confidence": 0.9,
                }
            ),
        ]
    )
    result = PlanAndExecuteAgent(backend, executor).run(ticket)
    assert result.steps == []
    assert "(no evidence gathered)" in backend.calls[1].messages[0]["content"]


def test_plan_execute_truncates_runaway_plans(executor, ticket):
    long_plan = {
        "steps": [
            {"tool": "check_service_status", "input": {"component": "api"}, "reason": "r"}
        ]
        * 10
    }
    backend = ScriptedBackend(
        [
            json_response(long_plan),
            json_response(
                {
                    "category": "bug",
                    "priority": "medium",
                    "summary": "s",
                    "rationale": "r",
                    "confidence": 0.5,
                }
            ),
        ]
    )
    result = PlanAndExecuteAgent(backend, executor, max_plan_steps=4).run(ticket)
    assert len(result.steps) == 4
