from conftest import answer_payload

from platform_assistant import PlanAndExecuteAgent, ScriptedBackend
from platform_assistant.agents.plan_execute import PLAN_SCHEMA
from platform_assistant.knowledge import ANSWER_SCHEMA
from platform_assistant.llm import json_response


def test_plan_execute_runs_plan_then_synthesizes(executor, question):
    backend = ScriptedBackend(
        [
            json_response(
                {
                    "steps": [
                        {"tool": "lookup_service", "input": {"service": "notif-service"},
                         "reason": "Secret path depends on owning team"},
                        {"tool": "search_docs", "input": {"query": "secrets vault"},
                         "reason": "Secrets policy"},
                    ]
                }
            ),
            json_response(answer_payload()),
        ]
    )
    result = PlanAndExecuteAgent(backend, executor).run(question)

    assert result.llm_calls == 2  # fixed regardless of plan length — the point of the pattern
    assert [s.tool for s in result.steps] == ["lookup_service", "search_docs"]
    plan_call, synth_call = backend.calls
    assert plan_call.output_schema == PLAN_SCHEMA
    assert synth_call.output_schema == ANSWER_SCHEMA
    content = synth_call.messages[0]["content"]
    assert "--- Evidence ---" in content
    assert '"team": "growth"' in content


def test_plan_execute_handles_empty_plan(executor, question):
    backend = ScriptedBackend([json_response({"steps": []}),
                               json_response(answer_payload(intent="out_of_scope"))])
    result = PlanAndExecuteAgent(backend, executor).run(question)
    assert result.steps == []
    assert "(no evidence gathered)" in backend.calls[1].messages[0]["content"]


def test_plan_execute_truncates_runaway_plans(executor, question):
    long_plan = {"steps": [{"tool": "check_platform_status", "input": {"component": "ci"}, "reason": "r"}] * 10}
    backend = ScriptedBackend([json_response(long_plan), json_response(answer_payload())])
    result = PlanAndExecuteAgent(backend, executor, max_plan_steps=4).run(question)
    assert len(result.steps) == 4
