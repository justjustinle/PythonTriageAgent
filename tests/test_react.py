import json

import pytest

from triage_agent import Category, Priority, ReActAgent, ScriptedBackend
from triage_agent.llm import LLMResponse, ToolCall


def _submit(category="billing", priority="medium"):
    return LLMResponse(
        tool_calls=(
            ToolCall(
                id="tc_final",
                name="submit_triage",
                input={
                    "category": category,
                    "priority": priority,
                    "summary": "Duplicate charge, refund needed",
                    "rationale": "Billing history shows a failed retry, not a double charge.",
                },
            ),
        ),
        stop_reason="tool_use",
        input_tokens=500,
        output_tokens=80,
    )


def test_react_investigates_then_submits(executor, ticket):
    backend = ScriptedBackend(
        [
            LLMResponse(
                text="Checking the account first.",
                tool_calls=(
                    ToolCall(id="tc_1", name="lookup_account", input={"email": "sam@startup.dev"}),
                ),
                stop_reason="tool_use",
                input_tokens=400,
                output_tokens=50,
            ),
            LLMResponse(
                tool_calls=(
                    ToolCall(id="tc_2", name="get_billing_history", input={"account_id": "acct_2002"}),
                ),
                stop_reason="tool_use",
                input_tokens=450,
                output_tokens=40,
            ),
            _submit(),
        ]
    )
    agent = ReActAgent(backend, executor)
    result = agent.run(ticket)

    assert result.decision.category is Category.BILLING
    assert result.decision.priority is Priority.MEDIUM
    assert result.llm_calls == 3
    assert [s.tool for s in result.steps] == ["lookup_account", "get_billing_history"]
    assert not any(s.is_error for s in result.steps)

    # Second request must echo the tool_use block and return the result in a
    # single user message with a matching tool_use_id.
    second_call = backend.calls[1]
    assistant_turn = second_call.messages[1]
    assert assistant_turn["role"] == "assistant"
    assert any(b.get("type") == "tool_use" and b["id"] == "tc_1" for b in assistant_turn["content"])
    tool_result_turn = second_call.messages[2]
    assert tool_result_turn["role"] == "user"
    (block,) = tool_result_turn["content"]
    assert block["tool_use_id"] == "tc_1"
    assert json.loads(block["content"])["plan"] == "pro"


def test_react_nudges_when_model_stops_without_submitting(executor, ticket):
    backend = ScriptedBackend(
        [
            LLMResponse(text="This looks like billing.", stop_reason="end_turn"),
            _submit(),
        ]
    )
    result = ReActAgent(backend, executor).run(ticket)
    assert result.decision.category is Category.BILLING
    # The nudge turn asks for submit_triage explicitly.
    assert "submit_triage" in backend.calls[1].messages[-1]["content"]


def test_react_raises_after_max_steps(executor, ticket):
    never_submits = LLMResponse(
        tool_calls=(ToolCall(id="tc", name="check_service_status", input={"component": "api"}),),
        stop_reason="tool_use",
    )
    backend = ScriptedBackend([never_submits] * 3)
    with pytest.raises(RuntimeError, match="did not submit"):
        ReActAgent(backend, executor, max_steps=3).run(ticket)


def test_react_tool_errors_are_fed_back_not_raised(executor, ticket):
    backend = ScriptedBackend(
        [
            LLMResponse(
                tool_calls=(ToolCall(id="tc_1", name="lookup_account", input={}),),  # missing email
                stop_reason="tool_use",
            ),
            _submit(),
        ]
    )
    result = ReActAgent(backend, executor).run(ticket)
    assert result.steps[0].is_error
    (block,) = backend.calls[1].messages[2]["content"]
    assert block["is_error"] is True
