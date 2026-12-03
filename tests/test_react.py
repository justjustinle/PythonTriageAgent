import json

import pytest
from conftest import answer_payload

from platform_assistant import Intent, ReActAgent, ScriptedBackend
from platform_assistant.llm import LLMResponse, ToolCall


def _submit(**overrides):
    return LLMResponse(
        tool_calls=(ToolCall(id="tc_final", name="submit_answer", input=answer_payload(**overrides)),),
        stop_reason="tool_use",
        input_tokens=500,
        output_tokens=80,
    )


def test_react_chains_lookups_then_submits(executor, question):
    backend = ScriptedBackend(
        [
            LLMResponse(
                text="Find the owning team first.",
                tool_calls=(ToolCall(id="tc_1", name="lookup_service", input={"service": "notif-service"}),),
                stop_reason="tool_use",
            ),
            LLMResponse(
                tool_calls=(ToolCall(id="tc_2", name="search_docs", input={"query": "secrets vault"}),),
                stop_reason="tool_use",
            ),
            _submit(),
        ]
    )
    result = ReActAgent(backend, executor).run(question)

    assert result.answer.intent is Intent.HOW_TO
    assert "secret/growth/notif-service" in result.answer.answer
    assert result.llm_calls == 3
    assert [s.tool for s in result.steps] == ["lookup_service", "search_docs"]

    # Second request echoes the tool_use block and returns its result in one
    # user message with a matching tool_use_id.
    second = backend.calls[1]
    assistant_turn = second.messages[1]
    assert any(b.get("type") == "tool_use" and b["id"] == "tc_1" for b in assistant_turn["content"])
    (block,) = second.messages[2]["content"]
    assert block["tool_use_id"] == "tc_1"
    assert json.loads(block["content"])["team"] == "growth"


def test_react_echoes_raw_content_including_thinking(executor, question):
    raw = (
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "tool_use", "id": "tc_1", "name": "check_platform_status", "input": {"component": "ci"}},
    )
    backend = ScriptedBackend(
        [
            LLMResponse(
                tool_calls=(ToolCall(id="tc_1", name="check_platform_status", input={"component": "ci"}),),
                stop_reason="tool_use",
                raw_content=raw,
            ),
            _submit(),
        ]
    )
    ReActAgent(backend, executor).run(question)
    assert backend.calls[1].messages[1]["content"] == list(raw)


def test_react_nudges_when_model_replies_in_prose(executor, question):
    backend = ScriptedBackend([LLMResponse(text="It's in Vault.", stop_reason="end_turn"), _submit()])
    result = ReActAgent(backend, executor).run(question)
    assert result.answer.sources == ["DOC-103"]
    assert "submit_answer" in backend.calls[1].messages[-1]["content"]


def test_react_raises_after_max_steps(executor, question):
    never_submits = LLMResponse(
        tool_calls=(ToolCall(id="tc", name="check_platform_status", input={"component": "ci"}),),
        stop_reason="tool_use",
    )
    with pytest.raises(RuntimeError, match="did not submit"):
        ReActAgent(ScriptedBackend([never_submits] * 3), executor, max_steps=3).run(question)


def test_react_tool_errors_are_fed_back_not_raised(executor, question):
    backend = ScriptedBackend(
        [
            LLMResponse(tool_calls=(ToolCall(id="tc_1", name="lookup_service", input={}),), stop_reason="tool_use"),
            _submit(),
        ]
    )
    result = ReActAgent(backend, executor).run(question)
    assert result.steps[0].is_error
    (block,) = backend.calls[1].messages[2]["content"]
    assert block["is_error"] is True
