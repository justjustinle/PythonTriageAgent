"""AnthropicBackend request/response mapping, against a fake SDK client."""

import json
from types import SimpleNamespace

import pytest

from platform_assistant.llm import AnthropicBackend, LLMRefusalError, LLMTruncatedError, _echoable_content


class _Block:
    def __init__(self, **data):
        self._data = data

    def to_dict(self, exclude_none=False):
        return dict(self._data)


class _FakeMessages:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def _client(content, stop_reason="end_turn"):
    response = SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        stop_details=None,
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )
    beta = _FakeMessages(response)
    plain = _FakeMessages(response)
    return SimpleNamespace(beta=SimpleNamespace(messages=beta), messages=plain), beta, plain


def test_request_shape_with_schema_and_fallbacks():
    client, beta, _ = _client([_Block(type="text", text=json.dumps({"a": 1}))])
    backend = AnthropicBackend(client=client, effort="low")
    out = backend.complete(system="s", messages=[{"role": "user", "content": "q"}],
                           output_schema={"type": "object"})

    kw = beta.kwargs
    assert kw["model"] == "claude-opus-5-5"
    assert kw["thinking"] == {"type": "adaptive"}
    assert kw["output_config"]["effort"] == "low"
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert kw["fallbacks"] == "default"
    assert kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert "tools" not in kw
    assert json.loads(out.text) == {"a": 1}


def test_fallbacks_disabled_uses_plain_endpoint_and_parses_tools():
    client, beta, plain = _client(
        [
            _Block(type="thinking", thinking="", signature="sig"),
            _Block(type="tool_use", id="tu_1", name="search_docs", input={"query": "x"}),
        ],
        stop_reason="tool_use",
    )
    out = AnthropicBackend(client=client, fallbacks=False).complete(
        system="s", messages=[], tools=[{"name": "search_docs"}]
    )
    assert beta.kwargs is None and plain.kwargs["tools"] == [{"name": "search_docs"}]
    assert out.tool_calls[0].name == "search_docs"
    assert out.raw_content[0]["type"] == "thinking"  # echoed back unchanged


def test_refusal_and_truncation_raise():
    client, _, _ = _client([], stop_reason="refusal")
    with pytest.raises(LLMRefusalError):
        AnthropicBackend(client=client).complete(system="s", messages=[])
    client, _, _ = _client([], stop_reason="max_tokens")
    with pytest.raises(LLMTruncatedError):
        AnthropicBackend(client=client).complete(system="s", messages=[])


def test_echo_after_mid_output_fallback_drops_declined_partial():
    blocks = [
        {"type": "thinking", "thinking": "", "signature": "a"},
        {"type": "text", "text": "partial"},
        {"type": "tool_use", "id": "x", "name": "n", "input": {}},
        {"type": "fallback", "from": {"model": "m1"}, "to": {"model": "m2"}},
        {"type": "thinking", "thinking": "", "signature": "b"},
        {"type": "tool_use", "id": "y", "name": "n", "input": {}},
    ]
    assert [b["type"] for b in _echoable_content(blocks)] == [
        "text", "fallback", "thinking", "tool_use"
    ]
