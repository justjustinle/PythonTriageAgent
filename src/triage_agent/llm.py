"""LLM backend abstraction.

All agent architectures talk to a small ``LLMBackend`` protocol instead of the
Anthropic SDK directly. This keeps two properties:

* the agent loops are written against real Messages-API shapes (tool_use /
  tool_result content blocks), so swapping in the real backend changes nothing;
* tests and offline evaluations run against ``ScriptedBackend`` with zero
  network access.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass(frozen=True)
class LLMResponse:
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    stop_reason: str = "end_turn"
    input_tokens: int = 0
    output_tokens: int = 0


class LLMBackend(Protocol):
    def complete(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        output_schema: dict | None = None,
        max_tokens: int = 4096,
    ) -> LLMResponse: ...


class AnthropicBackend:
    """Production backend on the Anthropic Messages API.

    Uses adaptive thinking (the recommended mode on Claude 4.6+ models) and
    ``output_config.format`` for schema-constrained responses.
    """

    def __init__(self, model: str = "claude-opus-4-8", client=None) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self._client = client
        self.model = model

    def complete(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        output_schema: dict | None = None,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        kwargs: dict = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": messages,
            "thinking": {"type": "adaptive"},
        }
        if tools:
            kwargs["tools"] = tools
        if output_schema is not None:
            kwargs["output_config"] = {
                "format": {"type": "json_schema", "schema": output_schema}
            }

        response = self._client.messages.create(**kwargs)

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(id=block.id, name=block.name, input=dict(block.input)))

        return LLMResponse(
            text="".join(text_parts),
            tool_calls=tuple(tool_calls),
            stop_reason=response.stop_reason or "end_turn",
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )


@dataclass
class RecordedCall:
    system: str
    messages: list[dict]
    tools: list[dict] | None
    output_schema: dict | None


class ScriptedBackend:
    """Deterministic backend for tests and offline evaluation.

    Yields pre-scripted responses in order and records every call it receives
    so tests can assert on the exact prompts the agents built.
    """

    def __init__(self, responses: Sequence[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[RecordedCall] = []

    def complete(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        output_schema: dict | None = None,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        # Deep-copy: agents mutate their messages list across the loop, and a
        # recorded call must be a snapshot of what this request actually saw.
        self.calls.append(
            RecordedCall(
                system=system,
                messages=copy.deepcopy(messages),
                tools=tools,
                output_schema=output_schema,
            )
        )
        if not self._responses:
            raise AssertionError("ScriptedBackend ran out of scripted responses")
        return self._responses.pop(0)


class RuleBackend:
    """Backend driven by a callable — useful for eval baselines and simulations."""

    def __init__(self, fn: Callable[[RecordedCall], LLMResponse]) -> None:
        self._fn = fn
        self.calls: list[RecordedCall] = []

    def complete(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        output_schema: dict | None = None,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        call = RecordedCall(
            system=system,
            messages=copy.deepcopy(messages),
            tools=tools,
            output_schema=output_schema,
        )
        self.calls.append(call)
        return self._fn(call)


def json_response(payload: dict, **kwargs) -> LLMResponse:
    """Convenience for scripting a structured-output response."""
    return LLMResponse(text=json.dumps(payload), **kwargs)
