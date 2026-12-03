"""LLM backend abstraction.

Every architecture talks to a small ``LLMBackend`` protocol instead of the
Anthropic SDK directly. This keeps two properties:

* the agent loops are written against real Messages-API shapes (tool_use /
  tool_result content blocks), so swapping in the real backend changes nothing;
* tests and offline evaluations run against ``ScriptedBackend`` with zero
  network access.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

DEFAULT_MODEL = "claude-opus-5-5"
SERVER_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMRefusalError(RuntimeError):
    """The model (and any fallback chain) declined the request."""


class LLMTruncatedError(RuntimeError):
    """The response hit ``max_tokens`` — structured output would be incomplete."""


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
    #: The assistant content blocks exactly as they should be echoed back into
    #: the conversation (thinking blocks included). Empty for scripted
    #: responses, in which case agents rebuild text + tool_use blocks.
    raw_content: tuple[dict, ...] = ()


class LLMBackend(Protocol):
    def complete(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        output_schema: dict | None = None,
        max_tokens: int = 16000,
    ) -> LLMResponse: ...


def _echoable_content(blocks: list[dict]) -> list[dict]:
    """Assistant content to pass back on the next request.

    Thinking blocks must be echoed unchanged in a tool-use loop. The one
    exception is a mid-output server-side fallback: blocks *before* the last
    ``fallback`` marker that belong to the declined model's partial
    (thinking / tool_use) are omitted, and the marker itself stays in place.
    """
    last_fallback = max(
        (i for i, b in enumerate(blocks) if b.get("type") == "fallback"), default=-1
    )
    if last_fallback < 0:
        return blocks
    dropped = {"thinking", "redacted_thinking", "tool_use", "server_tool_use"}
    head = [b for b in blocks[:last_fallback] if b.get("type") not in dropped]
    return head + blocks[last_fallback:]


class AnthropicBackend:
    """Production backend on the Anthropic Messages API.

    * Adaptive thinking (always on for Claude Opus 5.5) with an explicit
      ``effort`` level — Opus 5.5 defaults to ``medium``, so set it on purpose.
      Chat-style Q&A usually holds quality at ``low``/``medium``; it is a knob
      worth sweeping in the eval.
    * ``output_config.format`` for schema-constrained responses.
    * Server-side refusal fallbacks (``fallbacks="default"``) on by default so a
      safety-classifier decline is retried on a fallback model in the same call
      instead of failing the trajectory. Pass ``fallbacks=False`` to disable.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        effort: str = "medium",
        fallbacks: bool = True,
        client=None,
    ) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self._client = client
        self.model = model
        self.effort = effort
        self.fallbacks = fallbacks

    def complete(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        output_schema: dict | None = None,
        max_tokens: int = 16000,
    ) -> LLMResponse:
        output_config: dict = {"effort": self.effort}
        if output_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": output_schema}
        kwargs: dict = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": messages,
            "thinking": {"type": "adaptive"},
            "output_config": output_config,
        }
        if tools:
            kwargs["tools"] = tools

        if self.fallbacks:
            response = self._client.beta.messages.create(
                betas=[SERVER_FALLBACK_BETA], fallbacks="default", **kwargs
            )
        else:
            response = self._client.messages.create(**kwargs)

        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise LLMRefusalError(f"model declined the request (category={category})")
        if response.stop_reason == "max_tokens":
            raise LLMTruncatedError(f"response truncated at max_tokens={max_tokens}")

        blocks = _echoable_content([block.to_dict(exclude_none=True) for block in response.content])
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in blocks:
            if block["type"] == "text":
                text_parts.append(block["text"])
            elif block["type"] == "tool_use":
                tool_calls.append(
                    ToolCall(id=block["id"], name=block["name"], input=dict(block["input"]))
                )

        return LLMResponse(
            text="".join(text_parts),
            tool_calls=tuple(tool_calls),
            stop_reason=response.stop_reason or "end_turn",
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            raw_content=tuple(blocks),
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
    so tests can assert on the exact prompts the architectures built.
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
        max_tokens: int = 16000,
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
        max_tokens: int = 16000,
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
