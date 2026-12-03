"""Core domain types for the platform enablement assistant."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum


class Intent(str, Enum):
    """What kind of help the engineer is asking for."""

    HOW_TO = "how_to"  # "how do I deploy / create a DB / add a secret"
    TROUBLESHOOTING = "troubleshooting"  # "my pipeline / pod / deploy is failing"
    ACCESS_REQUEST = "access_request"  # "I need prod access / a role / a permission"
    CAPACITY = "capacity"  # quotas, limits, scaling, resource requests
    INCIDENT = "incident"  # platform-side outage or security event
    OUT_OF_SCOPE = "out_of_scope"  # not a platform question


@dataclass(frozen=True)
class Turn:
    role: str  # "user" | "assistant"
    content: str


@dataclass(frozen=True)
class Question:
    """One chat message to the bot, plus who asked and the prior conversation."""

    id: str
    text: str
    asker: str = "engineer@example.com"
    team: str | None = None
    history: tuple[Turn, ...] = ()

    def render(self) -> str:
        lines = [f"Asked by: {self.asker}" + (f" (team: {self.team})" if self.team else "")]
        if self.history:
            lines.append("\nEarlier in this conversation:")
            lines.extend(f"{t.role}: {t.content}" for t in self.history)
        lines.append(f"\nQuestion: {self.text}")
        return "\n".join(lines)


@dataclass
class ChatAnswer:
    answer: str
    intent: Intent
    sources: list[str] = field(default_factory=list)
    escalate: bool = False
    confidence: float = 0.0

    @classmethod
    def from_dict(cls, data: dict) -> "ChatAnswer":
        return cls(
            answer=data["answer"],
            intent=Intent(data["intent"]),
            sources=list(data.get("sources") or []),
            escalate=bool(data.get("escalate", False)),
            confidence=float(data.get("confidence", 0.0)),
        )

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "intent": self.intent.value,
            "sources": self.sources,
            "escalate": self.escalate,
            "confidence": self.confidence,
        }


@dataclass
class AgentStep:
    """One observable evidence-gathering step (a tool call / retrieval and its result)."""

    tool: str
    tool_input: dict
    result: str
    is_error: bool = False


@dataclass
class AgentResult:
    answer: ChatAnswer
    steps: list[AgentStep] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    #: Free-form labels about the path taken (e.g. "cascade:escalated").
    route: list[str] = field(default_factory=list)

    def add_usage(self, response) -> None:
        self.llm_calls += 1
        self.input_tokens += response.input_tokens
        self.output_tokens += response.output_tokens


def render_evidence(steps: list[AgentStep], empty: str = "(no evidence gathered)") -> str:
    return "\n".join(
        f"[{s.tool}({json.dumps(s.tool_input)})] -> {s.result}" for s in steps
    ) or empty
