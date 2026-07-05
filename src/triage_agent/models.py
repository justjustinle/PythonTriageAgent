"""Core domain types for the triage agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Category(str, Enum):
    BILLING = "billing"
    BUG = "bug"
    ACCOUNT_ACCESS = "account_access"
    FEATURE_REQUEST = "feature_request"
    SECURITY = "security"
    OTHER = "other"


class Priority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


#: Which team queue each category routes to.
QUEUES: dict[Category, str] = {
    Category.BILLING: "billing-ops",
    Category.BUG: "engineering",
    Category.ACCOUNT_ACCESS: "support-tier-2",
    Category.FEATURE_REQUEST: "product",
    Category.SECURITY: "security-oncall",
    Category.OTHER: "support-tier-1",
}


@dataclass(frozen=True)
class Ticket:
    id: str
    subject: str
    body: str
    customer_email: str

    def render(self) -> str:
        return (
            f"Ticket {self.id}\n"
            f"From: {self.customer_email}\n"
            f"Subject: {self.subject}\n\n"
            f"{self.body}"
        )


@dataclass
class TriageDecision:
    category: Category
    priority: Priority
    summary: str
    rationale: str = ""
    confidence: float = 0.0

    @property
    def queue(self) -> str:
        return QUEUES[self.category]

    @classmethod
    def from_dict(cls, data: dict) -> "TriageDecision":
        return cls(
            category=Category(data["category"]),
            priority=Priority(data["priority"]),
            summary=data.get("summary", ""),
            rationale=data.get("rationale", ""),
            confidence=float(data.get("confidence", 0.0)),
        )


@dataclass
class AgentStep:
    """One observable step in an agent trajectory (a tool call and its result)."""

    tool: str
    tool_input: dict
    result: str
    is_error: bool = False


@dataclass
class AgentResult:
    decision: TriageDecision
    steps: list[AgentStep] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
