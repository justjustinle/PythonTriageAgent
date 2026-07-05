"""ReAct pattern: interleaved reasoning and tool use in a single loop.

The model decides at every step whether to gather more evidence (call a tool)
or commit to a decision (call ``submit_triage``). The trajectory is fully
model-driven — flexible on messy tickets, but the least predictable of the
architectures in cost and latency.
"""

from __future__ import annotations

from ..llm import LLMBackend
from ..models import AgentResult, AgentStep, Ticket, TriageDecision
from ..tools import SUBMIT_TRIAGE_TOOL, TOOL_DEFINITIONS, ToolExecutor

REACT_SYSTEM_PROMPT = """\
You are a support-ticket triage agent for a B2B SaaS product.

Investigate each ticket with the available tools before deciding: look up the
customer's account when plan tier or payment state matters, search known
issues for reported errors, and check service status for outage-like symptoms.
Gather only the evidence that would change the decision — two or three tool
calls is typical.

When you have enough evidence, call submit_triage exactly once with your final
category, priority, and a one-sentence summary for the assignee. Priority
guidance: urgent = active security issue or whole-product outage for a paying
customer; high = paying customer blocked from core functionality; medium =
degraded experience or billing disputes; low = feature requests and questions."""


class ReActAgent:
    def __init__(self, backend: LLMBackend, executor: ToolExecutor, max_steps: int = 8) -> None:
        self.backend = backend
        self.executor = executor
        self.max_steps = max_steps
        self.tools = TOOL_DEFINITIONS + [SUBMIT_TRIAGE_TOOL]

    def run(self, ticket: Ticket) -> AgentResult:
        messages: list[dict] = [{"role": "user", "content": ticket.render()}]
        result = AgentResult(decision=None)  # type: ignore[arg-type]  # filled before return

        for _ in range(self.max_steps):
            response = self.backend.complete(
                system=REACT_SYSTEM_PROMPT,
                messages=messages,
                tools=self.tools,
                max_tokens=4096,
            )
            result.llm_calls += 1
            result.input_tokens += response.input_tokens
            result.output_tokens += response.output_tokens

            if not response.tool_calls:
                # Model stopped without submitting — treat as a failure to comply
                # and nudge once; if it happens again the loop exits via max_steps.
                messages.append({"role": "assistant", "content": response.text or "..."})
                messages.append(
                    {"role": "user", "content": "Call submit_triage with your final decision."}
                )
                continue

            # Echo the assistant turn (text + tool_use blocks) back into history.
            assistant_content: list[dict] = []
            if response.text:
                assistant_content.append({"type": "text", "text": response.text})
            for call in response.tool_calls:
                assistant_content.append(
                    {"type": "tool_use", "id": call.id, "name": call.name, "input": call.input}
                )
            messages.append({"role": "assistant", "content": assistant_content})

            tool_results: list[dict] = []
            for call in response.tool_calls:
                if call.name == SUBMIT_TRIAGE_TOOL["name"]:
                    result.decision = TriageDecision.from_dict(call.input)
                    return result
                output, is_error = self.executor.execute(call.name, call.input)
                result.steps.append(
                    AgentStep(tool=call.name, tool_input=call.input, result=output, is_error=is_error)
                )
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": call.id,
                        "content": output,
                        "is_error": is_error,
                    }
                )
            # All results for the turn go back in a single user message.
            messages.append({"role": "user", "content": tool_results})

        raise RuntimeError(
            f"ReActAgent did not submit a triage decision within {self.max_steps} steps"
        )
