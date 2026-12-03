"""ReAct pattern: interleaved reasoning and tool use in a single loop.

The model decides at every step whether to gather more evidence (search docs,
look up a service, check platform status, read a pipeline run) or commit by
calling ``submit_answer``. The trajectory is fully model-driven — it can chain
lookups (service -> owning team -> quota) that one-shot RAG can't, but it is the
least predictable of the architectures in cost and latency.
"""

from __future__ import annotations

from ..baselines import PLATFORM_OVERVIEW
from ..knowledge import ANSWER_GUIDELINES, SUBMIT_ANSWER_TOOL, TOOL_DEFINITIONS, ToolExecutor
from ..llm import LLMBackend, LLMResponse
from ..models import AgentResult, AgentStep, ChatAnswer, Question

REACT_SYSTEM_PROMPT = f"""\
{PLATFORM_OVERVIEW}

Investigate with the available tools before answering: search the docs for
how-to and policy questions, look up the service when the answer depends on
its owning team or runtime, check platform status when something is slow or
failing, and read pipeline runs when given a run id. Gather only evidence that
would change the answer — two or three tool calls is typical.

When you have enough evidence, call submit_answer exactly once.

{ANSWER_GUIDELINES}"""


def _assistant_turn(response: LLMResponse) -> list[dict]:
    """The assistant content to echo back verbatim (thinking blocks included)."""
    if response.raw_content:
        return list(response.raw_content)
    content: list[dict] = []
    if response.text:
        content.append({"type": "text", "text": response.text})
    for call in response.tool_calls:
        content.append({"type": "tool_use", "id": call.id, "name": call.name, "input": call.input})
    return content


class ReActAgent:
    def __init__(self, backend: LLMBackend, executor: ToolExecutor, max_steps: int = 8) -> None:
        self.backend = backend
        self.executor = executor
        self.max_steps = max_steps
        self.tools = TOOL_DEFINITIONS + [SUBMIT_ANSWER_TOOL]

    def run(self, question: Question) -> AgentResult:
        messages: list[dict] = [{"role": "user", "content": question.render()}]
        result = AgentResult(answer=None)  # type: ignore[arg-type]  # filled before return

        for _ in range(self.max_steps):
            response = self.backend.complete(
                system=REACT_SYSTEM_PROMPT, messages=messages, tools=self.tools
            )
            result.add_usage(response)

            if not response.tool_calls:
                # Model replied in prose instead of submitting — nudge once more;
                # if it keeps happening the loop exits via max_steps.
                messages.append({"role": "assistant", "content": _assistant_turn(response) or "..."})
                messages.append(
                    {"role": "user", "content": "Call submit_answer with your final reply."}
                )
                continue

            messages.append({"role": "assistant", "content": _assistant_turn(response)})

            tool_results: list[dict] = []
            for call in response.tool_calls:
                if call.name == SUBMIT_ANSWER_TOOL["name"]:
                    result.answer = ChatAnswer.from_dict(call.input)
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

        raise RuntimeError(f"ReActAgent did not submit an answer within {self.max_steps} steps")
