"""Run the evaluation harness against the live Anthropic API.

Requires ANTHROPIC_API_KEY. Compares all four architectures on the labeled
dataset and prints a markdown trade-off table.

    python examples/run_eval.py
"""

from triage_agent import (
    AnthropicBackend,
    HelpdeskStore,
    PlanAndExecuteAgent,
    ReActAgent,
    ReflectionAgent,
    ToolExecutor,
    TriageRouter,
)
from triage_agent.evaluation import LABELED_TICKETS, evaluate, render_markdown


def main() -> None:
    backend = AnthropicBackend()  # claude-opus-4-8, adaptive thinking
    executor = ToolExecutor(HelpdeskStore.with_sample_data())

    router = TriageRouter(backend)
    react = ReActAgent(backend, executor)
    plan_execute = PlanAndExecuteAgent(backend, executor)
    reflective_react = ReflectionAgent(inner=react, backend=backend)

    rows = evaluate(
        {
            "router (classifier)": router.route,
            "react": react.run,
            "plan-and-execute": plan_execute.run,
            "reflection over react": reflective_react.run,
        },
        LABELED_TICKETS,
    )
    print(render_markdown(rows))
    for row in rows:
        for err in row.errors:
            print(f"  [{row.name}] failure: {err}")


if __name__ == "__main__":
    main()
