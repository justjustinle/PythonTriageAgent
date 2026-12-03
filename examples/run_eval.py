"""Compare chatbot architectures on the labeled platform questions (live API).

Requires Anthropic credentials (`ant auth login`, or ANTHROPIC_API_KEY).

    python examples/run_eval.py
    python examples/run_eval.py --effort low --judge
    python examples/run_eval.py --only rag react

Prints three tables: the overall trade-off table, accuracy by question type,
and a per-question pass/miss grid.
"""

from __future__ import annotations

import argparse

from platform_assistant import (
    AnthropicBackend,
    CascadeAssistant,
    ClosedBookAssistant,
    PlanAndExecuteAgent,
    PlatformStore,
    RAGAssistant,
    ReActAgent,
    ReflectionAgent,
    ToolExecutor,
)
from platform_assistant.evaluation import (
    LABELED_QUESTIONS,
    LLMJudge,
    evaluate,
    render_markdown,
    render_question_matrix,
    render_tag_breakdown,
)


def build_architectures(backend: AnthropicBackend, store: PlatformStore) -> dict:
    executor = ToolExecutor(store)
    closed_book = ClosedBookAssistant(backend)
    rag = RAGAssistant(backend, executor.retriever)
    react = ReActAgent(backend, executor)
    plan_execute = PlanAndExecuteAgent(backend, executor)
    return {
        "closed-book": closed_book.run,
        "rag": rag.run,
        "react": react.run,
        "plan-and-execute": plan_execute.run,
        "reflection-over-rag": ReflectionAgent(inner=rag, backend=backend).run,
        "cascade-rag->react": CascadeAssistant(primary=rag, fallback=react).run,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--effort", default="medium",
                        choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--judge", action="store_true", help="also score answers with an LLM judge")
    parser.add_argument("--judge-model", default="claude-opus-5-5")
    parser.add_argument("--only", nargs="*", help="architecture names to run")
    parser.add_argument("--show-answers", action="store_true",
                        help="print the full answer text for every missed question")
    args = parser.parse_args()

    backend = AnthropicBackend(model=args.model, effort=args.effort)
    store = PlatformStore.with_sample_data()
    architectures = build_architectures(backend, store)
    if args.only:
        architectures = {k: v for k, v in architectures.items() if k in args.only}

    judge = None
    if args.judge:
        judge = LLMJudge(AnthropicBackend(model=args.judge_model, effort="medium"))

    rows = evaluate(architectures, LABELED_QUESTIONS, store.doc_ids, judge=judge)

    print(f"## Overall ({args.model}, effort={args.effort})\n")
    print(render_markdown(rows))
    print("\n## Answer accuracy by question type\n")
    print(render_tag_breakdown(rows))
    print("\n## Per question\n")
    print(render_question_matrix(rows))
    for row in rows:
        if row.escalations:
            print(f"\n[{row.name}] escalated {row.escalations}/{row.n} questions to the fallback")
        for err in row.errors:
            print(f"  [{row.name}] failure: {err}")

    if args.show_answers:
        print("\n## Answers that missed\n")
        for row in rows:
            for g in row.grades:
                if not g.failed and not g.correct:
                    print(f"### {row.name} / {g.question_id}")
                    print(f"missing: {g.missing_facts}  forbidden: {g.forbidden_hits}")
                    print(g.answer + "\n")


if __name__ == "__main__":
    main()
