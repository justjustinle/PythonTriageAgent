"""Compare chatbot architectures on the labeled platform questions (live API).

Requires Anthropic credentials (ANTHROPIC_API_KEY, or `ant auth login`).

    python examples/run_eval.py
    python examples/run_eval.py --effort low --judge
    python examples/run_eval.py --only rag react --show-answers
    python examples/run_eval.py --repeats 3 --out results.json

Prints the overall trade-off table, accuracy by question type, and a
per-question pass/miss grid. With --repeats, also a mean / min-max summary.
"""

from __future__ import annotations

import argparse
import datetime
import pathlib

from platform_assistant import (
    AnthropicBackend,
    CascadeAssistant,
    ClosedBookAssistant,
    LongContextAssistant,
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
    summarize_repeats,
    to_json,
)


def build_architectures(backend, store: PlatformStore) -> dict:
    executor = ToolExecutor(store)
    closed_book = ClosedBookAssistant(backend)
    long_context = LongContextAssistant(backend, store.docs)
    rag = RAGAssistant(backend, executor.retriever)
    react = ReActAgent(backend, executor)
    plan_execute = PlanAndExecuteAgent(backend, executor)
    return {
        "closed-book": closed_book.run,
        "long-context": long_context.run,
        "rag": rag.run,
        "react": react.run,
        "plan-and-execute": plan_execute.run,
        "reflection-over-rag": ReflectionAgent(inner=rag, backend=backend).run,
        # Confidence-only escalation: shows what happens when you trust the model's
        # self-reported confidence.
        "cascade-confidence-only": CascadeAssistant(
            primary=rag, fallback=react, hedge_patterns=None).run,
        # Confidence + hedge detection on the answer text.
        "cascade": CascadeAssistant(primary=rag, fallback=react).run,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--effort", default="medium",
                        choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--judge", action="store_true", help="also score answers with an LLM judge")
    parser.add_argument("--judge-model", default="claude-opus-5-5")
    parser.add_argument("--only", nargs="*", help="architecture names to run")
    parser.add_argument("--repeats", type=int, default=1,
                        help="run the whole eval N times to measure run-to-run variance")
    parser.add_argument("--out", type=pathlib.Path, help="write full results (every answer) to JSON")
    parser.add_argument("--show-answers", action="store_true",
                        help="print the full answer text for every missed question")
    args = parser.parse_args()

    backend = AnthropicBackend(model=args.model, effort=args.effort)
    store = PlatformStore.with_sample_data()
    architectures = build_architectures(backend, store)
    if args.only:
        unknown = set(args.only) - set(architectures)
        if unknown:
            parser.error(f"unknown architecture(s) {sorted(unknown)}; choose from {list(architectures)}")
        architectures = {k: v for k, v in architectures.items() if k in args.only}

    judge = LLMJudge(AnthropicBackend(model=args.judge_model, effort="medium")) if args.judge else None

    runs = []
    for i in range(args.repeats):
        if args.repeats > 1:
            print(f"... run {i + 1}/{args.repeats}")
        runs.append(evaluate(architectures, LABELED_QUESTIONS, store.doc_ids,
                             judge=judge, model=args.model))
    rows = runs[-1]

    print(f"\n## Overall ({args.model}, effort={args.effort}, {len(LABELED_QUESTIONS)} questions)\n")
    print(render_markdown(rows))
    print("\n## Answer accuracy by question type\n")
    print(render_tag_breakdown(rows))
    print("\n## Per question\n")
    print(render_question_matrix(rows))
    if args.repeats > 1:
        print(f"\n## Across {args.repeats} runs\n")
        print(summarize_repeats(runs))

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

    if args.out:
        meta = {"model": args.model, "effort": args.effort, "repeats": args.repeats,
                "questions": len(LABELED_QUESTIONS),
                "timestamp": datetime.datetime.now().isoformat(timespec="seconds")}
        args.out.write_text(to_json(runs, meta), encoding="utf-8")
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
