"""Single-call baselines: closed-book and retrieval-augmented (RAG).

Both make exactly one schema-constrained LLM call per question; they differ
only in what goes into the prompt.

* **Closed-book** — the model answers from its own knowledge plus a short
  platform overview. It has never seen your internal docs, so this is the
  hallucination baseline: it will confidently invent plausible-looking CLI
  commands. Every other architecture should beat it on correctness.
* **Long-context ("stuff everything")** — every doc goes into the prompt. No
  retrieval step to get wrong; what Claude Projects does while project knowledge
  still fits in context. Cost grows with the size of the knowledge base, so it
  stops being viable as docs grow (that is where RAG takes over).
* **RAG** — code retrieves the top-k docs for the question and stuffs them into
  the prompt. The canonical chatbot architecture: cheap, fast, grounded in docs.
  Its ceiling: retrieval is one-shot on the question text, and it cannot reach
  live state (which team owns a service, current CI status, a pipeline's logs).
"""

from __future__ import annotations

import json

from .knowledge import ANSWER_GUIDELINES, ANSWER_SCHEMA, Doc, DocRetriever
from .llm import LLMBackend
from .models import AgentResult, AgentStep, ChatAnswer, Question

PLATFORM_OVERVIEW = """\
You are the platform enablement assistant for an internal developer platform.
Engineers ask you how to build, deploy, and operate services on the platform
(CI/CD, Kubernetes namespaces, databases, secrets, access, observability)."""

CLOSED_BOOK_SYSTEM_PROMPT = f"""\
{PLATFORM_OVERVIEW}

You do not have access to the platform documentation for this question; answer
from what you know.

{ANSWER_GUIDELINES}"""

LONG_CONTEXT_SYSTEM_PROMPT = f"""\
{PLATFORM_OVERVIEW}

The complete platform documentation is provided with the question. Answer from
it. If the docs don't cover it, say so rather than guessing.

{ANSWER_GUIDELINES}"""

RAG_SYSTEM_PROMPT = f"""\
{PLATFORM_OVERVIEW}

Answer using the retrieved documentation provided with the question. If the
docs don't cover it, say so rather than guessing.

{ANSWER_GUIDELINES}"""


def _retrieval_query(question: Question) -> str:
    # Follow-ups ("and for prod?") are meaningless alone; include recent user turns.
    prior = " ".join(t.content for t in question.history if t.role == "user")
    return f"{prior} {question.text}".strip()


class ClosedBookAssistant:
    def __init__(self, backend: LLMBackend) -> None:
        self.backend = backend

    def run(self, question: Question) -> AgentResult:
        response = self.backend.complete(
            system=CLOSED_BOOK_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": question.render()}],
            output_schema=ANSWER_SCHEMA,
        )
        result = AgentResult(answer=ChatAnswer.from_dict(json.loads(response.text)))
        result.add_usage(response)
        return result


class RAGAssistant:
    def __init__(self, backend: LLMBackend, retriever: DocRetriever, k: int = 3) -> None:
        self.backend = backend
        self.retriever = retriever
        self.k = k

    def run(self, question: Question) -> AgentResult:
        query = _retrieval_query(question)
        docs = self.retriever.search(query, k=self.k)
        step = AgentStep(
            tool="retrieve_docs",
            tool_input={"query": query, "k": self.k},
            result=json.dumps([d.as_dict() for d in docs]),
        )
        context = "\n\n".join(f"[{d.id}] {d.title}\n{d.body}" for d in docs) or "(no matching docs)"
        response = self.backend.complete(
            system=RAG_SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": f"--- Retrieved docs ---\n{context}\n\n{question.render()}",
                }
            ],
            output_schema=ANSWER_SCHEMA,
        )
        result = AgentResult(
            answer=ChatAnswer.from_dict(json.loads(response.text)), steps=[step]
        )
        result.add_usage(response)
        return result


class LongContextAssistant:
    """Puts the entire doc set in the prompt — no retrieval, one call."""

    def __init__(self, backend: LLMBackend, docs: list[Doc]) -> None:
        self.backend = backend
        self.docs = docs
        # Built once and kept byte-identical across questions so the docs prefix
        # is cacheable (prompt caching makes this architecture much cheaper at scale).
        self._context = "\n\n".join(f"[{d.id}] {d.title}\n{d.body}" for d in docs)

    def run(self, question: Question) -> AgentResult:
        response = self.backend.complete(
            system=LONG_CONTEXT_SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": f"--- Platform docs ---\n{self._context}\n\n{question.render()}",
                }
            ],
            output_schema=ANSWER_SCHEMA,
        )
        step = AgentStep(tool="load_all_docs", tool_input={"n_docs": len(self.docs)},
                         result=json.dumps([d.as_dict() for d in self.docs]))
        result = AgentResult(answer=ChatAnswer.from_dict(json.loads(response.text)), steps=[step])
        result.add_usage(response)
        return result
