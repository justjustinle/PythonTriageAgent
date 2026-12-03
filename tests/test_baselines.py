from conftest import answer_payload

from platform_assistant import ClosedBookAssistant, DocRetriever, Intent, Question, RAGAssistant, ScriptedBackend, Turn
from platform_assistant.knowledge import ANSWER_SCHEMA
from platform_assistant.llm import json_response


def test_closed_book_single_schema_call_without_docs(question):
    backend = ScriptedBackend([json_response(answer_payload(), input_tokens=300, output_tokens=60)])
    result = ClosedBookAssistant(backend).run(question)

    assert result.answer.intent is Intent.HOW_TO
    assert result.llm_calls == 1
    assert result.steps == []
    assert result.input_tokens == 300
    call = backend.calls[0]
    assert call.output_schema == ANSWER_SCHEMA
    assert call.tools is None
    assert "--- Retrieved docs ---" not in call.messages[0]["content"]


def test_rag_puts_retrieved_docs_in_prompt(store, question):
    backend = ScriptedBackend([json_response(answer_payload())])
    result = RAGAssistant(backend, DocRetriever(store.docs)).run(question)

    prompt = backend.calls[0].messages[0]["content"]
    assert "[DOC-103]" in prompt
    assert "secret/<team>/<service>" in prompt
    assert result.llm_calls == 1
    assert [s.tool for s in result.steps] == ["retrieve_docs"]


def test_rag_uses_history_for_follow_up_retrieval(store):
    follow_up = Question(
        id="Q-x",
        text="And for production?",
        history=(Turn("user", "How do I deploy my service to staging?"),
                 Turn("assistant", "Run plat deploy <service> --env staging.")),
    )
    backend = ScriptedBackend([json_response(answer_payload())])
    RAGAssistant(backend, DocRetriever(store.docs)).run(follow_up)
    prompt = backend.calls[0].messages[0]["content"]
    assert "[DOC-101]" in prompt
    assert "Earlier in this conversation" in prompt


def test_long_context_puts_every_doc_in_a_stable_prompt(store, question):
    from platform_assistant import LongContextAssistant

    backend = ScriptedBackend([json_response(answer_payload()), json_response(answer_payload())])
    assistant = LongContextAssistant(backend, store.docs)
    result = assistant.run(question)
    assistant.run(Question(id="Q-y", text="something else"))

    first, second = (c.messages[0]["content"] for c in backend.calls)
    for doc in store.docs:
        assert f"[{doc.id}]" in first
    # Docs prefix is byte-identical across questions (cacheable).
    prefix = first.split("Asked by:")[0]
    assert second.startswith(prefix)
    assert result.llm_calls == 1 and result.steps[0].tool == "load_all_docs"
