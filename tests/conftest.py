import pytest

from platform_assistant import PlatformStore, Question, ToolExecutor


@pytest.fixture
def store() -> PlatformStore:
    return PlatformStore.with_sample_data()


@pytest.fixture
def executor(store) -> ToolExecutor:
    return ToolExecutor(store)


@pytest.fixture
def question() -> Question:
    return Question(id="Q-42", text="Where should I store the API key for notif-service?")


def answer_payload(**overrides) -> dict:
    payload = {
        "answer": "Store it in Vault at secret/growth/notif-service.",
        "intent": "how_to",
        "sources": ["DOC-103"],
        "escalate": False,
        "confidence": 0.9,
    }
    payload.update(overrides)
    return payload
