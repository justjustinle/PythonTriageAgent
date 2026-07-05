import pytest

from triage_agent import HelpdeskStore, Ticket, ToolExecutor


@pytest.fixture
def executor() -> ToolExecutor:
    return ToolExecutor(HelpdeskStore.with_sample_data())


@pytest.fixture
def ticket() -> Ticket:
    return Ticket(
        id="T-42",
        subject="Charged twice this month",
        body="Our invoice shows two $96 charges. Please refund one. We're on pro.",
        customer_email="sam@startup.dev",
    )
