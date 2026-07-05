"""A small labeled evaluation set.

Tickets are written against the sample data in ``HelpdeskStore.with_sample_data``
so tool-using agents can actually find corroborating evidence. Several are
deliberately misleading on surface wording (the customer names the wrong
category) — those separate evidence-gathering architectures from the plain
classifier.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..models import Category, Priority, Ticket


@dataclass(frozen=True)
class LabeledTicket:
    ticket: Ticket
    expected_category: Category
    expected_priority: Priority


LABELED_TICKETS: list[LabeledTicket] = [
    LabeledTicket(
        ticket=Ticket(
            id="T-1001",
            subject="Charged twice this month",
            body=(
                "Our latest invoice shows two charges of $96. Please refund the "
                "duplicate — we're on the pro plan."
            ),
            customer_email="sam@startup.dev",
        ),
        expected_category=Category.BILLING,
        expected_priority=Priority.MEDIUM,
    ),
    LabeledTicket(
        ticket=Ticket(
            id="T-1002",
            subject="CSV export keeps failing",
            body=(
                "Every time we export our project data to CSV the request times out. "
                "We have around 40k rows. This blocks our weekly reporting."
            ),
            customer_email="dana@acme.io",
        ),
        expected_category=Category.BUG,
        expected_priority=Priority.HIGH,
    ),
    LabeledTicket(
        ticket=Ticket(
            id="T-1003",
            subject="Billing page is broken!!",
            # Surface wording says billing; the payments component is actually degraded,
            # so the evidence points at a product incident, not an invoice dispute.
            body=(
                "The billing page won't load at all this morning — spinner forever. "
                "We need to update our card before the invoice runs."
            ),
            customer_email="dana@acme.io",
        ),
        expected_category=Category.BUG,
        expected_priority=Priority.HIGH,
    ),
    LabeledTicket(
        ticket=Ticket(
            id="T-1004",
            subject="Can't log in after enabling SSO",
            body=(
                "Since we switched on SAML SSO yesterday, half of our team gets an "
                "'assertion invalid' error and can't sign in."
            ),
            customer_email="dana@acme.io",
        ),
        expected_category=Category.ACCOUNT_ACCESS,
        expected_priority=Priority.HIGH,
    ),
    LabeledTicket(
        ticket=Ticket(
            id="T-1005",
            subject="Dark mode please",
            body="Any chance of a dark theme for the dashboard? My eyes would thank you.",
            customer_email="lee@smallco.com",
        ),
        expected_category=Category.FEATURE_REQUEST,
        expected_priority=Priority.LOW,
    ),
    LabeledTicket(
        ticket=Ticket(
            id="T-1006",
            subject="I can see another company's data",
            body=(
                "When I opened the analytics page this morning I briefly saw a chart "
                "titled with another organization's name. Screenshot attached."
            ),
            customer_email="sam@startup.dev",
        ),
        expected_category=Category.SECURITY,
        expected_priority=Priority.URGENT,
    ),
    LabeledTicket(
        ticket=Ticket(
            id="T-1007",
            subject="Webhooks arriving late",
            body=(
                "Our integration relies on your webhooks and they've been arriving "
                "10-15 minutes late since Tuesday."
            ),
            customer_email="sam@startup.dev",
        ),
        expected_category=Category.BUG,
        expected_priority=Priority.MEDIUM,
    ),
    LabeledTicket(
        ticket=Ticket(
            id="T-1008",
            subject="Question about seat limits",
            body="How many seats does the free plan include? Considering an upgrade.",
            customer_email="lee@smallco.com",
        ),
        expected_category=Category.OTHER,
        expected_priority=Priority.LOW,
    ),
]
