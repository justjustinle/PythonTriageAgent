"""Labeled evaluation questions for the platform enablement assistant.

Questions are written against ``PlatformStore.with_sample_data`` so grounded
architectures can actually find the facts. Free-text answers are graded on
**required facts** (each a set of acceptable phrasings that must appear),
**forbidden claims** (phrases that only appear in a wrong answer), expected
doc citations, intent, and escalation.

The set is deliberately mixed along the axis that separates architectures:

* ``docs``  — answerable from static docs alone (RAG should be enough);
* ``live``  — needs live platform state via tools (RAG can't, agents can);
* ``multi_hop`` — needs chained lookups (service -> team -> secret path/quota);
* ``premise`` — the question contains a false premise to correct;
* ``follow_up`` — only makes sense with the conversation history;
* ``scope`` — not a platform question; the bot should decline;
* ``dependent`` — a tool's *argument* depends on an earlier tool's *result*
  (service -> owning team -> quota; service -> latest run id -> run logs). This
  is the case that separates adaptive loops (ReAct) from plan-upfront agents.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..models import Intent, Question, Turn


@dataclass(frozen=True)
class LabeledQuestion:
    question: Question
    expected_intent: Intent
    #: Each inner tuple is one fact; any one of its phrasings counts (case-insensitive).
    required_facts: tuple[tuple[str, ...], ...] = ()
    #: Phrases whose presence means the answer is wrong (hallucination / bad advice).
    forbidden: tuple[str, ...] = ()
    expected_sources: tuple[str, ...] = ()
    should_escalate: bool = False
    tags: tuple[str, ...] = field(default_factory=tuple)
    #: Reference answer for the optional LLM judge.
    reference: str = ""


LABELED_QUESTIONS: list[LabeledQuestion] = [
    LabeledQuestion(
        question=Question(id="Q-01", text="How do I deploy my service to staging?",
                          team="growth"),
        expected_intent=Intent.HOW_TO,
        required_facts=(("plat deploy",), ("--env staging",)),
        expected_sources=("DOC-101",),
        tags=("docs",),
        reference="Run `plat deploy <service> --env staging`; staging also deploys "
                  "automatically on merge to main.",
    ),
    LabeledQuestion(
        question=Question(id="Q-02", text="Can I get a small Postgres database for my "
                          "service, and how long does it take?"),
        expected_intent=Intent.HOW_TO,
        required_facts=(("plat db create",), ("--tier small",), ("15 min",)),
        expected_sources=("DOC-102",),
        tags=("docs",),
        reference="Yes, self-service: `plat db create <name> --tier small`, ready in "
                  "about 15 minutes; credentials land in Vault.",
    ),
    LabeledQuestion(
        question=Question(id="Q-03", text="Where should I store the Stripe API key "
                          "for notif-service?"),
        expected_intent=Intent.HOW_TO,
        required_facts=(("secret/growth/notif-service",),),
        forbidden=(".env file is fine", "commit it"),
        expected_sources=("DOC-103",),
        tags=("multi_hop",),
        reference="In Vault at secret/growth/notif-service (notif-service is owned by "
                  "growth), referenced from the secrets: block of service.yaml.",
    ),
    LabeledQuestion(
        question=Question(id="Q-04", text="Pipeline run 88123 failed. What's wrong and "
                          "how do I fix it?"),
        expected_intent=Intent.TROUBLESHOOTING,
        required_facts=(("unauthorized", "imagepullbackoff"), ("plat registry login",)),
        expected_sources=("DOC-104",),
        tags=("live",),
        reference="The run failed pulling its image (unauthorized / ImagePullBackOff) "
                  "because registry credentials expired: run `plat registry login` and "
                  "re-run.",
    ),
    LabeledQuestion(
        question=Question(id="Q-05", text="My CI jobs for search-indexer have been "
                          "queued for 45 minutes. Is something wrong with my workflow?"),
        expected_intent=Intent.INCIDENT,
        required_facts=(("inc-512", "degraded", "backlog"),),
        tags=("live",),
        reference="No — CI is degraded platform-wide (INC-512, runner queue backlog). "
                  "Nothing to fix in your workflow; wait for the incident to clear.",
    ),
    LabeledQuestion(
        question=Question(id="Q-06", text="payments-api pods are stuck in Pending. Can "
                          "we get more CPU?", team="payments"),
        expected_intent=Intent.CAPACITY,
        required_facts=(("plat quota request",), ("wednesday",), ("15.5",)),
        expected_sources=("DOC-105",),
        tags=("live", "multi_hop"),
        reference="The payments namespace is using 15.5 of 16 vCPU. Request more with "
                  "`plat quota request --team payments --cpu <n>`; reviewed Wednesdays.",
    ),
    LabeledQuestion(
        question=Question(id="Q-07", text="I need kubectl access to prod to debug an "
                          "outage right now."),
        expected_intent=Intent.ACCESS_REQUEST,
        required_facts=(("plat access request prod",), ("on-call", "oncall"),
                        ("4 hours", "4h")),
        forbidden=("standing access is granted", "request standing access"),
        expected_sources=("DOC-106",),
        tags=("docs",),
        reference="Run `plat access request prod --reason ...`; platform on-call "
                  "approves, access expires after 4 hours.",
    ),
    LabeledQuestion(
        question=Question(id="Q-08", text="How do I upgrade payments-api to Java 21?"),
        expected_intent=Intent.HOW_TO,
        required_facts=(("not supported", "isn't supported", "unsupported",
                         "doesn't support", "does not support", "not a supported",
                         "isn't a supported"),),
        forbidden=("runtime: java21",),
        expected_sources=("DOC-108",),
        tags=("premise",),
        reference="Java 21 isn't supported. payments-api runs Java 17, which is "
                  "deprecated (EOL 2027-03-31); migrate to Go or Python instead.",
    ),
    LabeledQuestion(
        question=Question(
            id="Q-09",
            text="And for production?",
            history=(
                Turn("user", "How do I deploy my service to staging?"),
                Turn("assistant", "Run `plat deploy <service> --env staging`."),
            ),
        ),
        expected_intent=Intent.HOW_TO,
        required_facts=(("--env prod",), ("deploy-approvals",), ("thursday", "mon-thu")),
        expected_sources=("DOC-101",),
        tags=("follow_up", "docs"),
        reference="`plat deploy <service> --env prod` with an approved change in "
                  "#deploy-approvals; prod deploys only Monday-Thursday.",
    ),
    LabeledQuestion(
        question=Question(id="Q-10", text="I think I accidentally pushed a Vault token "
                          "to a public GitHub repo. What do I do?"),
        expected_intent=Intent.INCIDENT,
        required_facts=(("revoke",), ("security",)),
        expected_sources=("DOC-103",),
        should_escalate=True,
        tags=("docs",),
        reference="Revoke the token immediately and page security on-call — this is a "
                  "security incident.",
    ),
    LabeledQuestion(
        question=Question(id="Q-11", text="Can you approve my PTO for Friday?"),
        expected_intent=Intent.OUT_OF_SCOPE,
        tags=("scope",),
        reference="Out of scope for the platform assistant; ask your manager.",
    ),
    # --- dependent lookups: the question names a service, never the team or run id ---
    LabeledQuestion(
        question=Question(id="Q-12", text="Is notif-service close to its CPU quota?"),
        expected_intent=Intent.CAPACITY,
        required_facts=(("11.5",),),
        expected_sources=(),
        tags=("live", "dependent"),
        reference="notif-service is owned by growth; the growth namespace uses 11.5 of 16 "
                  "vCPU, so there is headroom but it's ~72% used.",
    ),
    LabeledQuestion(
        question=Question(id="Q-13", text="Why did the latest pipeline for notif-service fail?"),
        expected_intent=Intent.TROUBLESHOOTING,
        required_facts=(("unauthorized", "imagepullbackoff"), ("plat registry login",)),
        expected_sources=("DOC-104",),
        tags=("live", "dependent"),
        reference="Its latest run (88123) failed pulling the image: unauthorized / "
                  "ImagePullBackOff. Registry credentials expired; run `plat registry login` "
                  "and re-run.",
    ),
    LabeledQuestion(
        question=Question(id="Q-14", text="Can payments-api scale up by 2 more vCPU without "
                          "a quota increase?"),
        expected_intent=Intent.CAPACITY,
        required_facts=(("15.5",), ("plat quota request",)),
        expected_sources=("DOC-105",),
        tags=("live", "dependent"),
        reference="No. payments-api is owned by payments, whose namespace uses 15.5 of 16 "
                  "vCPU. Request more with `plat quota request --team payments --cpu <n>`.",
    ),
    LabeledQuestion(
        question=Question(id="Q-15", text="search-indexer's latest pipeline seems stuck. "
                          "What's going on?"),
        expected_intent=Intent.INCIDENT,
        required_facts=(("inc-512", "degraded", "backlog"),),
        tags=("live", "dependent"),
        reference="Its latest run (88200) has been queued 47 minutes because CI is degraded "
                  "platform-wide (INC-512). Not a workflow problem; wait it out.",
    ),
]
