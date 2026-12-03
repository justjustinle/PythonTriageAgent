"""Simulated internal developer platform: docs, catalog, live state, and tools.

The tool schemas follow the Messages API tool-definition format so they pass
straight through to the real API. Everything executes against an in-memory
``PlatformStore`` so every architecture runs (and is evaluated)
deterministically offline.

Two kinds of knowledge live here, and the split is what separates the
architectures:

* **static docs** (golden paths, runbooks, policies) — reachable by plain RAG;
* **live state** (service catalog, platform status, team quotas, CI runs) —
  only reachable by architectures that can call tools with the right arguments.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field

from .models import Intent

# ---------------------------------------------------------------------------
# Output contract shared by every architecture
# ---------------------------------------------------------------------------

ANSWER_PROPERTIES: dict = {
    "answer": {
        "type": "string",
        "description": "The reply to the engineer: concrete steps and exact commands.",
    },
    "intent": {"type": "string", "enum": [i.value for i in Intent]},
    "sources": {
        "type": "array",
        "items": {"type": "string"},
        "description": "Doc ids (e.g. DOC-101) the answer relies on. Never invent ids.",
    },
    "escalate": {
        "type": "boolean",
        "description": "True only if a human on the platform team must act.",
    },
    "confidence": {"type": "number", "description": "0.0-1.0"},
}

ANSWER_SCHEMA: dict = {
    "type": "object",
    "properties": ANSWER_PROPERTIES,
    "required": list(ANSWER_PROPERTIES),
    "additionalProperties": False,
}

ANSWER_GUIDELINES = """\
Answering rules:
- Give exact commands, paths and channel names. Never invent commands, doc ids,
  or platform features; if you don't know, say so and set a low confidence.
- Cite the doc ids you relied on in `sources`.
- Correct a wrong premise instead of following it (e.g. an unsupported runtime).
- Set `escalate` only when a human on the platform team must act (security
  events, decisions outside self-service). Self-service requests are not
  escalations.
- Intents: how_to, troubleshooting, access_request, capacity, incident (a
  platform-side outage or security event), out_of_scope (not a platform
  question — decline briefly)."""

# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS: list[dict] = [
    {
        "name": "search_docs",
        "description": (
            "Search the platform documentation (golden paths, runbooks, policies). "
            "Returns the best-matching docs with ids and full text. Call this for "
            "any how-to, policy or troubleshooting question before answering."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Keywords"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "lookup_service",
        "description": (
            "Look up a service in the service catalog: owning team, tier, runtime, "
            "namespace, and latest pipeline run id. Call this when the answer "
            "depends on which team owns a service, how it runs, or its latest CI "
            "run (secret paths, quotas, runtime upgrades, pipeline failures)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"service": {"type": "string"}},
            "required": ["service"],
            "additionalProperties": False,
        },
    },
    {
        "name": "check_platform_status",
        "description": (
            "Current status of a platform component. Call this when a question "
            "reports slowness or failures that might be platform-wide rather than "
            "the user's fault."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "component": {
                    "type": "string",
                    "enum": ["ci", "kubernetes", "artifact-registry", "vault", "databases"],
                }
            },
            "required": ["component"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_team_quota",
        "description": "Resource quota and current usage for a team's namespace.",
        "input_schema": {
            "type": "object",
            "properties": {"team": {"type": "string"}},
            "required": ["team"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_pipeline_run",
        "description": "Status and failure log excerpt for a CI pipeline run id.",
        "input_schema": {
            "type": "object",
            "properties": {"run_id": {"type": "string"}},
            "required": ["run_id"],
            "additionalProperties": False,
        },
    },
]

SUBMIT_ANSWER_TOOL: dict = {
    "name": "submit_answer",
    "description": (
        "Send your final reply to the engineer. Call this exactly once, after you "
        "have gathered enough evidence with the other tools."
    ),
    "input_schema": {
        "type": "object",
        "properties": ANSWER_PROPERTIES,
        "required": ["answer", "intent", "sources", "escalate"],
        "additionalProperties": False,
    },
}

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    body: str

    def as_dict(self) -> dict:
        return {"id": self.id, "title": self.title, "body": self.body}


SAMPLE_DOCS: list[Doc] = [
    Doc(
        "DOC-101",
        "Deploying a service (golden path)",
        "Deploy with `plat deploy <service> --env staging`. Staging deploys are "
        "self-service and run automatically on merge to main. Production deploys use "
        "`plat deploy <service> --env prod` and require an approved change posted in "
        "#deploy-approvals. Production deploys are allowed Monday through Thursday "
        "only (no Friday deploys). Rollback with `plat rollback <service> --env prod`.",
    ),
    Doc(
        "DOC-102",
        "Requesting a Postgres database",
        "Create a managed Postgres instance with `plat db create <name> --tier small`. "
        "Tiers: small, medium, large. Small is self-service and ready in about 15 "
        "minutes. Medium and large require platform team approval via the capacity "
        "review. Connection credentials are written to Vault automatically.",
    ),
    Doc(
        "DOC-103",
        "Managing secrets",
        "All secrets live in Vault at `secret/<team>/<service>`. Write with "
        "`vault kv put secret/<team>/<service> KEY=value`. Reference secrets from the "
        "`secrets:` block of service.yaml; they are mounted at deploy time. Never "
        "commit secrets or put them in .env files. If a secret or token is leaked, "
        "revoke it immediately and page security on-call — this is a security incident.",
    ),
    Doc(
        "DOC-104",
        "CI pipeline troubleshooting",
        "ImagePullBackOff or 'unauthorized' when pulling from registry.internal means "
        "the pipeline's registry credentials expired: run `plat registry login` and "
        "re-run the pipeline. Jobs time out after 30 minutes. If jobs are stuck in "
        "queue, check platform status for ci before debugging your workflow.",
    ),
    Doc(
        "DOC-105",
        "Namespace quotas and capacity",
        "Each team namespace gets a default quota of 16 vCPU and 64Gi memory. Pods "
        "stuck in Pending with 'exceeded quota' mean the namespace is at its limit. "
        "Request an increase with `plat quota request --team <team> --cpu <n>`; "
        "requests are reviewed at the weekly capacity review on Wednesdays.",
    ),
    Doc(
        "DOC-106",
        "Production access",
        "Production kubectl access is just-in-time: run "
        "`plat access request prod --reason \"<why>\"`. Requests are approved by the "
        "platform on-call and expire after 4 hours. Standing production access is not "
        "granted to anyone.",
    ),
    Doc(
        "DOC-107",
        "Observability",
        "Every service gets a Grafana dashboard automatically at deploy time. Logs "
        "are retained for 14 days; traces for 7 days. Alerts are defined in the "
        "`alerts:` block of service.yaml.",
    ),
    Doc(
        "DOC-108",
        "Supported runtimes",
        "Supported runtimes: Python 3.11 and 3.12, Go 1.22, Node 20, Java 17. "
        "Java 17 is deprecated with end of life on 2027-03-31; migrate to Go or "
        "Python. Java 21 is not supported on the platform. Change runtime via the "
        "`runtime:` field in service.yaml.",
    ),
]


@dataclass
class PlatformStore:
    """In-memory stand-in for the platform's docs and backing services."""

    docs: list[Doc] = field(default_factory=list)
    services: dict[str, dict] = field(default_factory=dict)
    platform_status: dict[str, dict] = field(default_factory=dict)
    team_quotas: dict[str, dict] = field(default_factory=dict)
    pipeline_runs: dict[str, dict] = field(default_factory=dict)

    @property
    def doc_ids(self) -> set[str]:
        return {d.id for d in self.docs}

    @classmethod
    def with_sample_data(cls) -> "PlatformStore":
        return cls(
            docs=list(SAMPLE_DOCS),
            services={
                "payments-api": {"team": "payments", "tier": 1, "runtime": "java17",
                                 "namespace": "payments", "last_pipeline_run": "88090"},
                "search-indexer": {"team": "discovery", "tier": 2, "runtime": "go1.22",
                                   "namespace": "discovery", "last_pipeline_run": "88200"},
                "notif-service": {"team": "growth", "tier": 2, "runtime": "python3.12",
                                  "namespace": "growth", "last_pipeline_run": "88123"},
            },
            platform_status={
                "ci": {"status": "degraded", "incident": "INC-512",
                       "detail": "CI runner queue backlog; jobs waiting 30-60 minutes"},
                "kubernetes": {"status": "operational"},
                "artifact-registry": {"status": "operational"},
                "vault": {"status": "operational"},
                "databases": {"status": "operational"},
            },
            team_quotas={
                "payments": {"cpu_limit": 16, "cpu_used": 15.5, "memory_limit_gi": 64,
                             "memory_used_gi": 41},
                "discovery": {"cpu_limit": 16, "cpu_used": 6, "memory_limit_gi": 64,
                              "memory_used_gi": 20},
                "growth": {"cpu_limit": 16, "cpu_used": 11.5, "memory_limit_gi": 64,
                           "memory_used_gi": 30},
            },
            pipeline_runs={
                "88123": {"service": "notif-service", "status": "failed",
                          "log_excerpt": "Failed to pull image "
                          "registry.internal/growth/notif-service: unauthorized "
                          "(ImagePullBackOff)"},
                "88090": {"service": "payments-api", "status": "succeeded",
                          "log_excerpt": "Deployed to staging"},
                "88200": {"service": "search-indexer", "status": "queued",
                          "log_excerpt": "Waiting for a runner (47m)"},
            },
        )


# ---------------------------------------------------------------------------
# Retrieval (used by both the RAG architecture and the search_docs tool)
# ---------------------------------------------------------------------------

_STOPWORDS = {
    "a", "an", "the", "to", "of", "and", "or", "in", "on", "for", "is", "are", "it",
    "i", "my", "our", "we", "do", "how", "can", "what", "with", "be", "me", "this",
    "that", "you", "your", "from", "at", "by", "as", "if", "get", "need", "should",
    "where", "why", "when", "does", "any", "about",
}


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


class DocRetriever:
    """Small TF-IDF keyword retriever — deterministic, dependency-free.

    Stands in for a vector index. Swapping in embeddings changes retrieval
    quality, not the architecture comparison.
    """

    def __init__(self, docs: list[Doc]) -> None:
        self.docs = docs
        self._doc_tokens = [Counter(_tokens(f"{d.title} {d.title} {d.body}")) for d in docs]
        n = len(docs)
        df: Counter = Counter()
        for counts in self._doc_tokens:
            df.update(counts.keys())
        self._idf = {t: math.log((n + 1) / (c + 0.5)) for t, c in df.items()}

    def search(self, query: str, k: int = 3) -> list[Doc]:
        terms = set(_tokens(query))
        scored = []
        for doc, counts in zip(self.docs, self._doc_tokens):
            score = sum(self._idf.get(t, 0.0) * (1 + math.log(counts[t])) for t in terms if counts[t])
            if score > 0:
                scored.append((score, doc.id, doc))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [doc for _, _, doc in scored[:k]]


# ---------------------------------------------------------------------------
# Tool execution
# ---------------------------------------------------------------------------


class ToolExecutor:
    """Executes tool calls against a :class:`PlatformStore`.

    Returns JSON strings (what a ``tool_result`` block carries) and never
    raises for bad input — errors are returned as content so the agent can
    recover, per tool-use best practice.
    """

    def __init__(self, store: PlatformStore, docs_per_search: int = 3) -> None:
        self.store = store
        self.retriever = DocRetriever(store.docs)
        self.docs_per_search = docs_per_search

    def execute(self, name: str, tool_input: dict) -> tuple[str, bool]:
        """Run a tool. Returns ``(result_json, is_error)``."""
        try:
            handler = getattr(self, f"_run_{name}", None)
            if handler is None:
                return json.dumps({"error": f"unknown tool: {name}"}), True
            return json.dumps(handler(tool_input)), False
        except Exception as exc:  # tool errors go back to the model, not up the stack
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"}), True

    def _run_search_docs(self, tool_input: dict) -> dict:
        docs = self.retriever.search(tool_input["query"], k=self.docs_per_search)
        return {"results": [d.as_dict() for d in docs]}

    def _run_lookup_service(self, tool_input: dict) -> dict:
        name = tool_input["service"].strip().lower()
        service = self.store.services.get(name)
        if service is None:
            return {"found": False, "service": name,
                    "known_services": sorted(self.store.services)}
        return {"found": True, "service": name, **service}

    def _run_check_platform_status(self, tool_input: dict) -> dict:
        component = tool_input["component"]
        status = self.store.platform_status.get(component)
        if status is None:
            raise ValueError(f"unknown component: {component}")
        return {"component": component, **status}

    def _run_get_team_quota(self, tool_input: dict) -> dict:
        team = tool_input["team"].strip().lower()
        quota = self.store.team_quotas.get(team)
        if quota is None:
            return {"found": False, "team": team}
        return {"found": True, "team": team, **quota}

    def _run_get_pipeline_run(self, tool_input: dict) -> dict:
        run_id = str(tool_input["run_id"]).lstrip("#")
        run = self.store.pipeline_runs.get(run_id)
        if run is None:
            return {"found": False, "run_id": run_id}
        return {"found": True, "run_id": run_id, **run}
