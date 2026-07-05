# Python Triage Agent

Working prototypes of a support-ticket triage agent built on the Anthropic
Messages API, comparing four architectures — **router/classifier**, **ReAct**,
**plan-and-execute**, and **reflection** — with an evaluation harness that
measures the accuracy/cost/latency trade-offs between them.

The domain is a simulated B2B SaaS helpdesk: tickets arrive, the system must
assign a category (`billing`, `bug`, `account_access`, `feature_request`,
`security`, `other`), a priority, and route to the owning queue. Tools
(account lookup, known-issue search, service status, billing history) run
against an in-memory `HelpdeskStore`, so every architecture is exercisable and
testable fully offline.

## Layout

```
src/triage_agent/
├── llm.py                  # LLMBackend protocol: AnthropicBackend (claude-opus-4-8,
│                           #   adaptive thinking, structured outputs) + ScriptedBackend
├── models.py               # Ticket, TriageDecision, Category/Priority, queue routing
├── tools.py                # Messages-API tool schemas + simulated helpdesk executor
├── router.py               # Pattern 1: single schema-constrained classification call
├── agents/
│   ├── react.py            # Pattern 2: ReAct tool-use loop, finishes via submit_triage
│   ├── plan_execute.py     # Pattern 3: plan → execute → synthesize (fixed 2 LLM calls)
│   └── reflection.py       # Pattern 4: critic pass over any inner strategy
└── evaluation/
    ├── dataset.py          # Labeled tickets, incl. deliberately misleading ones
    └── harness.py          # Accuracy / tokens / tool calls / latency comparison
```

## The four architectures

### 1. Router/classifier (`router.py`)
One structured-output call maps ticket → `{category, priority, confidence}`;
plain code maps category → queue. **Cheapest, fastest, most predictable.** Its
ceiling: it can only judge the ticket's surface text. Ticket T-1003 ("billing
page is broken") reads as billing, but the evidence (payments component
degraded) says product incident — a classifier can't know that.

### 2. ReAct (`agents/react.py`)
The model interleaves reasoning and tool calls in a loop, deciding at each step
whether to gather more evidence or commit by calling a `submit_triage` tool
(a clean termination signal — no fragile "parse the final text" step). The
loop echoes `tool_use` blocks back verbatim and returns all `tool_result`
blocks for a turn in a single user message, per API contract. **Most flexible
on messy tickets; least predictable cost** — the trajectory length is
model-chosen, so guardrails matter (`max_steps`, a nudge when the model stops
without submitting).

### 3. Plan-and-execute (`agents/plan_execute.py`)
Decomposes the loop: one call plans an ordered list of tool invocations, code
executes them all, one call synthesizes the evidence into a decision. **Exactly
2 LLM calls per ticket regardless of tool count** — predictable cost and
latency, and the execute phase is parallelizable. The trade-off: the plan
can't react to what the tools return. If `lookup_account` reveals something
surprising, there's no re-plan step to chase it.

### 4. Reflection (`agents/reflection.py`)
Wraps any inner strategy and adds a critic: a second schema-constrained call
reviews the draft decision *against the gathered evidence* and either approves
or revises. Targets the anchoring failure mode (drafts that follow the
customer's framing instead of the evidence) for the fixed cost of +1 LLM call.
Composable — `ReflectionAgent(inner=ReActAgent(...))` or over the plain router.

## Evaluation trade-offs

`evaluation/harness.py` runs each architecture over the labeled dataset and
reports category/priority accuracy, LLM calls, tool calls, tokens, latency,
and failure count. How to read it:

| Architecture | Wins when | Pays with |
|---|---|---|
| Router | High volume, clean tickets, tight latency/cost budget | Accuracy ceiling on evidence-dependent tickets |
| ReAct | Messy tickets needing adaptive investigation | Variable cost/latency, needs loop guardrails |
| Plan-and-execute | Predictable cost + auditability requirements | Can't adapt mid-trajectory |
| Reflection | Accuracy-critical routing (e.g. security queue) | +1 call per ticket, mostly redundant on easy ones |

A practical production shape this suggests: **route with the classifier, and
escalate to an agentic path only when confidence is low** — the eval harness
gives you the numbers to pick the escalation threshold.

Accuracy alone never picks the architecture. The dataset deliberately includes
tickets where surface wording and evidence disagree; those are the rows where
the extra LLM calls of ReAct/reflection buy real accuracy, and the clean
tickets are where they're wasted spend.

## Running it

```bash
pip install -e ".[dev]"

# Offline test suite (no API key needed — uses ScriptedBackend)
pytest

# Live evaluation against the Anthropic API (needs ANTHROPIC_API_KEY)
python examples/run_eval.py
```

The live eval prints a markdown table comparing all four architectures on the
labeled dataset.

## Implementation notes

- **Backend abstraction** (`llm.py`): agents are written against real
  Messages-API shapes (tool_use/tool_result blocks), so `ScriptedBackend` in
  tests exercises the exact code paths the live backend uses.
- **Model & API usage**: `claude-opus-4-8` with adaptive thinking;
  `output_config.format` (JSON schema) for every structured decision — no
  prompt-parsed JSON.
- **Tool errors are content, not exceptions**: the executor returns
  `is_error: true` tool results so agents can recover mid-trajectory; the eval
  harness separately counts trajectories that fail outright.
