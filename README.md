# Platform Enablement Assistant — architecture comparison

Working prototypes of a **platform enablement chatbot** (the assistant that
answers engineers' questions about an internal developer platform: deploys,
CI, databases, secrets, quotas, prod access) built on the Anthropic Messages
API. It implements seven architectures side by side, plus an evaluation
harness that shows which ones answer which kinds of questions better or worse,
and what each one costs.

**Interview write-up:** [`docs/architecture-comparison.md`](docs/architecture-comparison.md)
covers the pitch, method, results so far, findings, a production design,
limitations, and likely interview questions.

The platform is simulated: docs, a service catalog, platform status, team
quotas, and CI runs live in an in-memory `PlatformStore`, so every
architecture can be run and tested fully offline.

## Layout

```
src/platform_assistant/
├── llm.py              # LLMBackend protocol: AnthropicBackend (claude-opus-5-5, adaptive
│                       #   thinking, effort, structured outputs, refusal fallbacks) + ScriptedBackend
├── models.py           # Question (with chat history), ChatAnswer, Intent, AgentResult
├── knowledge.py        # Docs + live platform state, TF-IDF retriever, tool schemas & executor,
│                       #   the shared answer schema
├── baselines.py        # 1. closed-book   2. long-context   3. RAG
├── agents/
│   ├── react.py        # 4. ReAct tool-use loop, finishes via submit_answer
│   ├── plan_execute.py # 5. plan -> execute -> synthesize (fixed 2 LLM calls)
│   ├── reflection.py   # 6. critic pass over any inner architecture
│   └── cascade.py      # 7. cheap path first, escalate on low confidence or hedged answers
└── evaluation/
    ├── dataset.py      # Labeled questions, tagged by what they require
    ├── graders.py      # Deterministic fact/citation grader + optional LLM judge
    └── harness.py      # Runs architectures, renders comparison tables
```

## Knowledge: docs vs live state

The comparison hinges on two kinds of knowledge:

- **Static docs** (golden paths, runbooks, policies: `DOC-101`…`DOC-108`).
  Plain RAG can reach these.
- **Live state**: which team owns a service, whether CI is degraded right now,
  a team's quota usage, why pipeline run 88123 failed. Only tool-using
  architectures can reach it, and some questions need *chained* lookups
  (service → owning team → `secret/<team>/<service>`).

Tools: `search_docs`, `lookup_service`, `check_platform_status`,
`get_team_quota`, `get_pipeline_run`, and `submit_answer` (the ReAct
termination signal).

Every architecture returns the same structured `ChatAnswer`: `answer`,
`intent` (`how_to`, `troubleshooting`, `access_request`, `capacity`,
`incident`, `out_of_scope`), `sources` (doc ids), `escalate`, `confidence`.

## The seven architectures

| # | Architecture | LLM calls | Can reach | Expected strength | Expected weakness |
|---|---|---|---|---|---|
| 1 | **Closed-book** (`ClosedBookAssistant`) | 1 | Nothing internal | Floor for cost/latency | Invents plausible CLI commands; the hallucination baseline |
| 2 | **Long-context** (`LongContextAssistant`) | 1 | All docs | No retrieval misses; what Claude Projects does while knowledge fits; cache-friendly | Cost grows with doc count; no live state |
| 3 | **RAG** (`RAGAssistant`) | 1 | Docs (top-k) | Most how-to/policy questions, cheaply | Can't see live state; one-shot retrieval |
| 4 | **ReAct** (`ReActAgent`) | 2–8 | Docs + live state, chained | Troubleshooting, multi-hop, "is it me or the platform?" | Variable cost and latency; needs loop guardrails |
| 5 | **Plan-and-execute** (`PlanAndExecuteAgent`) | 2 | Docs + live state, planned upfront | Predictable cost with tool access | Can't chase what a tool returns (the multi-hop gap) |
| 6 | **Reflection** (`ReflectionAgent(inner=…)`) | inner + 1 | Whatever the inner one gathered | Removes invented commands/doc ids, catches false premises | +1 call per question, often redundant on easy ones |
| 7 | **Cascade** (`CascadeAssistant(primary, fallback)`) | 1, or 1 + fallback | RAG first, ReAct when doubtful | Agent-level quality on hard questions at RAG cost on easy ones | Needs a reliable escalation trigger: self-reported confidence proved uncalibrated, so it also checks the answer for hedges (unresolved `<team>` placeholders, "check platform status") |

Multi-turn chat is supported: `Question.history` carries earlier turns, and
RAG folds earlier user turns into its retrieval query, so a follow-up like
"and for production?" retrieves the right doc.

## Evaluation

Free-text answers are graded deterministically in `evaluation/graders.py`:

- **Correct**: every *required fact* is present (each fact accepts several
  phrasings; matching ignores case and backticks) and no *forbidden claim*
  appears.
- **Fact recall**: partial credit across required facts.
- **Citations**: recall of the expected doc ids, plus a count of **invented**
  doc ids (ids that don't exist, which is a direct hallucination signal).
- **Intent** and **escalation** accuracy.
- Cost: LLM calls, tool calls, tokens, **$/question** and **$/correct answer**
  (list prices), **p50/p95 latency**, and failures (crashes, refusals, never
  answering).

The optional `LLMJudge` scores each answer 1–5 against a reference answer,
for things string matching can't see. Treat it as a secondary signal.

Each question is tagged by what it needs, and the **tag breakdown table** is
the main output for choosing an architecture:

| Tag | What it tests | Example |
|---|---|---|
| `docs` | Answerable from docs alone | "How do I deploy to staging?" |
| `live` | Needs live platform state | "Run 88123 failed, what's wrong?" / "CI queued 45 min — is it me?" |
| `dependent` | A tool's argument comes from an earlier tool's result | "Is notif-service close to its CPU quota?" (service → team → quota) |
| `multi_hop` | Needs chained lookups | "Where do I store a key for notif-service?" (→ team `growth`) |
| `premise` | False premise to correct | "How do I upgrade payments-api to Java 21?" (unsupported) |
| `follow_up` | Only makes sense with history | "And for production?" |
| `scope` | Not a platform question | "Can you approve my PTO?" |

## Running it

```bash
pip install -e ".[dev]"
```

Run the offline test suite (no API key needed; uses `ScriptedBackend`):

```bash
pytest
```

Run the live comparison. Authenticate first with `ant auth login` (or set `ANTHROPIC_API_KEY`):

```bash
python examples/run_eval.py
```

Useful variations:

```bash
python examples/run_eval.py --effort low --judge
```

```bash
python examples/run_eval.py --only rag react cascade --show-answers
```

Measure run-to-run variance and keep every answer for later analysis:

```bash
python examples/run_eval.py --repeats 3 --out results.json
```

The script prints the overall trade-off table, answer accuracy per question
tag, and a per-question pass/miss grid showing which facts each architecture
missed. With `--repeats`, it also prints mean and min-max accuracy across
runs. `--show-answers` prints the full text of every missed answer.

### Adapting it to your platform

1. Replace `SAMPLE_DOCS` and the `PlatformStore.with_sample_data()` fixtures in
   `knowledge.py` with your real docs (or point `DocRetriever` at your real
   index) and wire the tool handlers to your real catalog/status/CI APIs.
2. Replace `LABELED_QUESTIONS` with real questions from your support channel.
   Tag them, and write required facts as the exact commands/paths a correct
   answer must contain. 30–100 questions gives you usable signal; the 11 here
   are a starting point.
3. Re-run with a few `--effort` levels. For chat Q&A, lower effort often holds
   quality at lower cost and latency, but measure it instead of assuming.

## Implementation notes

- **Model and API usage**: `claude-opus-5-5` with adaptive thinking and an
  explicit `effort` (Opus 5.5 defaults to `medium`). `output_config.format`
  (JSON schema) is used for every structured answer, plan, critique, and
  judgement, so nothing parses JSON out of prose.
- **Refusal fallbacks**: `AnthropicBackend` enables server-side fallbacks
  (`fallbacks="default"`, beta `server-side-fallback-2026-07-01`) so a
  safety-classifier decline is retried on a fallback model in the same call.
  A refusal of the whole chain raises `LLMRefusalError`, and a `max_tokens`
  cut-off raises `LLMTruncatedError`. The harness counts both as failures.
  Pass `fallbacks=False` to turn fallbacks off.
- **Tool loop correctness**: the ReAct loop echoes the assistant content back
  verbatim, thinking blocks included (`LLMResponse.raw_content`). It also
  returns every `tool_result` for a turn in a single user message.
- **Tool errors are content, not exceptions**: the executor returns
  `is_error: true` results so agents can recover mid-trajectory.
- **Backend abstraction**: the architectures are written against real
  Messages-API shapes, so `ScriptedBackend` in tests exercises the same code
  paths as the live backend.
