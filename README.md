# Platform Enablement Assistant — architecture comparison

Working prototypes of a **platform enablement chatbot** (the assistant that
answers engineers' questions about an internal developer platform: deploys,
CI, databases, secrets, quotas, prod access) built on the Anthropic Messages
API. It implements seven architectures side by side, plus an evaluation
harness that shows which ones answer which kinds of questions better or worse,
and what each one costs.

**Interview write-up:** [`docs/architecture-comparison.md`](docs/architecture-comparison.md)
covers the pitch, method, results, findings, a production design,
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

## Results

Latest run: `claude-opus-5-5`, effort `low`, all 15 questions, 3 repeats
(`results.json`, 2026-12-03). Costs use list prices with no caching. Accuracy
is shown after correcting two grader errors (see
[Grader errors](#grader-errors-found-in-this-run)); the raw score is in
brackets.

| Architecture | Correct (raw) | $/question | $/correct | p50 latency | LLM calls | Escalated |
|---|---|---|---|---|---|---|
| ReAct | **100%** (93%) | $0.028 | $0.028 | 5.7s | 2.3 | |
| Cascade (hedge-aware) | **100%** (96%) | $0.034 | $0.034 | 9.5s | 2.9 | 11 of 15 |
| Plan-and-execute | 89% (82%) | $0.021 | $0.024 | 8.0s | 2.0 | |
| Cascade (confidence only) | 84% (84%) | $0.024 | $0.029 | 4.1s | 2.1 | 5–6 of 15 |
| Long-context | 73% (73%) | $0.014 | $0.018 | 4.2s | 1.0 | |
| RAG | 69% (67%) | $0.011 | $0.016 | 3.9s | 1.0 | |
| Reflection over RAG | 64% (62%) | $0.022 | $0.033 | 6.9s | 2.0 | |
| Closed-book | 16% (16%) | $0.013 | $0.082 | 6.0s | 1.0 | |

Runs were stable: no architecture moved by more than one question between
repeats. No architecture invented a doc id, and none crashed or refused.

Passes out of 3 repeats, after the grader correction:

| Architecture | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ReAct | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| Cascade (hedge-aware) | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| Plan-and-execute | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | **0** | 3 | **1** | 3 |
| Cascade (confidence only) | 3 | 3 | **0** | 3 | 2 | **0** | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| Long-context | 3 | 3 | **0** | 3 | 3 | **0** | 3 | 3 | 3 | 3 | 3 | **0** | 3 | **0** | 3 |
| RAG | 3 | 3 | **0** | 3 | 2 | **0** | 3 | 3 | 3 | 3 | 3 | **0** | 3 | **0** | 2 |
| Reflection over RAG | 3 | 3 | **0** | 3 | 1 | **0** | 3 | 3 | 3 | 3 | 3 | **0** | 3 | **0** | 1 |

Closed-book passes only Q-08 (once), Q-10 and Q-11.

### Key findings

1. **Only a tool loop that can act on what a tool returns gets everything
   right.** ReAct answered all 15 questions correctly in every repeat.
   Plan-and-execute fixes its tool calls before it sees any results, so it
   fails the `dependent` questions: Q-12 (0 of 3) and Q-14 (1 of 3). Both
   need the owning team from `lookup_service` before the quota lookup. In an
   earlier 11-question run without `dependent` questions, plan-and-execute
   scored 100%. That score came from gaps in the dataset, not from the
   architecture.
2. **The hedge-aware cascade fixed accuracy but not cost.** Checking the
   answer text for hedges (`<team>` placeholders, "docs don't show") caught
   every confidently incomplete RAG answer. The confidence-only cascade
   missed Q-03 and Q-06 in every repeat. But this question set is mostly live
   and multi-hop, so the cascade escalated 11 of 15 questions. It paid for
   RAG and then ReAct, which made it about 20% dearer and 4 seconds slower
   than running ReAct alone. A cascade only saves money when most traffic can
   be answered from docs. Measure your real traffic mix before choosing one.
3. **Answering from docs alone tops out at about 70%.** Long-context and RAG
   both get every `docs` question right. They miss the same questions: live
   usage figures (Q-06, Q-12, Q-14) and the service → team hop (Q-03).
   Long-context costs about 20% more than RAG and was more consistent. RAG
   occasionally missed Q-05 and Q-15, which long-context always answered.
4. **Self-critique can't add missing facts.** Reflection over RAG doubled
   RAG's cost and scored slightly lower. A second pass over the same
   evidence can't find a number that retrieval never fetched.
5. **Missing facts, not made-up ones, cause the errors.** No architecture
   invented a citation. The models without the facts said so, or left a
   placeholder. Closed-book declined to give platform-specific commands
   rather than guessing them. Grounding is what makes the assistant useful.
   Hallucination wasn't the main risk in this setup.
6. **On cost per correct answer, the options form a clear ladder:** RAG
   ($0.016) → long-context ($0.018) → plan-and-execute ($0.024) → ReAct
   ($0.028). Each step buys more accuracy. Reflection and the confidence-only
   cascade cost more than plan-and-execute and score lower, so neither is
   worth using.

### Grader errors found in this run

Reading the missed answers, not just the scores, showed two grader errors.
Both are now fixed, in `graders.py` and `dataset.py`, with regression tests
in `tests/test_graders.py`:

- **Q-08 (premise):** the required fact accepts "not supported", "isn't
  supported" and "unsupported". It rejects correct answers that say "the
  platform doesn't support Java 21" or "is not a supported runtime". This
  dropped ReAct and plan-and-execute to 0% on `premise`.
- **Q-07 (forbidden claim):** "standing access is granted" matches correct
  answers that say "**no** standing access is granted". This cost the cascade
  one pass.

The corrected scores come from re-grading the answers saved in
`results.json` with the fixed grader. That made no new API calls. A forbidden
phrase now counts only when no negation (such as "no", "not" or "don't")
comes just before it. Q-08 also accepts "doesn't support" and "isn't a
supported".

### Caveats

- 15 questions, so one question is worth about 7 points. `multi_hop` rests
  on two questions and `premise` on one.
- One model at one effort level. The ranking may change at higher effort or
  with a smaller model.
- The question mix sets the cascade's economics. This set is weighted toward
  live and multi-hop questions, which is the worst case for a cascade.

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
