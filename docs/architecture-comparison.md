# Comparing LLM architectures for a platform enablement chatbot

Interview prep for this project: what I built, how I measured it, what the
numbers say, and the questions I expect to be asked.

---

## 1. The pitch

**30 seconds.**
I built a platform enablement chatbot, the assistant engineers ask about
deploys, CI failures, quotas and prod access. I implemented it seven ways,
from a single model call up to tool-using agents. I built an evaluation
harness that grades every answer on correctness, grounding and cost. The main
finding is that the right architecture depends on what kind of question is
being asked. Doc-only questions are solved cheaply with RAG. Questions about
live platform state need tools, and the cheapest accurate option was a
plan-and-execute agent, not the open-ended ReAct loop.

**2 minutes:** add these points, in this order:
1. *Why this problem.* The bot has two kinds of knowledge. **Static docs**
   (runbooks, policies) and **live state** (who owns a service, whether CI is
   degraded right now). That split is exactly what separates the
   architectures.
2. *What I compared.* Closed-book, long-context, RAG, ReAct,
   plan-and-execute, reflection, and a cascade.
3. *How I measured.* Labeled questions, each tagged by what it needs.
   Deterministic grading checks for the exact commands a correct answer must
   contain and flags invented doc ids. The harness also tracks cost in
   dollars and p50/p95 latency.
4. *What I found.* Live-state questions went from 33% (RAG) to 100% with
   tool-using agents. Plan-and-execute matched ReAct's accuracy at a lower
   cost per correct answer. The cascade underperformed because RAG's
   self-reported confidence wasn't calibrated.
5. *What I learned about evals.* I found and fixed a bug in my own grader.
   I also found my question set couldn't separate plan-and-execute from
   ReAct, so I added questions that could.

---

## 2. The problem

A platform enablement bot is a good test case because the questions differ
in what they need:

| Question type (tag) | Example | What it needs |
|---|---|---|
| `docs` | "How do I deploy to staging?" | The right doc |
| `follow_up` | "And for production?" | Conversation history |
| `premise` | "How do I upgrade payments-api to Java 21?" | Recognize Java 21 isn't supported, and say so |
| `scope` | "Can you approve my PTO?" | Decline briefly |
| `live` | "Run 88123 failed, why?" / "CI queued 45 min, is it me?" | Live platform state via tools |
| `multi_hop` | "Where do I store a key for notif-service?" | Combine a lookup (owner = growth) with a doc (`secret/<team>/<service>`) |
| `dependent` | "Is notif-service close to its CPU quota?" | Tool B's **argument** comes from tool A's **result** (service → team → quota) |

The difference between `multi_hop` and `dependent` matters. In a
`multi_hop` question, every lookup can be planned upfront and combined at the
end. In a `dependent` question, the bot can't know what to ask the second
tool until the first one answers. Plan-and-execute should struggle on
`dependent`, and ReAct shouldn't.

Everything a correct answer depends on lives in a simulated `PlatformStore`:
8 docs, a service catalog, platform status, team quotas and CI runs. This
keeps the comparison reproducible and runnable offline.

---

## 3. The seven architectures

Every architecture returns the same structured output: `answer`, `intent`,
`sources`, `escalate` and `confidence`. That makes them interchangeable in
the harness and comparable on intent and escalation, not just answer text.

### Closed-book (1 call)
The model answers with no internal docs.
- **Role:** the floor, and a hallucination test.
- **Observed:** Opus 5.5 didn't invent commands. It said "I don't have the
  docs" and gave generic advice. That's safe, but not useful (27% correct).

### Long-context, or "stuff everything" (1 call)
Every doc goes into the prompt.
- **Strength:** there's no retrieval step that can miss a doc. This is what
  Claude Projects does while project knowledge fits in context; it switches
  to retrieval when knowledge gets large.
- **Cost:** grows with knowledge-base size, but the docs prefix is identical
  on every request, so **prompt caching** makes it cheap at volume.
- **Limit:** can't see live state.

### RAG (1 call)
A retriever finds the top-k docs (TF-IDF here, standing in for embeddings)
and puts them in the prompt.
- **Strength:** cheap, fast, and grounded. It got 80–100% on doc-only
  questions.
- **Weaknesses:**
  - Retrieval is one-shot. Follow-ups needed the history folded into the
    query.
  - It can't reach live state: 33% on `live` and 0% on `multi_hop`.

### ReAct (2–8 calls)
The model loops. It chooses a tool, reads the result, then decides whether
to look further or submit through a `submit_answer` tool, which gives a clean
termination signal.
- **Strength:** adaptive. It can chase what it finds, which is what
  `dependent` questions need.
- **Cost:** variable and model-chosen, so it needs guardrails: `max_steps`, a
  nudge when the model replies in prose, and tool errors returned as content
  so it can recover.
- **Token cost is higher than the call count suggests.** Every turn resends
  the tool schemas and the growing conversation. It used 41.9k input tokens
  for 2.0 calls per question on average, versus 27.2k for plan-and-execute.

### Plan-and-execute (always 2 calls)
1. One call plans all tool calls.
2. Code runs them, with no LLM involved, so they could run in parallel.
3. One call writes the answer from the evidence.

- **Strengths:**
  - Predictable cost and latency.
  - An auditable plan.
  - The synthesis call sees only the evidence, not a long transcript.
- **Weakness:** the plan can't react to tool results. This is what the
  `dependent` questions test.

### Reflection (inner architecture + 1 call)
A critic call checks the draft against the evidence and either approves it
or revises it.
- **Good at:** removing invented commands and correcting false premises.
- **Limit:** it can't add evidence the inner architecture never gathered.
  Over RAG, it kept all of RAG's live-state misses. It doubled RAG's cost
  with no measured gain.

### Cascade (1 call, or 1 + fallback)
RAG answers first. If the answer looks doubtful, the question re-runs on
ReAct.
- **Two escalation signals:**
  - **Self-reported confidence.** This failed: RAG wrote "replace `<team>`
    with your team name" while reporting high confidence. It escalated only
    1 of 11 questions.
  - **Hedge detection**, added after that finding. Deterministic patterns on
    the answer text catch unresolved placeholders (`<team>`, `<run-id>`) and
    "go check X yourself" when a tool could have checked X. The runner now
    includes both variants (`cascade-confidence-only` and `cascade`), so the
    improvement is measured, not assumed.

---

## 4. How I evaluated

**Deterministic grading is the headline metric**, because it's free,
repeatable and auditable:
- **Required facts.** Exact commands and paths a correct answer must
  contain. Each fact accepts several phrasings, and matching ignores case and
  backticks. Example: `plat registry login`, plus either `unauthorized` or
  `ImagePullBackOff`.
- **Forbidden claims.** Phrases that only appear in a wrong answer.
- **Invented citations.** Doc ids that don't exist, a direct hallucination
  signal.
- **Intent and escalation accuracy.** Does the bot know what kind of request
  it is, and when a human must act?
- **Cost and latency:** LLM calls, tool calls, tokens, **$/question**,
  **$/correct answer**, and **p50/p95 latency**.

**Why "$ per correct answer".** Cost per request rewards cheap wrong answers.
Cost per *correct* answer is what you'd actually pay for useful output.

**The LLM judge is secondary.** An optional 1–5 score against a reference
answer catches what string matching can't, such as clarity or whether a
premise was really corrected. It has its own variance and bias, especially
when the same model family is both answering and judging. So I use it to
investigate, not to rank.

**The tag breakdown is the decision view.** An architecture's overall score
hides that it can be perfect on one question type and useless on another.

**Repeat runs** (`--repeats N`) report mean and min–max, because one run of
an LLM system is one sample. **JSON export** (`--out`) keeps every answer, so
results can be re-graded without re-running.

---

## 5. Results so far

Settings: `claude-opus-5-5`, effort `low`, the first 11 questions, one run
each. Costs are computed from measured tokens at list price ($4 per million
input tokens, $20 per million output), with no caching.

| Architecture | Correct | $/question | $/correct | Avg latency | LLM calls |
|---|---|---|---|---|---|
| Plan-and-execute | **100%** | $0.021 | **$0.021** | 7.9s | 2.0 |
| ReAct | 91% | $0.025 | $0.027 | 5.0s | 2.0 |
| Cascade (confidence only) | 82% | $0.014 | $0.017 | 4.4s | 1.3 |
| Reflection over RAG | 73% | $0.021 | $0.029 | 6.6s | 2.0 |
| RAG | 64%, about 73% with the grader fix | $0.011 | $0.017 | 3.9s | 1.0 |
| Closed-book | 27% | $0.012 | $0.043 | 5.6s | 1.0 |

By question type:

| Architecture | docs | follow_up | live | multi_hop | premise | scope |
|---|---|---|---|---|---|---|
| Plan-and-execute | 100% | 100% | 100% | 100% | 100% | 100% |
| ReAct | 100% | 100% | 100% | 100% | 0% | 100% |
| Cascade | 100% | 100% | 67% | 0% | 100% | 100% |
| Reflection over RAG | 100% | 100% | 33% | 0% | 100% | 100% |
| RAG | 80% | 100% | 33% | 0% | 100% | 100% |
| Closed-book | 20% | 0% | 0% | 0% | 100% | 100% |

**Not run yet:** long-context, the hedge-aware cascade, and the 4 new
`dependent` questions (Q-12 to Q-15). Re-run with:

```bash
python examples/run_eval.py --effort low --repeats 3 --out results.json
```

Then update this section. If plan-and-execute drops on `dependent` while
ReAct holds, that's the key result for the interview.

---

## 6. Key findings

1. **Question type picks the architecture, not the overall score.** RAG and
   the agents tie on docs questions. On live-state questions, RAG scored 33%
   and the agents scored 100%. The overall score blends those two very
   different results.
2. **Tools are the step change; extra reasoning isn't.** Reflection, a
   second pass of reasoning, added cost but couldn't fix missing information.
   Access to live state is what moved accuracy.
3. **Plan-and-execute beat ReAct on cost per correct answer.** It was about
   20% cheaper per correct answer ($0.021 vs $0.027), because its synthesis call sees compact
   evidence instead of a growing transcript with tool schemas. The trade-off
   is latency: two sequential calls at 7.9s versus 5.0s.
4. **Self-reported confidence was not calibrated.** The cascade's
   confidence-only escalation missed answers that were confidently
   incomplete. Deterministic checks on the output text are more reliable
   triggers than asking the model how sure it is.
5. **A modern model with no docs refuses rather than hallucinates.** No
   invented doc ids and no made-up commands, but generic advice is useless
   to an engineer. Grounding is what makes the bot useful, not what makes it
   safe.
6. **The eval needed debugging as much as the bot did.**
   - **A grader bug.** The forbidden phrase "standing access" also matched
     correct answers saying "standing access is *not* granted". Reading the
     failing answers, not just the scores, caught it.
   - **A dataset gap.** Plan-and-execute's 100% exposed that none of my
     questions needed an adaptive tool chain. I added the `dependent` tag to
     test that.

---

## 7. What I'd ship

A **layered design**, each layer chosen for the question types it handles
well:

1. **Intent and route first.** Out-of-scope and security events, like a
   leaked token, get a fast, fixed response or a page to a human.
2. **Doc questions:** long-context with prompt caching while the docs fit in
   context, then RAG once they outgrow it.
3. **Live-state questions:** plan-and-execute by default for predictable
   cost. Fall back to ReAct when the plan's evidence is incomplete, such as
   an unresolved placeholder or a "not found" result, or when the question is
   tagged dependent.
4. **Escalation triggers:** deterministic hedge checks plus confidence, tuned
   on the eval set.

**Production guardrails:**
- `max_steps` on loops.
- Tool errors returned as content so the agent can recover.
- Server-side refusal fallbacks.
- `max_tokens` truncation treated as a failure.
- Read-only tools, with no write actions without human approval.
- Treat retrieved docs and tool output as untrusted input, since they're a
  prompt-injection path.

**Latency:** stream the final answer, and run plan-and-execute's tool calls
in parallel.

**Observability:** log the route taken, tool calls, tokens and latency for
every conversation. Sample production questions back into the eval set.

---

## 8. Limitations, and how I'd answer "how do you know?"

- **Small sample.** With 11 questions (now 15), one question moves a score
  by 7–9 points. I'd want 50–100 real questions from the support channel,
  weighted by how often each type is actually asked.
- **Single run.** LLM outputs vary. `--repeats` measures the spread, and
  differences inside it aren't a ranking.
- **Synthetic data.** Real docs are longer, messier and contradictory, which
  makes retrieval harder and helps long-context and agents more.
- **String-matching grader.** It can produce false negatives when the right
  idea is phrased differently (possibly ReAct's Q-08 miss) and false
  positives (the Q-07 bug). Mitigation: read the failing answers, keep the
  LLM judge as a second signal, and spot-check by hand.
- **One model, one effort level.** A cheaper model with tools might beat a
  bigger model without them. That's worth testing with `--model` and
  `--effort`.
- **Latency was measured from a home connection**, so treat it as relative
  between architectures, not absolute.

---

## 9. Likely interview questions

**Q: Why not always use the agent, since it's the most accurate?**
Cost, latency and predictability. On doc questions, RAG matched the agents
at about half the cost and about 1s faster. Most traffic to a bot like this
is doc questions, so you'd pay agent prices for RAG-level work. The cascade
and layered designs exist to avoid that.

**Q: When does ReAct beat plan-and-execute?**
When a tool's input depends on another tool's output and you can't guess
it upfront. One example: service → owning team → that team's quota. Another:
service → latest run id → that run's logs. Plan-and-execute plans blind;
ReAct can chase what it finds. I added the `dependent` question type to
measure exactly this.

**Q: How do you evaluate free-text answers?**
Required facts with accepted phrasings, forbidden claims, citation recall
and invented citations, all deterministic. An LLM judge is a secondary
signal. And always read the failures; that's how I found a grader bug.

**Q: How do you stop hallucination?**
Give the model the facts (docs and tools) and require citations. Measure
invented citations directly. Add a critic pass where it's worth the cost,
and instruct the model to say "I don't know" with low confidence. The
closed-book run showed the model mostly refuses rather than invents, so the
bigger risk is *incomplete* answers.

**Q: Your cascade only escalated 1 of 11 questions. Why?**
RAG's confidence wasn't calibrated. It reported high confidence on answers
containing an unresolved `<team>` placeholder. I added deterministic hedge
detection on the answer text as a second trigger, and kept the
confidence-only variant in the eval so the difference is measured.

**Q: How would this scale to 10,000 docs?**
Long-context stops fitting, so move to retrieval: embeddings, hybrid search
with keyword matching, and a reranker. Possibly expose retrieval as a tool
so the model can search more than once, which is agentic retrieval. The eval
harness stays the same; you'd add retrieval metrics such as recall@k.

**Q: How do you handle follow-up questions?**
Pass the conversation history. For RAG, also fold earlier user turns into
the retrieval query, because "and for production?" retrieves nothing on its
own.

**Q: What does the cost model look like?**
Cost per question is calls × (input + output tokens) × price. Agents resend
tool schemas and history every turn, so input tokens grow faster than the
call count. Cost per *correct* answer is the number to optimize. Prompt
caching cuts the cost of repeated prefixes such as system prompts, tool
schemas and stuffed docs.

**Q: What would you do differently?**
- Start from real questions out of the support channel.
- Build the dependent-lookup cases in from day one.
- Run repeats from the start.
- Compare model sizes alongside architectures.

**Q: Security concerns with tool-using agents?**
- Keep tools read-only; anything that writes needs human approval.
- Least-privilege credentials for tool backends.
- Treat docs and tool output as untrusted, since they're a prompt-injection
  path.
- Route security events to humans. The bot should escalate a leaked token,
  not handle it, and the eval checks this.

**Q: Why structured outputs?**
Every architecture returns the same schema-validated object, so nothing
parses JSON out of prose. That makes architectures interchangeable in the
harness, and makes intent and escalation measurable.

---

## 10. Glossary

- **RAG (retrieval-augmented generation):** retrieve relevant documents,
  then generate an answer grounded in them.
- **ReAct (reason + act):** an agent loop that alternates reasoning with tool
  calls until it decides to answer.
- **Plan-and-execute:** plan all tool calls first, run them, then synthesize.
- **Reflection / critic:** a second model pass that reviews and revises a
  draft.
- **Cascade / model routing:** try a cheap path, escalate to an expensive
  one on a trigger.
- **Long-context stuffing:** put the whole knowledge base in the prompt.
- **Prompt caching:** the API reuses a byte-identical prompt prefix at a
  fraction of the cost.
- **Calibration:** whether reported confidence matches actual accuracy.
- **p50/p95 latency:** median and 95th-percentile response time. p95 is what
  your unluckiest users feel.
