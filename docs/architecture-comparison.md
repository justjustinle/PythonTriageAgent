# Comparing LLM architectures for a platform enablement chatbot

Interview prep for this project: what I built, how I measured it, what the
numbers say, and the questions I expect to be asked.

---

## 1. The pitch

**30 seconds.**
I built a platform enablement chatbot, the assistant engineers ask about
deploys, CI failures, quotas and prod access. I implemented it seven ways,
from a single model call up to tool-using agents, and built an evaluation
harness that grades every answer on correctness, grounding, dollar cost and
latency, over repeated runs. The main finding is that the right architecture
depends on what kind of question is being asked. Doc questions are solved
cheaply with RAG or long-context. Questions about live platform state need
tools. And when one lookup depends on another's result, an adaptive ReAct
loop got 100% where plan-and-execute got 50%.

**2 minutes:** add these points, in this order:
1. *Why this problem.* The bot has two kinds of knowledge. **Static docs**
   (runbooks, policies) and **live state** (who owns a service, whether CI is
   degraded right now). That split is exactly what separates the
   architectures.
2. *What I compared.* Closed-book, long-context, RAG, ReAct,
   plan-and-execute, reflection, and two cascade variants.
3. *How I measured.* 15 labeled questions, each tagged by what it needs.
   Deterministic grading checks for the exact commands a correct answer must
   contain and flags invented doc ids. The harness also tracks $/correct
   answer and p50/p95 latency, over 3 repeated runs.
4. *What I found.*
   - ReAct was the best single architecture: 93% correct, $0.028/question,
     5.4s median.
   - Plan-and-execute was 25% cheaper per question but scored 50% on
     dependent lookups, because it plans blind.
   - A cascade (RAG first, ReAct when the answer hedges) reached 96–100%,
     but escalated so often that it cost more than ReAct alone.
   - Reflection doubled RAG's cost with no accuracy gain.
5. *What I learned about evals.*
   - I found and fixed a bug in my own grader.
   - My first question set couldn't separate plan-and-execute from ReAct,
     so I added questions that could, and the prediction held.
   - The grader still gives docs-only architectures credit for good guesses
     on some live-state questions. I can explain why, and how I'd fix it.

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
  docs" and gave generic advice. That's safe, but not useful (16% correct).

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
- **Strength:** cheap, fast, and grounded. It got 100% on doc-only
  questions.
- **Weaknesses:**
  - Retrieval is one-shot. Follow-ups needed the history folded into the
    query.
  - It can't reach live state: 0% on `multi_hop`, and its 57% on `live` is
    mostly lucky generic guesses (see finding 6).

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
  the tool schemas and the growing conversation. Over 15 questions it used 68.0k
  input tokens for 2.3 calls per question on average, versus 35.5k for
  plan-and-execute.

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
ReAct, and you pay for both.
- **Two escalation triggers, both measured:**
  - **Self-reported confidence only** (`cascade-confidence-only`). On the
    first 11 questions it escalated just 1. RAG wrote "replace `<team>` with
    your team name" while reporting high confidence. On 15 questions it
    reached 84% mean accuracy.
  - **Confidence plus hedge detection** (`cascade`). Deterministic patterns
    on the answer text catch unresolved placeholders (`<team>`, `<run-id>`)
    and "go check X yourself" when a tool could have checked X. This reached
    96% mean accuracy (93–100% over 3 runs).
- **The catch:** the hedge trigger fires on most questions, roughly 80% by
  the cost arithmetic. So the cascade paid for RAG *and* ReAct almost every
  time: $0.034/question and 9.3s median, worse than ReAct alone on both.
- **The lesson:** a cascade only saves money when the escalation rate is
  low. Tuning the trigger is a precision/recall trade-off between missed bad
  answers and wasted escalations, and it needs measuring like any classifier.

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

## 5. Results

**Settings:** `claude-opus-5-5`, effort `low`, 15 questions, 3 repeated
runs. Costs are computed from measured tokens at list price ($4 per million
input tokens, $20 per million output), with no prompt caching. The tables
show the last run; the repeat summary shows the spread.

| Architecture | Correct (mean of 3, range) | $/question | $/correct | Latency p50 / p95 | Avg LLM calls |
|---|---|---|---|---|---|
| Cascade (confidence + hedges) | **96%** (93–100%) | $0.034 | $0.034 | 9.3s / 12.1s | 2.9 |
| **ReAct** | **93%** (93–93%) | $0.028 | $0.030 | 5.4s / 6.8s | 2.3 |
| Cascade (confidence only) | 84% (80–87%) | $0.024 | $0.028 | 4.2s / 12.3s | 2.1 |
| Plan-and-execute | 82% (80–87%) | $0.021 | $0.026 | 8.4s / 10.0s | 2.0 |
| Long-context | 73% (73–73%) | $0.014 | $0.018 | 4.5s / 5.7s | 1.0 |
| RAG | 67% (67–67%) | **$0.011** | **$0.017** | **4.0s** / 5.1s | 1.0 |
| Reflection over RAG | 67% (last run) | $0.022 | $0.032 | 7.1s / 8.3s | 2.0 |
| Closed-book | 16% (13–20%) | $0.013 | $0.064 | 6.3s / 7.3s | 1.0 |

By question type (last run; *n* is the number of questions with that tag):

| Architecture | dependent (4) | docs (5) | follow_up (1) | live (7) | multi_hop (2) | premise (1) | scope (1) |
|---|---|---|---|---|---|---|---|
| Cascade | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| ReAct | **100%** | 100% | 100% | 100% | 100% | 0% | 100% |
| Cascade (confidence only) | 100% | 100% | 100% | 86% | 0% | 100% | 100% |
| Plan-and-execute | **50%** | 100% | 100% | 71% | 100% | 0% | 100% |
| Long-context | 50% | 100% | 100% | 57% | 0% | 100% | 100% |
| RAG | 50% | 100% | 100% | 57% | 0% | 0% | 100% |
| Reflection over RAG | 50% | 100% | 100% | 43% | 0% | 100% | 100% |
| Closed-book | 0% | 20% | 0% | 0% | 0% | 100% | 100% |

**How to read it:**
- **Every architecture with docs scored 100% on doc questions.** The
  differences are entirely in live-state and dependent questions, and in
  cost.
- **Plan-and-execute's dependent misses are Q-12 and Q-14,** the two where
  the second lookup needs the team name from the first ("Is notif-service
  close to its CPU quota?"). It couldn't plan a quota lookup without knowing
  the team. ReAct looked up the service, read `team: growth`, and then
  checked growth's quota.
- **Treat one-question differences as noise.** One question moves a score by
  about 7 points, and plan-and-execute and both cascades varied by that much
  between runs.
- **Treat the `premise` column as noise too.** It's a single question (Q-08,
  Java 21), and which architectures pass it changed between runs. That
  suggests phrasing sensitivity in the grader, not a real capability
  difference.
- **RAG and long-context are over-credited on `live` (57%).** They can't see
  live state, so those passes are good generic guesses that happen to
  contain the accepted phrases. See finding 6.

---

## 6. Key findings

1. **Question type picks the architecture, not the overall score.** On doc
   questions every grounded architecture scored 100%, and RAG did it for
   $0.011. On dependent lookups the spread was 50% to 100%. A single average
   hides both facts.
2. **The prediction held: adaptivity matters exactly when lookups depend on
   each other.**
   - ReAct: 100% on dependent questions.
   - Plan-and-execute: 50%. It passed the dependent questions whose second
     lookup could be guessed (check CI status) and failed the ones that
     needed a value from the first result (the owning team).
   - This is the cleanest result in the project, because I predicted it
     before measuring it.
3. **ReAct was the best single architecture.**
   - 93% correct, identical across 3 runs.
   - Faster than plan-and-execute (5.4s vs 8.4s median), because it often
     needs one tool round, not a forced plan step.
   - It costs 34% more per question than plan-and-execute, but per *correct*
     answer the gap shrinks to about 15% ($0.030 vs $0.026).
4. **Cascades only pay off at a low escalation rate.**
   - Hedge detection fixed the cascade's accuracy (84% → 96%) but escalated
     about 80% of questions.
   - As a result it cost more and ran slower than just using ReAct.
   - The trigger is a classifier and needs tuning like one. Also, my question
     set is about half live-state questions; real traffic is probably mostly
     doc questions, where the cascade's economics would look much better.
5. **Extra reasoning doesn't replace missing information.**
   - Reflection over RAG scored the same 67% as RAG at about double the cost.
   - The critic can catch invented commands, but it can't learn who owns a
     service.
   - Tools are the step change.
6. **The eval needed debugging as much as the bot did.** Three examples:
   - **A false positive.** "Standing access" was meant to be forbidden, but
     it also matched correct answers saying standing access is *not*
     granted. I caught it by reading the failing answers.
   - **A coverage gap.** Plan-and-execute's early 100% exposed that no
     question needed an adaptive tool chain. I added the `dependent` tag.
   - **Leniency.** RAG passes some live-state questions without seeing live
     state. For example, it suggests "maybe a runner backlog" for stuck CI,
     or repeats the generic ImagePullBackOff runbook for a failed run. Those
     answers contain the accepted phrases, so they pass. The fix is to
     require evidence-specific facts that can't be guessed, such as the
     incident id `INC-512` or the run id.
7. **Long-context slightly beat RAG on the same docs.** 73% vs 67%, with the
   difference being the single premise question, so it's within noise. It
   cost 22% more per question uncached. With prompt caching on the stable
   docs prefix, it would likely be the cheaper of the two at volume.
8. **A modern model with no docs refuses rather than hallucinates.**
   Closed-book produced zero invented doc ids and mostly said "I don't have
   the docs". That's safe but useless: 16% correct at $0.064 per correct
   answer, the worst value in the table.

---

## 7. What I'd ship

A **layered design**, each layer chosen for the question types it handles
well:

1. **Intent and route first.** Out-of-scope and security events, like a
   leaked token, get a fast, fixed response or a page to a human.
2. **Doc questions:** long-context with prompt caching while the docs fit in
   context, then RAG once they outgrow it.
3. **Live-state questions:** ReAct. It was the most accurate single
   architecture and was 100% on dependent lookups. Use plan-and-execute only
   for question types known to need fixed, guessable lookups, where its
   predictable cost matters more than adaptivity.
4. **Routing between them:** route on intent up front rather than
   "try RAG, then escalate". The measured cascade escalated about 80% of the
   time and lost to ReAct on cost and latency. If you do cascade, track the
   escalation rate as a first-class metric and tune the trigger against it.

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
- **String-matching grader.** It produced one false positive (Q-07,
  fixed), it may produce false negatives when the right idea is phrased
  differently (Q-08 flipped between runs), and it was too lenient on some
  live-state questions (finding 6). Mitigations:
  - read the failing answers;
  - make required facts evidence-specific, so a guess can't contain them;
  - keep the LLM judge as a second signal, and spot-check by hand.
- **One model, one effort level.** A cheaper model with tools might beat a
  bigger model without them. That's worth testing with `--model` and
  `--effort`.
- **Latency was measured from a home connection**, so treat it as relative
  between architectures, not absolute.

---

## 9. Likely interview questions

**Q: Why not always use the agent, since it's the most accurate?**
Per question, ReAct cost 2.5× as much as RAG ($0.028 vs $0.011) and was
about 1.4s slower, yet on doc questions both scored 100%. If most real
traffic is doc questions, you'd pay agent prices for RAG-level work. So route
by intent: RAG or long-context for docs, ReAct for live state.

**Q: When does ReAct beat plan-and-execute?**
When a tool's input depends on another tool's output. I measured this
directly: on those questions, ReAct scored 100% and plan-and-execute 50%.
Take "Is notif-service close to its CPU quota?". The quota tool needs a team
name, and only the service lookup reveals it's `growth`. Plan-and-execute
plans before seeing any results, so it can't fill that in. It still wins on
cost per question when lookups are predictable.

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

**Q: Your cascade was the most accurate. Why not ship it?**
It escalated about 80% of questions, so it paid for RAG and ReAct almost
every time. It cost $0.034/question with a 9.3s median, against $0.028 and
5.4s for ReAct alone, for a gain within run-to-run noise (96% vs 93%).

The first version had the opposite problem: confidence-only escalation
triggered too rarely, because RAG reported high confidence on answers
containing an unresolved `<team>` placeholder. Both failures say the same
thing: the escalation trigger is a classifier. You measure its precision and
recall and tune it, or you route on intent instead.

**Q: How do you know your grader is right?**
I don't assume it is. I read the failing answers, which found a false
positive. I added questions when the scores didn't separate architectures I
expected to differ. And I can show where it's still too lenient: RAG gets
credit for guessing "runner backlog" on a stuck-CI question it can't
actually see. The fix is evidence-specific required facts, such as the
incident id, plus an LLM judge and manual spot checks.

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
