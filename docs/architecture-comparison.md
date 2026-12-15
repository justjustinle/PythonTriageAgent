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
live platform state need tools. Only the ReAct loop, which can act on what
each tool returns, got every question right. Plan-and-execute was cheaper,
but it failed whenever one lookup depended on the result of another.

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
4. *What I found.* Live-state questions went from 48% (RAG) to 100%
   (ReAct). Plan-and-execute was about 15% cheaper per correct answer but
   scored 58% on dependent lookups. Checking the answer text for hedges
   fixed the cascade's accuracy. But on this question mix it escalated 11 of
   15 questions, so it cost more than running ReAct alone.
5. *What I learned about evals.* Reading failing answers turned up three
   grader errors that scores alone would have hidden. My first question set
   also couldn't separate plan-and-execute from ReAct: plan-and-execute
   scored 100% on it. Once I added dependent-lookup questions, the gap
   showed up.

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
- **Observed:** 73%, slightly ahead of RAG's 69% for about 20% more cost. It
  answered Q-05 and Q-15 correctly in every repeat; RAG missed each of them
  once.

### RAG (1 call)
A retriever finds the top-k docs (TF-IDF here, standing in for embeddings)
and puts them in the prompt.
- **Strength:** cheap, fast, and grounded. It got 100% on doc-only
  questions, at the lowest cost per correct answer ($0.016).
- **Weaknesses:**
  - Retrieval is one-shot. Follow-ups needed the history folded into the
    query.
  - It can't reach live state: 48% on `live`, 42% on `dependent` and 0% on
    `multi_hop`.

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
  the tool schemas and the growing conversation. It used about 4.5k input
  tokens per question at 2.3 calls, versus 2.4k for plan-and-execute at 2.0
  calls.
- **Observed:** the only architecture to answer all 15 questions correctly
  by itself, in every repeat.

### Plan-and-execute (always 2 calls)
1. One call plans all tool calls.
2. Code runs them, with no LLM involved, so they could run in parallel.
3. One call writes the answer from the evidence.

- **Strengths:**
  - Predictable cost and latency.
  - An auditable plan.
  - The synthesis call sees only the evidence, not a long transcript.
- **Weakness:** the plan can't react to tool results. This is what the
  `dependent` questions test, and it showed: 58% on `dependent`. It failed
  Q-12 ("Is notif-service close to its CPU quota?") in all 3 repeats. Without
  the owning team, it couldn't ask for the right quota.

### Reflection (inner architecture + 1 call)
A critic call checks the draft against the evidence and either approves it
or revises it.
- **Good at:** removing invented commands and correcting false premises.
- **Limit:** it can't add evidence the inner architecture never gathered.
  Over RAG, it kept all of RAG's live-state misses. It doubled RAG's cost
  and scored slightly lower (64% vs 69%).

### Cascade (1 call, or 1 + fallback)
RAG answers first. If the answer looks doubtful, the question re-runs on
ReAct.
- **Two escalation signals:**
  - **Self-reported confidence.** This under-escalated: RAG wrote "replace
    `<team>` with your team name" while reporting high confidence. It
    escalated 5–6 of 15 questions and missed Q-03 and Q-06 in every repeat
    (84%).
  - **Hedge detection**, added after that finding. Deterministic patterns on
    the answer text catch unresolved placeholders (`<team>`, `<run-id>`) and
    "go check X yourself" when a tool could have checked X. The runner
    includes both variants (`cascade-confidence-only` and `cascade`), so the
    improvement is measured, not assumed.
- **Observed:** hedge detection fixed accuracy (100%) but not cost. It
  escalated 11 of 15 questions, so most questions paid for RAG and then
  ReAct: $0.034 per question against ReAct's $0.028, and a 9.5s p50 latency
  against 5.7s.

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

Settings: `claude-opus-5-5`, effort `low`, all 15 questions, 3 repeats
(`results.json`, 2026-12-03). Costs are computed from measured tokens at list
price ($4 per million input tokens, $20 per million output), with no
caching. Accuracy is after correcting two grader errors (see section 6); the
raw score is in brackets.

| Architecture | Correct (raw) | $/question | $/correct | p50 latency | LLM calls |
|---|---|---|---|---|---|
| ReAct | **100%** (93%) | $0.028 | $0.028 | 5.7s | 2.3 |
| Cascade (hedge-aware) | **100%** (96%) | $0.034 | $0.034 | 9.5s | 2.9 |
| Plan-and-execute | 89% (82%) | $0.021 | $0.024 | 8.0s | 2.0 |
| Cascade (confidence only) | 84% (84%) | $0.024 | $0.029 | 4.1s | 2.1 |
| Long-context | 73% (73%) | $0.014 | $0.018 | 4.2s | 1.0 |
| RAG | 69% (67%) | $0.011 | **$0.016** | 3.9s | 1.0 |
| Reflection over RAG | 64% (62%) | $0.022 | $0.033 | 6.9s | 2.0 |
| Closed-book | 16% (16%) | $0.013 | $0.082 | 6.0s | 1.0 |

By question type, after the grader correction. The number of questions of
each type is in brackets:

| Architecture | docs (5) | follow_up (1) | live (7) | multi_hop (2) | dependent (4) | premise (1) | scope (1) |
|---|---|---|---|---|---|---|---|
| ReAct | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| Cascade (hedge-aware) | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| Plan-and-execute | 100% | 100% | 76% | 100% | **58%** | 100% | 100% |
| Cascade (confidence only) | 100% | 100% | 81% | **0%** | 100% | 100% | 100% |
| Long-context | 100% | 100% | 57% | 0% | 50% | 100% | 100% |
| RAG | 100% | 100% | 48% | 0% | 42% | 100% | 100% |
| Reflection over RAG | 100% | 100% | 38% | 0% | 33% | 100% | 100% |
| Closed-book | 20% | 0% | 0% | 0% | 0% | 33% | 100% |

Questions can carry more than one tag, so the columns overlap.

Runs were stable: no architecture moved by more than one question between
repeats. No architecture invented a doc id, and none crashed or refused.

**An earlier run** used the first 11 questions, one run each, and the old
grader. Plan-and-execute scored 100% there, ahead of ReAct (91%). That
question set had no `dependent` questions, so it couldn't show
plan-and-execute's weakness.

---

## 6. Key findings

1. **Question type picks the architecture, not the overall score.** Every
   architecture with docs scored 100% on docs questions. On live-state
   questions, RAG scored 48% and ReAct 100%. The overall score blends those
   two very different results.
2. **Tools are the step change; extra reasoning isn't.** Reflection, a
   second pass of reasoning, doubled RAG's cost and scored slightly lower. It
   couldn't fix missing information. Access to live state is what moved
   accuracy. Answering from docs alone, by long-context or RAG, topped out
   at about 70%.
3. **Planning upfront is cheaper, but it can't follow a chain.**
   Plan-and-execute was about 15% cheaper per correct answer than ReAct
   ($0.024 vs $0.028). Its synthesis call sees compact evidence, not a
   growing transcript with tool schemas. But it scored 58% on `dependent`
   questions, against ReAct's 100%. When the second lookup needs the first
   lookup's result, a plan written beforehand can't supply it. This was the
   prediction in section 2, and the data confirmed it.
4. **Self-reported confidence was not calibrated, and hedge detection fixed
   that.** The confidence-only cascade missed the confidently incomplete
   answers (Q-03 and Q-06) in every repeat. Checking the answer text for
   placeholders and "the docs don't show" caught all of them. Deterministic
   checks on the output are more reliable triggers than asking the model how
   sure it is.
5. **A cascade only saves money when most traffic is easy.** The
   hedge-aware cascade escalated 11 of 15 questions, so most questions paid
   for RAG and then ReAct. It was about 20% dearer and 4 seconds slower than
   running ReAct alone. This question set is weighted towards live
   questions, which is the worst case for a cascade. On real traffic that is
   mostly docs questions, the balance would shift. Measure the real mix
   first.
6. **A modern model with no docs refuses rather than hallucinates.** No
   invented doc ids and no made-up commands, but generic advice is useless
   to an engineer. Grounding is what makes the bot useful, not what makes it
   safe. With docs and tools, errors were missing facts, never invented
   ones.
7. **The eval needed debugging as much as the bot did.**
   - **Three grader errors**, all found by reading failing answers rather
     than scores:
     - The forbidden phrase "standing access" matched correct answers saying
       "standing access is *not* granted". Fixed in the grader.
     - Its replacement, "standing access is granted", still matches "**no**
       standing access is granted". This cost the cascade one pass.
     - Q-08's required fact accepts "not supported" but not "doesn't
       support Java 21" or "is not a supported runtime". This dropped ReAct
       and plan-and-execute to 0% on `premise`.

     The last two are now fixed in the grader, with regression tests. The
     corrected tables come from re-grading the saved answers with the fixed
     grader, which needed no new API calls. Forbidden phrases now count only
     when they aren't negated.
   - **A dataset gap.** Plan-and-execute's 100% on the first 11 questions
     showed that none of them needed an adaptive tool chain. Adding
     `dependent` questions exposed the gap.
   - **Leniency.** RAG passes some live-state questions without seeing live
     state. It guesses "maybe a runner backlog" for stuck CI, or repeats the
     generic ImagePullBackOff runbook for a failed run. Those answers contain
     an accepted phrase, so they pass. RAG's live-state scores are therefore
     slightly flattering. The fix is to require facts that can't be guessed,
     such as the incident id `INC-512` or the run id. That fix isn't made
     yet.

---

## 7. What I'd ship

A **layered design**, each layer chosen for the question types it handles
well:

1. **Intent and route first.** Out-of-scope and security events, like a
   leaked token, get a fast, fixed response or a page to a human.
2. **Doc questions:** long-context with prompt caching while the docs fit in
   context, then RAG once they outgrow it.
3. **Live-state questions:** ReAct, the only architecture that got every
   live and dependent question right, with `max_steps` as the cost cap.
   Plan-and-execute is about 15% cheaper per correct answer. It's worth
   using only if a fallback catches the dependent cases it misses, for
   example rerunning on ReAct when its evidence has an unresolved
   placeholder or a "not found" result. That combination is untested.
4. **Route on intent, not try-then-escalate.** Send capacity, incident and
   troubleshooting intents straight to the agent, rather than letting RAG
   fail first and paying for both. Keep deterministic hedge checks as a
   safety net on the RAG path. This design is untested; the measured result
   behind it is that the try-then-escalate cascade cost more than ReAct
   alone.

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

- **Small sample.** With 15 questions, one question moves a score by about
  7 points. `multi_hop` rests on two questions and `premise` on one. I'd want
  50–100 real questions from the support channel, weighted by how often each
  type is actually asked.
- **Three repeats.** LLM outputs vary. Over 3 repeats, no architecture moved
  by more than one question, so the ranking is stable for this set. That
  says nothing about other question sets.
- **Synthetic data.** Real docs are longer, messier and contradictory, which
  makes retrieval harder and helps long-context and agents more.
- **String-matching grader.** It produces false negatives when the right
  idea is phrased differently (Q-08: "doesn't support Java 21") and false
  positives on negations (Q-07: "**no** standing access is granted"). Both
  happened in this run and are now fixed. It is also too lenient on some
  live-state questions, where a guess can contain an accepted phrase
  (finding 7). Mitigations:
  - read the failing answers;
  - make required facts specific to the evidence, so a guess can't contain
    them;
  - keep the LLM judge as a second signal, and spot-check by hand.
- **One model, one effort level.** A cheaper model with tools might beat a
  bigger model without them. That's worth testing with `--model` and
  `--effort`.
- **Latency was measured from a home connection**, so treat it as relative
  between architectures, not absolute.

---

## 9. Likely interview questions

**Q: Why not always use the agent, since it's the most accurate?**
Cost, latency and predictability. On doc questions, RAG matched ReAct at
100%. Overall, RAG cost $0.011 per question against ReAct's $0.028, and its
p50 latency was 3.9s against 5.7s. Most traffic to a bot like this is doc
questions, so you'd pay agent prices for RAG-level work. Routing by intent
avoids that. A try-then-escalate cascade only helps if most questions never
escalate.

**Q: When does ReAct beat plan-and-execute?**
When a tool's input depends on another tool's output and you can't guess
it upfront. One example: service → owning team → that team's quota. Another:
service → latest run id → that run's logs. Plan-and-execute plans blind;
ReAct can chase what it finds. I added the `dependent` question type to
measure exactly this: ReAct scored 100% on it and plan-and-execute 58%. On
the original questions, which didn't need chaining, plan-and-execute
actually scored higher.

**Q: How do you evaluate free-text answers?**
Required facts with accepted phrasings, forbidden claims, citation recall
and invented citations, all deterministic. An LLM judge is a secondary
signal. And always read the failures: that's how I found three grader
errors, two of which were marking correct answers wrong.

**Q: How do you stop hallucination?**
Give the model the facts (docs and tools) and require citations. Measure
invented citations directly. Add a critic pass where it's worth the cost,
and instruct the model to say "I don't know" with low confidence. The
closed-book run showed the model mostly refuses rather than invents, so the
bigger risk is *incomplete* answers.

**Q: Did the cascade work?**
For accuracy, yes; for cost, not on this question set. Confidence alone
under-escalated, because RAG reported high confidence on answers containing
an unresolved `<team>` placeholder. That version scored 84%. Adding
deterministic hedge detection on the answer text raised it to 100%. But it
escalated 11 of 15 questions, so it cost about 20% more than ReAct alone.
The lesson is that a cascade's value depends on the traffic mix. I'd
measure what share of real questions are docs-only before choosing one, and
consider routing on intent instead.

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
- Write grader test cases for negations and paraphrases before trusting a
  score.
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
