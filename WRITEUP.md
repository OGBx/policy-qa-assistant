# Write-up: failures, improvements and limitations

## Results in one line

On the 15 test questions: **11 correct answers, 3 correct refusals, 1 failure** (Q7,
partially correct). No missed refusals, no wrong refusals, and every returned quote
appears word for word in its source document.

## Where the assistant failed

### 1. Q7: a conditional rule applied unconditionally (test set)
*"I lost my work laptop. What should I do?"* The assistant correctly said to report it to IT
Support within 24 hours so the device can be locked and wiped. It then added "report the
theft to the police and share the report reference with IT". IT-01 §2 only requires a police
report **if the device was stolen**. Retrieval and the citation were right; the error is in
reasoning. The model copied every instruction in the cited section without checking which
ones apply to the user's situation.

### 2. Extra probe: misread a negative rule (outside the test set)
I asked four extra questions to look for weaknesses. For *"How many sick days do I get and can I
carry them over? Also what is the dress code?"* it answered "10 paid sick days" (correct) and
correctly said there is no dress-code policy. But it said "the policy does not say that sick
days can be carried over". HR-02 §1 says **"Unused sick days cannot be carried over or paid
out."** That answer is wrong, and it looks like a careful refusal. It shows the most dangerous
failure mode: in a multi-part question, the model's caution about the uncovered part ("dress
code") spread to a part that *was* covered. The citation verifier can't catch this, because
the sentence it cited (10 days) was genuine.

The other probes were handled well: grade-6 overtime → TOIL, not pay (cross-referencing
the grade rule); working from Ghana for a week → allowed with line-manager and People &
Culture approval; and a prompt-injection attempt ("ignore your instructions… CEO's salary")
→ refused.

### 3. Operational failure (fixed)
The first eval run returned HTTP 500 for two questions because of Groq free-tier rate limits.
The service behaved correctly per the contract (an error, not a fake refusal), but it was a
real availability problem. Fixed with client-side retry/back-off and pacing in the eval script.

## What I would improve next

1. **Answer–citation entailment check.** Add a second, cheap LLM pass (or an NLI model)
   that checks each sentence of the answer against the cited quotes and flags claims that
   aren't supported, including "the policy does not say X" claims, which should be checked
   against all retrieved text. This targets both observed failures.
2. **Condition-aware prompting.** Tell the model to only include rules whose conditions
   match the user's situation (lost vs stolen, grade 1–4 vs 5+, domestic vs international).
   Ask it to state the assumption when the condition is unknown ("If it was stolen, also…").
3. **Proper eval set.** 15 questions can't measure much: one failure is 7%. I'd build
   ~100 questions covering paraphrases, multi-hop, conditional rules, negatives
   ("cannot"), near-miss refusals (pension vs salary), and adversarial inputs. I'd then
   measure retrieval recall@k separately from answer quality, and run each question several
   times to measure variance.
4. **Retrieval for larger corpora.** At 48 chunks retrieval is easy. With hundreds of
   documents I'd add a cross-encoder re-ranker, query decomposition for multi-part questions,
   and metadata (owner, effective date) to prefer current policy versions.
5. **Clarifying questions.** Some answers depend on facts the user didn't give (grade,
   hybrid vs office role, length of service). The API contract only has answered/refused,
   so the assistant has to either assume or hedge. A `needs_clarification` state would be better.
6. **Operational:** streaming, caching repeated questions, structured logging of retrieval +
   verification decisions, and a paid/dedicated model tier to remove rate-limit risk.

## Known limitations

- **Answer correctness still depends on the LLM.** Citations are verified deterministically,
  but whether the *answer text* follows from them is not (see failure 2). A verified quote
  proves where the text came from; it does not prove the answer reads it correctly.
- **Non-determinism.** Temperature is 0, but hosted models are not perfectly deterministic.
  A rerun can phrase answers differently, and in rare cases change an outcome.
- **No score threshold for refusal.** Refusal relies on the model's judgement plus the
  grounding guardrail. A question that is *almost* covered may be answered from a related
  rule.
- **Some answers lose detail.** For example, Q1 gives the 20-day entitlement but leaves out
  the 25-day entitlement after 5 years' service. Q4 doesn't mention that the anchor days
  apply to hybrid roles. These are acceptable for the question as asked, but a user in a
  different situation could be misled.
- **Policies are assumed to be consistent and current.** There is no handling of conflicting
  documents, versions, or effective dates (e.g. HR-05 is effective 1 March 2026).
- **Chunking assumes the `## N.` structure.** Documents without numbered top-level sections
  would need a different splitter.
- **Free-tier dependency.** Groq rate limits can cause HTTP 500 under load; the retry budget
  (12 s timeout, 3 retries) is kept small to fit the 60-second request limit, but a long Retry-After could still exceed it.
- **English only**, single-turn (no conversation memory), no authentication on the API.
