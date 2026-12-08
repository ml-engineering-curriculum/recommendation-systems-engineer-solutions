# exercise-01 — Recsys Level 40 Scope and Deferral Contract — Reference Solution

## 1. Solution overview

This exercise asks the learner to write a **scope and deferral contract** for a
Recommendation Systems Engineer operating at **Level 40 (Staff altitude)**. The
artifact is a short written contract that makes two things unambiguous for the
next six to twelve months:

1. **What this role owns** — the decisions, artifacts, and operational
   obligations the Staff Recsys Engineer is personally accountable for.
2. **What this role defers** — the decisions and artifacts that belong to a
   named peer (data engineering, platform, product, applied science, MLOps,
   privacy/legal, trust & safety), including the *trigger condition* that moves
   a question from "mine" to "theirs".

A good deferral contract is not a job description. It is a working agreement
that reduces staff-altitude churn: fewer dropped decisions at the seams, fewer
re-litigated ownership arguments, and a clear escalation path when the owner is
unavailable.

A reference-quality submission is a 1–2 page document containing: (a) a scope
table, (b) a deferral table with trigger conditions and named peers, (c) a
short rationale paragraph, and (d) an explicit review cadence.

## 2. Implementation

The example below is written for a hypothetical **"Discovery Feed" surface** at
a mid-sized consumer product. Treat any names, surface, or org shape as
illustrative local context — the structure is the transferable part.

### 2.1 Scope table — what the Staff Recsys Engineer owns

| Area | Specific artifact / decision | Why this role, not a peer |
|---|---|---|
| Multi-stage architecture | Retrieval → ranking → re-ranking topology for Discovery Feed, including the stage budget (latency, QPS, cost) | Only this role sees the full objective, the candidate funnel, and the ranking stack end-to-end. |
| Model objectives | Choice of ranking label(s), loss, and multi-task weighting for Discovery Feed | Translating product intent into an optimisable objective is the core staff recsys craft. |
| Offline evaluation protocol | Train/validation/test split policy, slice definitions, and the offline → online confidence mapping | Protocol errors invalidate every experiment downstream; this must sit with the model owner. |
| Online experiment design | Hypothesis, metric selection (paired with ex-04), MDE, holdout policy, and stopping rules for Discovery Feed launches | Experimentation is the decision instrument for the ranking stack. |
| Model risk posture | Mapping Discovery Feed's model to a risk tier aligned with NIST AI RMF `MAP` and `MEASURE` functions, including the "what can break" register | AI RMF explicitly places accountability for model risk on the system owner, not a central function. See [NIST AI RMF](https://www.nist.gov/itl/ai-risk-management-framework). |
| Known adversarial threats | A register of in-scope threats from the OWASP ML Top 10 and MITRE ATLAS tactics, with mitigations and residual-risk notes | The person closest to the model is the only one who can meaningfully triage ML-specific threats. |
| Peer review gate | Final technical sign-off on ranking and retrieval changes that ship to Discovery Feed | Staff altitude authority is what the role is being paid for. |

### 2.2 Deferral table — what this role explicitly does *not* own

| Area | Named owner (peer role) | Trigger that moves it back to Recsys | Escalation if owner is absent |
|---|---|---|---|
| Feature store schema, SLAs, and online/offline parity instrumentation | Data / Feature Platform Eng | A parity break that *only* manifests for Discovery Feed's features | Director of Data Platform |
| Candidate index build infrastructure (ANN serving tier, index refresh pipeline) | Search / Retrieval Infra Eng | A recall regression that reproduces offline on the same embeddings | Infra lead for that service |
| Base model training infra (GPU cluster, orchestrator, checkpoint store) | ML Platform Eng | A failure that is specific to this model's shape, not the platform | ML Platform lead |
| Product goals, surface entry points, UX treatments | Product Manager for Discovery | A product metric that moves because of a *modelling* change | Product Director |
| Causal and offline-policy evaluation methodology beyond standard IPS/DR | Applied Science / Research | A methodology question that blocks a specific launch | Head of Applied Science |
| User-facing policy decisions (what content is eligible, age gating) | Trust & Safety / Policy | A ranking-side implementation of a policy rule | T&S on-call |
| Privacy review, data retention, consent surface | Privacy / Legal | A feature that requires new user-level data not already approved | Privacy counsel |
| Incident response for production outages of the serving tier | SRE / On-call for ranking service | A regression traced to *this* model version | SRE manager |

### 2.3 Deferral rationale (what to actually write in the contract)

The rationale paragraph should name three things explicitly:

1. **Why the split exists.** At Level 40, the failure mode is not "cannot do
   the work" — it is "does all the work and owns nothing clearly". The
   contract trades personal breadth for institutional clarity.
2. **How the trigger conditions work.** Deferral is not abdication. Each
   deferred area has a *trigger* that pulls the question back into Recsys scope
   when the evidence points at the model rather than the shared platform. The
   trigger must be falsifiable (e.g., "reproduces on the same embeddings") so
   that ping-pong between teams is bounded.
3. **What review cadence keeps the contract honest.** Suggested cadence: a
   quarterly review of the deferral table with each named peer. Any trigger
   that fired more than twice without resolution is a sign the boundary is
   wrong and needs to move.

### 2.4 Suggested contract shell (fill in locally)

```markdown
# Recsys — Discovery Feed — Staff Scope and Deferral Contract
Owner: <name>  ·  Effective: <date>  ·  Review cadence: quarterly

## 1. Scope (I own)
- <scope row 1 — artifact, decision right, success signal>
- ...

## 2. Deferral (peer owns; trigger returns it to me)
- Area: <area>
  Owner: <peer role / name>
  Trigger back to Recsys: <falsifiable condition>
  Escalation: <named backup>

## 3. Rationale
<3–6 sentences: why this split, what it trades off, what it protects.>

## 4. Review cadence and exit conditions
<When this contract gets rewritten and who signs off.>
```

## 3. Validation steps

A learner can self-check their contract against this sequence:

1. **Scope rows pass the "artifact or decision" test.** Every scope row must
   name either a concrete artifact (a document, a dashboard, a pipeline) or a
   decision right (what ships, what label is used, what gets escalated). "Is
   responsible for retrieval quality" fails this test; "owns the retrieval
   objective and recall@K target per quarter" passes.
2. **Every deferral row has a named owner and a trigger.** "Platform team"
   is not a named owner; "ML Platform Eng, lead on-call" is. The trigger
   condition must be observable (a metric, a repro, a log signature), not a
   feeling.
3. **The scope table and the handoff contract in [exercise-03](../exercise-03-cross-peer-handoff-contract-authoring/SOLUTION.md) are consistent.** If this contract
   says "Feature Platform owns feature-store parity", then the handoff contract
   must list the parity SLA as inbound-from that team, not inbound-from Recsys.
4. **The metric contract in [exercise-04](../exercise-04-business-metric-contract-and-north-star-selection/SOLUTION.md) matches the objective row here.** The ranking
   objective in this document must be derivable from the north-star metric;
   otherwise the model will be optimised for a metric that the business does
   not credit.
5. **Risk rows map to real frameworks.** The risk-posture row must cite
   either the NIST AI RMF functions (`GOVERN`, `MAP`, `MEASURE`, `MANAGE`) or
   OWASP ML Top 10 / MITRE ATLAS entries — not generic phrases like "we care
   about safety".

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Scope rows name artifacts or decision rights | No scope table | Mixed artifacts and vague verbs | Every row is an artifact or a decision right |
| Deferrals name an *individual* peer role | Generic "platform" | Team-level but no role | Named role + escalation backup |
| Trigger conditions are falsifiable | No triggers | Triggers are opinions ("if it gets bad") | Triggers are observable (metric, repro, signature) |
| Risk posture cites a public framework | No framework | Mentions framework by name only | Maps rows to specific functions in NIST AI RMF, OWASP ML Top 10, or MITRE ATLAS |
| Review cadence and sunset condition stated | No cadence | Cadence named, no sunset condition | Cadence + explicit condition that voids the contract |
| Consistency with ex-03 and ex-04 | Contradicts peer exercises | One contradiction | Internally consistent |

A reference-quality submission scores **≥10/12** with no zero rows.

## 5. Common mistakes

- **Writing a job description, not a contract.** "Owns ranking quality" is a
  job description. The contract must say *which artifact, by when, reviewed by
  whom*.
- **Deferring without a trigger.** If the deferral never comes back to Recsys,
  the model owner will silently inherit platform bugs. Every deferral needs an
  observable return trigger.
- **Confusing scope with authority.** The Staff role may not have hiring
  authority over the platform team, but still needs *decision authority* on
  what the model does. Separate the two.
- **Omitting risk rows.** AI RMF-aligned organisations expect every ML system
  owner to maintain a risk register ([NIST AI RMF](https://www.nist.gov/itl/ai-risk-management-framework)). A scope contract that
  silently defers all risk work to a central function is incomplete.
- **Static document.** The contract has no value if it is not reviewed on a
  cadence; the review is the forcing function that keeps it true.

## 6. References

- **NIST AI Risk Management Framework (AI RMF 1.0)** — the `GOVERN`, `MAP`,
  `MEASURE`, `MANAGE` functions provide the vocabulary this exercise uses for
  owner-level model risk accountability. <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10** — informs the "known adversarial
  threats" scope row. <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — adversary tactics and techniques against ML systems; used
  as the threat-register vocabulary in the risk scope row. <https://atlas.mitre.org/>
