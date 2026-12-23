# exercise-01 — Multi-Team Recsys Roadmap Authoring — Reference Solution

## 1. Solution overview

A staff-scope recsys roadmap is a **planning artefact**, not a
wish list. It names, for a horizon (typically two to four
quarters), what each team will finish, in what order, with what
metric target, and what it will *not* do. The goal is to make
the plan **re-readable** six months later — a colleague who was
on leave should be able to open the roadmap and see (a) the bets
that are live, (b) the dependencies between them, and (c) the
decision rules that would retire or reshape a bet.

A staff engineer's roadmap is distinct from a product roadmap in
three ways:

- It is **portfolio-wide** across retrieval, ranking, serving,
  evaluation, responsible-AI, and MLOps — not one surface at a
  time.
- It encodes the **engineering substrate**: the platform
  investments (feature store health, ANN index tiering, CI for
  model training) that are not product features but without
  which product bets stall.
- It includes **explicit cuts**. A roadmap without named cuts is
  a wish list; the harder craft is deciding what gets deferred.

A reference-quality submission produces, for the fictional
org described in the exercise (or for a realistic analogue):

1. A one-page **portfolio summary** — the bets per quarter per
   team, each with a single-line owner and metric target.
2. A **dependency graph** between bets, with critical-path
   annotations.
3. A **metric-and-target table** that names, per bet, the
   north-star metric, the guardrails, and the online test design
   that would verify the target (linked back to
   mod-110 evaluation and mod-111 serving/MLOps).
4. A **cut list** — the bets considered and dropped, with the
   reason.
5. A **decision cadence**: when each bet is re-evaluated and
   by whom.

Related solutions:

- [mod-110 exercise-01 — holdout holdback A/B design](../../mod-110-evaluation-and-online-experimentation/exercise-01-holdout-holdback-plus-ab-design-matrix/SOLUTION.md)
  — the experimentation design the roadmap must plan around.
- [mod-111 exercise-05 — continuous training and backfill-safe deploy](../../mod-111-serving-mlops-and-continuous-training/exercise-05-continuous-training-and-backfill-safe-deploy-recipe/SOLUTION.md)
  — the platform cadence that constrains how many model bets a
  team can land per quarter.
- [exercise-02 — build-vs-adopt defence](../exercise-02-build-vs-adopt-defence-for-the-stack/SOLUTION.md)
  — each platform bet on the roadmap is also a build-vs-adopt
  decision.
- [exercise-05 — portfolio risk register](../exercise-05-portfolio-recsys-risk-register-authoring/SOLUTION.md)
  — the companion artefact that tracks what could *break* the
  roadmap.

## 2. Worked implementation

### 2.1 Scenario (used throughout the worked example)

The example org has four recsys teams:

- **Retrieval** — candidate generation, ANN index, feature-store
  retrieval reads (owns mod-104 and mod-106 territory).
- **Ranking** — the deep ranker and multitask objective
  (mod-105), the counterfactual evaluation (mod-107), bandits /
  exploration (mod-108).
- **Serving / MLOps** — low-latency serving, training pipeline,
  deploy gates (mod-111).
- **Responsible AI** — fairness, diversity, transparency
  obligations (mod-112), plus cross-functional support for
  regulatory artefacts.

The planning horizon is **four quarters** (2027-Q1 through
2027-Q4). Headcount is held flat. The CEO's top ask is "improve
long-session engagement without regressing creator diversity or
violating the ongoing DSA Article 38 obligation".

### 2.2 Portfolio summary (one page)

| Quarter | Retrieval | Ranking | Serving / MLOps | Responsible AI |
|---|---|---|---|---|
| **2027-Q1** | Session-aware two-tower retriever (R1) — target +3 % retrieval recall@200 | Multitask ranker v2 (M1) — +1.5 % long-session engagement, guardrail: diversity metric flat | Offline-feature parity CI for the feature store (S1) — ≤0.5 % feature-value drift on gold set | Non-profiling serving path tested end-to-end (A1) — DSA Art 38 obligation evidenced |
| **2027-Q2** | SASRec session encoder GA (R2) — depends on R1; +2 % recall@200 further | Cross-network transfer ranker (M2) — +1 % engagement vs M1, +0 % on diversity guardrail | Backfill-safe deploy gate (S2) — zero silent regressions on hot features | Calibrated recommendations rollout (A2) — rating-distribution ratio ≤1.05 (Steck 2018) |
| **2027-Q3** | Multi-interest retriever (R3) — +2 % recall@200 on long-tail slice | LTR counterfactual eval harness (M3) — unbiased offline eval in CI | Vespa / FAISS sharded ANN GA (S3) — p99 ≤35 ms at 1 kQPS per shard | Exposure-fairness dashboard (A3) — Singh-Joachims and Diaz expected-exposure in prod |
| **2027-Q4** | Cross-domain retrieval probe (R4) — exploratory, kill-criterion: no +1 % recall by end-Q4 | Bandit exploration policy GA (M4) — depends on M3 | Continuous-training + online model-replacement safety (S4) — supports M4 | DSA / AI Act obligation-to-artefact map review (A4) — annual |

Each cell holds **one** bet per team per quarter. If the team
has one in flight that spans two quarters, the cell names the
part that lands that quarter. "Keep the lights on" work
(oncall, small experiments, BAU platform bugs) is explicitly
excluded from the cells and carried as an assumed 30-40 % tax on
the quarter's capacity; the cell represents the capital work.

### 2.3 Dependency graph

A planning-level dependency graph is sparse by design. Drawing
each arrow forces the planner to name the actual coupling, not
the handwave.

```
R1 ──► R2 ──► R3
                │
                └─► M4 (bandit over retrieved multi-interest slate)
R1 ──► M1 (M1 reads the new retrieved slate)
M1 ──► M2 ──► M4
S1 ──► M1 (M1 ships only once feature-value parity CI is live)
S2 ──► M2 (M2 depends on backfill-safe deploy)
S3 ──► R2 (R2 needs sharded ANN headroom)
S4 ──► M4
A1 ──► (all) — Article 38 blocker; non-profiling path must exist before
                any new ranker goes to production.
A2 ──► M1    — Calibrated reranker is a guardrail for M1.
A3 ──► (M1, M2, M4) — Exposure-fairness dashboard reads each new ranker.
```

Critical path: `S1 → M1 → M2 → M3 → M4`. If **S1 slips, every
ranker slips**; this is the single most important call to flag
to leadership because it is the least glamorous row on the
roadmap.

### 2.4 Metric-and-target table

Each bet maps to one primary metric, one or two guardrails, and
an online test design. The eval and guardrail choices link
back to the specific lessons:

| Bet | Primary metric | Guardrails | Online design |
|---|---|---|---|
| R1 | Recall@200 on canary eval slice (mod-104, mod-106) | Latency p95 ≤ serving budget; serving cost ≤ +5 % | Interleaving (mod-110 exercise-02) on 5 % of traffic for 2 weeks |
| M1 | Long-session engagement | Creator-diversity gini (mod-112); ratio-of-rating-distributions ≤1.05 (calibrated recs, mod-112); 7-day retention flat or up | A/B holdout 10 % with 2-week minimum (mod-110 exercise-01) |
| M2 | Long-session engagement vs M1 | Same as M1 + transfer-source fairness slice | A/B holdout; interleaving as pre-check |
| M3 | Agreement with online ranker on policy-matched subset | Offline runtime ≤30 min per training batch | — (offline only; validates M4) |
| M4 | Long-session engagement vs M2 | Exploration cost ≤2 % of top-slot CTR; (mod-108) regret bounded | Bandit online eval harness; staged rollout |
| S1 | Feature-value drift ≤0.5 % on gold set | None — it is a guardrail itself | — (always-on CI) |
| S2 | Zero silent regressions on hot features | Deploy-gate false-positive rate ≤1 / quarter | Drill: force a known bad deploy and verify the gate catches it |
| S3 | ANN serving p99 ≤35 ms at 1 kQPS per shard | Index-build time ≤4 h | Load test + shadow traffic |
| S4 | Continuous-training deploy MTTR ≤30 min on a training-bug rollback | Model-replacement latency ≤2 min; parity CI green | Scripted rollback drill per quarter |
| A1 | Article 38 non-profiling path: 0 profiling features served on toggled requests | Preference persisted across sessions | Compliance test; evidence log |
| A2 | Ratio-of-rating-distributions ≤1.05 across top-N (Steck 2018) | +0 % engagement regression vs baseline M1 | A/B holdout with calibrated reranker on |
| A3 | Exposure-fairness dashboards green: no group with exposure<80 % of relevance-proportional (Singh-Joachims) | Dashboard freshness ≤24 h | Weekly review; quarterly reporting |
| A4 | Obligation-to-artefact map updated; 0 absent rows | Legal and Policy sign-off | Annual audit |

### 2.5 Cut list (what did not make the roadmap)

A cut list is the counterpart of the plan. It records the ideas
considered and explicitly rejected, so that the question "why
didn't we do X?" has an answer three months later.

| Cut bet | Why cut | Who proposed | Re-consider trigger |
|---|---|---|---|
| Full LLM-as-ranker rollout | Cost, latency, and evaluation maturity; keep scoped to a retrieval-augmented narrative surface (mod-109) | Ranking team | Cost per 1 k eval decisions ≤$X and online eval protocol validated |
| Graph-based cold-start model | Not yet differentiated from existing content-embedding cold start; no measurable funnel loss attributable to cold start | RecSys research guild | Cold-start funnel loss > 2 % on a measurable segment |
| In-house vector DB | No evidence the adopted system (Vespa / FAISS) is blocking; see [exercise-02](../exercise-02-build-vs-adopt-defence-for-the-stack/SOLUTION.md) | Platform | Adopted system misses a hard requirement for two consecutive quarters |
| Reinforcement-learning session policy | M4 bandit is the first RL-adjacent bet; a full RL policy requires an RL-evaluation harness not yet staffed | Ranking | Bandit M4 lands and a replay buffer plus off-policy evaluator exist |
| Rebuild of the feature store from scratch | Incremental investment in S1/S2 dominates on expected value | MLOps | S1/S2 fails to land twice |

### 2.6 Decision cadence

- **Weekly.** Teams report cell status (green / yellow / red)
  to the engineering leads' sync. The roadmap document carries
  the same status markers so every reader sees the state.
- **Monthly.** Staff sync on cross-team dependencies and
  critical-path risk. Re-evaluate any yellow or red cell.
- **End of quarter.** Retrospective + replan. Each bet either
  **ships**, **slips** (and is reassigned to the next quarter
  with an updated reason), or **is cut** (into the cut list).
- **End of H1 and end of year.** Full re-scoping of the next
  horizon; carry forward the metric targets that still apply.

### 2.7 Decision rationale (the "why" of each cell)

The grading criterion that most often separates a strong
roadmap from a weak one is whether the author can articulate
*why* a given bet is in a given cell. The rationale lives in a
short paragraph per bet; three samples:

- **S1 in Q1, not Q3.** S1 is on the critical path for every
  ranker; delaying it defers every downstream bet. The visible
  product cost is zero in Q1, but the planning cost of landing
  it later is "every M-bet slips by one quarter".
- **R2 after R1, not in parallel.** R1 defines the embedding
  space the SASRec session encoder reuses; running the two in
  parallel doubles the integration risk and gives up the natural
  shared evaluation harness.
- **A1 before M1.** DSA Article 38 forbids rolling out a new
  personalising ranker without the non-profiling option (for a
  VLOP service). Putting A1 before M1 is a *compliance
  constraint*, not an engineering preference. Call that out
  explicitly in the planning document so that the reader does
  not treat A1 as swap-friendly scheduling.

## 3. Validation steps

1. **One deliverable per cell.** Scan the portfolio: every
   (team × quarter) cell names exactly one deliverable. If a
   cell contains "A, B, and polish on C" the planner is punting
   the prioritisation; split or cut.
2. **Every bet has a metric and a measurement path.** A bet
   whose "metric" is "qualitative improvement" is unchecked. The
   metric table must point to the lesson or runbook that defines
   the measurement.
3. **Every dependency has an arrow.** Un-drawn dependencies
   show up as missed deadlines. If R2 depends on R1 and the
   graph does not say so, the plan is overcommitting.
4. **Critical path is named.** A roadmap with no stated critical
   path is making the reader guess.
5. **Cut list exists and is non-empty.** A roadmap with no cuts
   is either omitting the cuts or trying to do everything. A
   realistic cut list has at least three entries.
6. **Guardrails cover the responsibility obligations.** Every
   ranker bet has a fairness / diversity / calibrated-rec
   guardrail; if not, the responsible-AI team's reviewer should
   bounce the bet.
7. **Capacity is credible.** Multiply (team × quarter) cells by
   the BAU tax and by the typical slip rate (30-40 %); if the
   remaining capacity does not match the expected cost of the
   named bets, the plan over-commits.
8. **Compliance constraints are explicit.** Items that are
   there because a regulator requires them are *labelled* as
   such — a reader unfamiliar with the regulation should know
   why the row cannot be reshuffled.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| One-page portfolio summary | Absent | Narrative paragraph | Team × quarter table, one bet per cell |
| Dependency graph | Absent | Prose only | Explicit arrows + named critical path |
| Metric and online-test design per bet | Missing for most | Primary metric only | Primary + guardrails + online design |
| Platform / substrate bets present | Absent | Named without a metric | Named, metered, and on the critical path |
| Responsible-AI / compliance row | Absent | Prose promise | Separate team or pillar with targets |
| Cut list | Absent | Light | Named + proposer + re-consider trigger |
| Decision cadence | Absent | Monthly only | Weekly + monthly + quarterly, with owners |
| Capacity credibility | Over-committed | Approximate | Explicit BAU tax and slip factor |
| Compliance constraints labelled | Not labelled | Noted in prose | Explicit `[compliance]` tag on the row |
| Rationale per bet | Missing | For a few | For every bet, one paragraph |

A reference-quality roadmap scores **≥ 14/20** with no zero rows.

## 5. Common mistakes

- **Treating the roadmap as a feature list.** A product manager
  can write a feature list; the staff engineer's deliverable is
  the *ordering, substrate work, and cuts*. If the roadmap looks
  like a backlog, it is not a roadmap.
- **One cell per team but three bets in the description.** The
  reader skims cells; three bets in a cell silently de-prioritises
  the later two.
- **Omitting the Serving / MLOps bets because they are
  invisible.** The serving/MLOps critical path is the single
  biggest cause of ranker slippage; a plan that does not fund it
  is a plan that will slip.
- **Fairness / responsible-AI as a side-bar.** If the compliance
  and fairness rows live in a footer, they get cut first under
  pressure. Put them on the main grid with targets.
- **No cut list.** The cut list is the artefact that makes the
  roadmap *credible*. Everyone has the ideas on the cut list —
  what makes the plan honest is naming them.
- **Dependencies drawn one-directional when they are mutual.**
  R1 and M1 often iterate together; if that is the case, say so
  and plan the integration points, do not draw a one-way arrow
  and hope.
- **No decision cadence.** "We'll revisit at the end of the
  quarter" is the cadence that defers all the hard calls. A
  monthly re-evaluation is the minimum.
- **Dropping the "why" for each bet.** Six months later, the
  staff engineer reading the roadmap will not remember the
  reasoning; neither will leadership. Writing the rationale is
  the single most durable thing in the document.

## 6. References

- **Will Larson — *An Elegant Puzzle: Systems of Engineering
  Management*.** The engineering-portfolio framing used
  throughout: metrics, compounding leverage, and the staff
  engineer's role in producing clarity.
- **Will Larson — *Staff Engineer: Leadership Beyond the
  Management Track*.** Case studies of staff-scope planning
  documents and the "roadmap is one page" discipline.
- **Camille Fournier — *The Manager's Path*.** The engineering-
  manager counterpart; staff engineers plan against the EM's
  capacity and promotion ladders, so the framing is a
  prerequisite for roadmap credibility.
- **NIST AI Risk Management Framework.** The Govern / Map /
  Measure / Manage cycle is a direct substrate for the "every
  bet has a metric + guardrail + cadence" discipline.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10.** The baseline
  security guardrail every ranker bet in the roadmap inherits
  (ML01-ML10).
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** The adversarial-ML taxonomy used by the
  Responsible-AI row's risk work; cross-check against the
  roadmap's compliance / security bets. <https://atlas.mitre.org/>
- **Google SRE Workbook — Chapter 11: Managing Load.** The
  "capacity-and-headroom" framing informs the critical-path
  reading of the Serving / MLOps row. <https://sre.google/workbook/managing-load/>
- [mod-110 exercise-01 — A/B design matrix](../../mod-110-evaluation-and-online-experimentation/exercise-01-holdout-holdback-plus-ab-design-matrix/SOLUTION.md)
  — the online-eval harness every ranker cell depends on.
- [mod-111 exercise-05 — continuous training deploy](../../mod-111-serving-mlops-and-continuous-training/exercise-05-continuous-training-and-backfill-safe-deploy-recipe/SOLUTION.md)
  — the deploy discipline the S-row funds.
- [mod-112 exercise-06 — DSA / AI Act obligation map](../../mod-112-fairness-diversity-and-responsible-recsys/exercise-06-dsa-and-eu-ai-act-recsys-obligation-to-engineering-artifact-map/SOLUTION.md)
  — the regulatory substrate behind the A-row of this roadmap.
