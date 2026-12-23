# exercise-02 — Build-vs-Adopt Defence for the Stack — Reference Solution

## 1. Solution overview

Every non-trivial component of a recsys stack — the feature
store, the ANN index, the training framework, the serving
runtime, the experimentation platform — is a **build-or-adopt**
decision. "Build" means own the code and the operational burden;
"adopt" means depend on an external project (open source,
cloud-managed, or vendor) and absorb its roadmap.

A staff engineer's deliverable is a **defensible decision per
component** — not a preference. Defensible means a future
reader can replay the trade-off and either agree or produce a
new fact that changes the answer. The decision is reversible,
so the artefact's purpose is to make the reversal explicit: what
would have to change for us to flip?

A reference-quality submission produces, for each component in
scope:

1. A **requirements table** that names the hard requirements
   (must-haves) and soft requirements (nice-to-haves). Everything
   else is a preference.
2. An **options shortlist** — typically three options: a leading
   open-source project, a cloud-managed offering, and the
   in-house build.
3. A **scored comparison** against the requirements, with
   evidence for each cell.
4. A **total-cost-of-ownership (TCO) model** over a 3-year
   horizon, including engineering staffing, oncall, migration
   cost, and lock-in / egress risk.
5. A **recommendation** with a **flip-trigger**: the observable
   fact that, if it changed, would invert the recommendation.

This exercise walks through the decision for four canonical
recsys components and produces the template every subsequent
component review will reuse.

Related solutions:

- [exercise-01 — multi-team roadmap](../exercise-01-multi-team-recsys-roadmap-authoring/SOLUTION.md)
  — each platform bet on the roadmap funds or executes one of
  these decisions.
- [exercise-05 — portfolio risk register](../exercise-05-portfolio-recsys-risk-register-authoring/SOLUTION.md)
  — the adopted systems become **third-party risks** on the
  register.
- [mod-104 exercise — ANN retrieval](../../mod-104-candidate-generation-and-ann-retrieval/README.md)
  — the ANN component whose build-vs-adopt is the worked example
  in §2.3.
- [mod-111 exercise — serving and MLOps](../../mod-111-serving-mlops-and-continuous-training/README.md)
  — the serving runtime decision in §2.4.

## 2. Worked implementation

### 2.1 Decision template (applies to every component)

A build-vs-adopt decision follows a fixed structure. The
template is itself the first deliverable — a team that
disagrees about the template will disagree about every
decision.

**Step 1 — Requirements.** Split into hard and soft.

- **Hard requirements** are deal-breakers. A candidate option
  that fails a hard requirement is out; it does not get scored.
- **Soft requirements** are weighted preferences; they
  differentiate candidates that all satisfy the hard ones.

**Step 2 — Options shortlist.** At least three: one leading
OSS, one managed service, and the in-house build. The in-house
build is always on the list; if it is not, the "adopt"
recommendation is unfalsifiable.

**Step 3 — Scored comparison.** Each option is scored per soft
requirement with **evidence** — a benchmark, a reference
deployment of comparable scale, a doc link. "We think it's
faster" is not evidence; a load test is.

**Step 4 — TCO model.** Three-year horizon. Include:

- One-time: migration cost (engineer-months), training cost.
- Recurring: licence / cloud spend, ops burden
  (engineer-months / quarter), security / compliance
  maintenance, upgrade treadmill.
- Risk-adjusted: lock-in / egress cost, provider failure mode.

**Step 5 — Recommendation + flip-trigger.** State the pick and
the single observable fact that would invert it ("if OSS adds X
by date Y, we switch").

### 2.2 Worked decision #1 — Feature store (adopt Feast vs build in-house)

**Hard requirements.**

- Point-in-time correct joins across offline training and online
  serving (training/serving parity — see mod-103).
- Sub-10 ms online p99 feature read for the serving surfaces on
  the roadmap.
- Support for ≥1 B entity rows and ≥1000 feature views by end of
  the planning horizon.
- Runs on the org's existing cloud (no new provider dependency).

**Soft requirements and weights.**

| Requirement | Weight |
|---|---|
| Streaming / near-real-time features | 0.20 |
| Native integration with the experimentation platform | 0.15 |
| Backfill performance | 0.15 |
| Materialisation observability and drift alerts | 0.15 |
| Engineering-hours-per-quarter to maintain | 0.15 |
| Community momentum (issues closed, releases / year) | 0.10 |
| Multi-language SDK (Python + Go for serving) | 0.10 |

**Options shortlist.**

- **A. Adopt Feast** (open source).
- **B. Adopt a managed feature-store** (vendor or cloud-provider offering).
- **C. Build in-house** on top of the existing warehouse and
  a key-value store.

**Scored comparison (illustrative, scored 1-5 against evidence).**

| Requirement | A. Feast | B. Managed | C. In-house |
|---|---|---|---|
| Streaming / near-real-time | 3 (requires push-source stack) | 4 (built-in) | 5 (tuned to our pipeline) |
| Experimentation integration | 2 (bespoke adapter) | 3 | 5 (native) |
| Backfill performance | 3 | 3 | 4 |
| Observability | 2 (bring-your-own metrics) | 4 | 4 (if we invest) |
| Eng-hours / quarter | 4 (moderate) | 5 (low) | 2 (high) |
| Community momentum | 5 | 4 | 1 |
| Multi-language SDK | 4 | 3 | 3 |
| **Weighted total** | **3.15** | **3.70** | **3.55** |

**Three-year TCO (illustrative numbers).**

- A. Feast: $0 licence; ~1.5 engineer-FTE to operate and extend.
  Migration cost: ~2 engineer-quarters.
- B. Managed: $X / year licence (varies with usage); ~0.5
  engineer-FTE for integration. Migration cost: ~1
  engineer-quarter; egress cost high.
- C. In-house: $0 licence; ~3 engineer-FTE to build and operate;
  diverts the team from the ranker roadmap.

**Recommendation.** Adopt Feast (option A) with an in-house
experimentation adapter. Managed (B) scores marginally higher on
the soft-requirement total, but TCO plus egress / lock-in cost
pushes the decision to A.

**Flip-trigger.** If Feast releases drop below two per year, or
if a credible managed offering reaches feature parity on
point-in-time correctness and streaming while publishing an
egress-friendly export spec, revisit. If **in-house** becomes
the pick: a specific feature we cannot get in Feast must be on
the critical path of the roadmap for two consecutive quarters.

### 2.3 Worked decision #2 — ANN index serving (adopt Vespa / FAISS vs build)

**Hard requirements.**

- Recall@K ≥ 95 % vs brute force on the embedding-space benchmark
  at the required K and dataset size.
- p99 serving latency within the 50 ms surface budget allocated
  to retrieval (see mod-111 exercise-01).
- Horizontal sharding to ≥ 10× current index size.
- Integrity: deterministic build artefact, reproducible index
  builds from the same seed and corpus.

**Shortlist.**

- **A. Adopt Vespa** — mature search / serving platform, native
  ANN; large reference deployments.
- **B. Adopt FAISS behind a thin serving layer** — library
  rather than a server; the serving layer is the thing we own.
- **C. Build in-house** on top of HNSW / IVF-PQ libraries plus a
  custom serving loop.

**Scored comparison.**

| Requirement | Vespa | FAISS + layer | In-house |
|---|---|---|---|
| Out-of-the-box sharding | 5 | 2 | 1 |
| ANN algorithm flexibility | 4 (several built-in) | 5 (any FAISS-supported) | 5 |
| Operational maturity | 5 | 3 | 1 |
| Integration with our existing serving infra | 3 | 4 | 5 |
| Resource efficiency at our load | 4 | 4 | 4 (if tuned) |
| Reproducible index-build | 5 | 4 | varies |
| Eng-hours / quarter | 4 | 3 | 1 |

**Recommendation.** Adopt **Vespa** for the primary ANN surface
and keep FAISS as the batch-only retrieval option for large
offline evaluations where Vespa's online tuning is overkill.
Rejected in-house build.

**Flip-trigger.** If Vespa's ANN-vector roadmap diverges from the
required interfaces (e.g. no longer supports the required metric
or vector dtype) for two consecutive releases, or if a measured
cost-per-QPS at scale exceeds 1.5× a credible alternative, revisit.

### 2.4 Worked decision #3 — Model serving runtime (adopt Triton vs build)

**Hard requirements.**

- Multi-framework (PyTorch / TorchScript + ONNX minimum).
- Dynamic batching for a ≥50 ms p99 surface at the required QPS
  (see mod-111 exercise-04).
- GPU and CPU both supported on the same server abstraction.
- Model-replacement without surface downtime.

**Shortlist.**

- **A. Adopt NVIDIA Triton Inference Server.**
- **B. Adopt BentoML (or equivalent lighter runtime).**
- **C. Build in-house** PyTorch-only server.

**Recommendation.** Adopt Triton (A). The hard requirement on
multi-framework + GPU + CPU rules out most in-house builds; the
Triton control plane maps cleanly to the roadmap's continuous-
training work (mod-111 exercise-05). The in-house option would
cost the ranking team the equivalent of M2 for the horizon — a
cut the cut list already names.

**Flip-trigger.** If the ranking stack consolidates to a single
framework **and** a measurable Triton overhead cost exceeds
15 % of the serving budget for two quarters, revisit.

### 2.5 Worked decision #4 — Experimentation platform (build vs adopt)

**Hard requirements.**

- Interleaving and A/B modes (mod-110).
- Guardrail-and-primary-metric framework with automated
  sequential-test corrections.
- Integration with the feature store for per-arm assignment.
- Per-experiment audit log (needed for DSA / AI Act transparency —
  mod-112 exercise-06).

Most organisations end up on a bespoke in-house build here,
because the integration with the specific metric pipeline is
the differentiator. The reference recommendation for a large
org with a mature metrics warehouse is **build**, with the
following flip-trigger: if an adopted offering provides the
sequential-test corrections and publishes the metric-warehouse
integration we need, re-evaluate. For a smaller org, the
default is **adopt**.

### 2.6 Cross-decision patterns

- **The in-house build must always be on the shortlist.** Without
  it, "adopt" is unfalsifiable. The cost estimate for in-house is
  the yardstick for everything else.
- **Lock-in is a TCO line, not a value judgement.** The dollar
  cost of egress is estimable: engineer-weeks of migration times
  the probability of migration in the horizon. Put a number on
  it.
- **The adopted system's *roadmap* is a dependency.** A plan
  that assumes feature X ships in Vespa 9 is a plan that is
  blocked on Vespa 9. Name the feature and the release date.
- **Write the flip-trigger even when you pick "adopt".** The
  flip-trigger is the observable fact that would change the
  answer; it also doubles as a watch-list item for the risk
  register (see [exercise-05](../exercise-05-portfolio-recsys-risk-register-authoring/SOLUTION.md)).
- **Separate "we built this" from "we fork-maintain this".** A
  decision to adopt an OSS project that we patch heavily is a
  *de facto* build decision; price it as such.

## 3. Validation steps

1. **Every decision has three options.** If a component review
   has two options, one of them is probably the preferred
   outcome and the other a strawman. Require three — one OSS,
   one managed, one in-house — even if one option is obviously
   dominated.
2. **Hard requirements are falsifiable.** "Easy to operate" is
   not a hard requirement; "p99 ≤ 10 ms at X QPS, measured
   under our load" is.
3. **Evidence per scored cell.** A score of "4" with no citation
   is a guess. Point to a benchmark, a reference deployment, or
   a vendor-published doc.
4. **TCO over three years.** A one-year TCO under-counts
   migration amortisation; a five-year TCO over-forecasts
   stability. Three years matches the typical replacement
   horizon.
5. **In-house cost includes oncall and upgrade burden.** The
   build-side cost is where most reviews under-count; include the
   engineer-quarters for the first two years of operation.
6. **The flip-trigger is observable.** "If the OSS project
   becomes unfashionable" is not observable; "if release cadence
   drops below two per year" is.
7. **Decisions are dated.** A build-vs-adopt decision rots after
   two years. The document has a "last reviewed" date and a
   next-review trigger.
8. **The recommendation is signed.** By a role, at minimum (the
   staff engineer, the component owner); by a name is better.
9. **The company's existing infra is a hard requirement.** A
   "best" option that requires onboarding a new cloud provider
   must say so; the TCO must include the onboarding cost.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Hard-requirement list | Absent | Prose only | Named, falsifiable, measured |
| Soft-requirement list with weights | Absent | Named | Named + weights + justified |
| Shortlist of three options | ≤2 | 3 but one is a strawman | 3 credible, in-house included |
| Scored comparison with evidence | Un-sourced | Mixed | Every cell cites evidence |
| TCO model | Absent | Licence only | Licence + staffing + migration + lock-in |
| Recommendation | Absent or ambiguous | Picked but unexplained | Picked + reasoning |
| Flip-trigger | Absent | Vague | Observable, dated |
| Oncall / upgrade burden for in-house | Omitted | Named | Modeled |
| Cross-decision dependencies | Ignored | Noted | Mapped (shortlist items depend on each other) |
| Review cadence | Undated | Named | Dated + trigger for next review |

A reference-quality submission scores **≥ 14/20** with no zero rows.

## 5. Common mistakes

- **Framing "adopt" as the default and never pricing the
  in-house build.** The in-house cost is the yardstick; omit it
  and the decision is unfalsifiable.
- **Framing "build" as the default because the team enjoys it.**
  "Build" is a staffing commitment; price it in engineer-FTE
  for three years.
- **Soft requirements masquerading as hard requirements.** "Good
  documentation" is a soft requirement. Treating it as hard
  disqualifies otherwise-credible options.
- **No evidence behind the scores.** A comparison matrix with no
  citations is a preference laundered through a table.
- **One-year TCO.** Under-counts migration; over-counts current
  tooling's maturity.
- **Lock-in dismissed as "unlikely to matter".** Put a dollar
  figure on egress. If the number is low, the dismissal is fine;
  if high, the dismissal is wishful.
- **Omitting the ops burden of the adopted system.** Adopted
  does not mean maintenance-free. Upgrade treadmills, security
  patching, and version-pin break-fix are real costs.
- **No flip-trigger.** The decision will be revisited
  eventually; naming the trigger tells the next reader *what to
  look for*. Without it, revisiting becomes a full redo.
- **No dated review.** A build-vs-adopt document without a date
  gets quoted authoritatively long after it has rotted.
- **Treating adopted + heavily-forked as "adopt".** Forking is
  a build decision with a contribution tax. Price it honestly.

## 6. References

- **NIST AI Risk Management Framework.** The Govern function
  explicitly covers third-party and supply-chain risk; adoption
  decisions inherit that framing.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10.** `ML06 — AI
  Supply Chain Attacks` is the direct cross-walk for any
  adoption decision; the flip-trigger discussion should name a
  measurable supply-chain concern.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** The adversarial-ML matrix for the operational
  risk side of "we depend on vendor X". <https://atlas.mitre.org/>
- **Google — *Site Reliability Engineering* (Beyer et al., 2016),
  Chapter 32: Evolving SRE Engagement Model.** The "will the
  team that owns it also oncall for it" framing.
  <https://sre.google/sre-book/evolving-sre-engagement-model/>
- **Martin Fowler — *YAGNI*.** The default argument against
  pre-emptive in-house builds. <https://martinfowler.com/bliki/Yagni.html>
- **Will Larson — *An Elegant Puzzle*, chapter on migrations.**
  The practical cost of a migration from one adopted system to
  another; informs the egress line of the TCO model.
- [exercise-01 — multi-team roadmap](../exercise-01-multi-team-recsys-roadmap-authoring/SOLUTION.md)
  — the roadmap funds the staffing commitment behind each build
  decision.
- [exercise-05 — portfolio risk register](../exercise-05-portfolio-recsys-risk-register-authoring/SOLUTION.md)
  — adopted systems become third-party risk rows.
- [mod-104 — candidate generation and ANN retrieval](../../mod-104-candidate-generation-and-ann-retrieval/README.md)
  — the component behind the §2.3 worked decision.
- [mod-111 — serving and MLOps](../../mod-111-serving-mlops-and-continuous-training/README.md)
  — the serving runtime decision in §2.4.
