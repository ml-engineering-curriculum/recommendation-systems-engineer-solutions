# exercise-03 — ILOVETOCONBANDITS and the Decision Service Architecture — Reference Solution

## 1. Solution overview

This exercise is half theoretical, half systems. It asks the
learner to understand **ILTCB** —
*Importance-weighted LOss minimization reductiVE TO COst-sensitive
classification for conteXtual BANDITS* —
the algorithm introduced in Agarwal, Hsu, Kale, Langford, Li,
Schapire, ICML 2014,
*Taming the Monster: A Fast and Simple Algorithm for Contextual
Bandits* — and then to design the **production decision service**
that wraps it, i.e. Agarwal, Bird, Cozowicz, Hoang, Langford, et
al., 2016, *Making Contextual Decisions with Low Technical Debt*
(the Microsoft Decision Service / "MWT" paper).

The point of ILTCB in one line: a **regret-minimising contextual
bandit** reduces, with a `poly(K, log |Π|, 1/ε)` number of calls
to a **cost-sensitive classification oracle**, to running that
oracle on reweighted versions of the logged data. The important
word is *oracle*: ILTCB works with *any* cost-sensitive classifier
you can call, so in practice "policy class" is whatever model
family VW / your trainer can fit as a classifier.

The point of the decision service in one line: production
contextual bandits need **four components**, not one — a serving
policy, propensity-stamped logging, a monitor that watches overlap
and reward drift, and an offline training + evaluation loop. All
four live together or none of them give unbiased answers.

Deliverable: a **design document** that includes

1. A one-page summary of ILTCB: the cost-sensitive-classification
   reduction, the "smoothed" exploration distribution it produces
   at each epoch, and why the amortized oracle-call bound matters
   for production.
2. A **block diagram** of the decision service: web app →
   policy serving → log stream → feature store → training
   pipeline → offline evaluation gate → next policy.
3. **Four architectural decisions** each defended against named
   alternatives: (a) ILTCB vs LinUCB vs online VW `--cb_explore`;
   (b) propensity stamping at the edge vs reconstructed offline;
   (c) real-time model updates vs daily batch replacement;
   (d) centralised policy service vs per-surface libraries.
4. A **failure-mode analysis** with three failures and mitigations:
   propensity leakage (a decision is logged without the
   propensity used to make it), reward attribution drift (reward
   signal arrival time changes), and "policy class too small"
   (the oracle cannot fit the optimal policy, and ILTCB is only
   as good as its policy class).
5. A **rollout plan**: dark launch → single-slot bandit on 1 % of
   traffic → full rollout → OPE-gated retraining.

No training code is required; a working reference implementation
of ILTCB and the decision service already exists in **Vowpal
Wabbit** (`--cb_explore_adf --cover`) and in the **Azure
Personalizer** productisation of the decision service. The
deliverable is the design, not a re-implementation.

Related solutions:
- [exercise-01](../exercise-01-bandit-baselines-eps-greedy-ucb-thompson-linucb/SOLUTION.md)
  — baseline exploration policies ILTCB generalises.
- [exercise-02](../exercise-02-vw-contextual-bandit-with-logging-and-replay/SOLUTION.md)
  — VW logging + replay is the data plane this exercise's
  service wraps.

## 2. Implementation (worked design)

### 2.1 Summary of ILTCB (the algorithm)

ILTCB targets the **adversarial contextual bandit** setting:
contexts and rewards are drawn by an adversary, policies live in
a (finite but potentially huge) class Π, and the goal is
`O(sqrt(T log |Π|))` regret against the best policy in Π.

Core idea (from Agarwal et al., ICML 2014):

1. **Reduce to cost-sensitive classification.** Given a log
   `(x_t, a_t, r_t, p_t)`, ILTCB constructs a cost-sensitive
   dataset with per-action costs `c_t(a) = 1[a == a_t] * (1 - r_t)
   / p_t` (plus a direct-method term). A classifier that
   minimises these costs is an approximate best-response policy.
2. **Call the oracle epochwise.** At each epoch τ_n = 2^n,
   solve a reweighted cost-sensitive classification problem
   that balances the policy's current regret against its
   exploration coverage. The paper calls this an **optimisation
   problem (OP)** and provides a projected-gradient routine that
   solves OP with `poly(K, log |Π|, 1/ε)` oracle calls per epoch.
3. **Serve a smoothed distribution.** At step t, the policy
   distribution is `(1 - μ) * q_t + μ * uniform`, where `q_t` is
   the OP solution and `μ = sqrt(log |Π| / (K T))` is the minimum
   exploration rate. The `μ` term is the regret-vs-exploration
   knob; LinUCB's `alpha` is the analogous dial.
4. **Regret bound.** The paper proves
   `R_T = O(sqrt(T K log(|Π| T) log(T / δ)))` with probability
   `1 - δ` — matches the Lai-Robbins lower bound up to log
   factors, and does so with only `poly(...) * log T` oracle
   calls over `T` rounds. That is the "fast and simple" claim.

Where it helps vs LinUCB:

- **Non-linear policy classes.** LinUCB has a built-in linear
  reward model per arm. ILTCB has no such restriction — the
  oracle can be a GBM, a transformer, a VW policy, anything.
- **Huge action spaces with features.** The cost-sensitive
  reduction handles action-dependent features naturally. (This
  is what VW's `--cb_explore_adf --cover` implements.)
- **Theoretical worst case.** LinUCB's bound assumes the reward
  is linear in the context; ILTCB's bound holds for arbitrary
  policy classes.

Where it does not help:

- **Reward is actually linear.** LinUCB is tighter and simpler.
- **Overlap is terrible.** ILTCB inherits the overlap problem
  from IPS-style cost estimates; if the behaviour policy never
  explored arm k in context x, no reduction will make the
  oracle learn about arm k in context x.

### 2.2 Decision service architecture (Agarwal et al., 2016)

```
                         ┌──────────────────────────────────────┐
                         │   Application                        │
                         │   (homepage, article picker,         │
                         │    recommendation widget, …)         │
                         └───────────────┬──────────────────────┘
                                         │  decision_request
                                         ▼
          ┌─────────────────────────────────────────────────────┐
          │ Decision Service (RPC endpoint)                     │
          │                                                     │
          │   context_x = feature_store.fetch(entity_ids)       │
          │   dist_q    = policy_model.predict(context_x)       │
          │   dist_mix  = (1-μ) q + μ * uniform                 │
          │   a_t, p_t  = sample(dist_mix)                      │
          │                                                     │
          │   decision_id = uuid()                              │
          │   log.enqueue({                                     │
          │     id: decision_id,                                │
          │     context: context_x,     # features at decision  │
          │     dist: dist_mix,                                 │
          │     action: a_t,                                    │
          │     propensity: p_t,                                │
          │     policy_version: policy_model.version,           │
          │   })                                                │
          │                                                     │
          │   return {decision_id, action: a_t}                 │
          └───────────────┬─────────────────────────────────────┘
                          │  action
                          ▼
                     Application
                          │
                          ▼  user observes action → gives reward
                          │  (click, time-on-page, conversion …)
                          ▼
          ┌─────────────────────────────────────────────────────┐
          │ Reward Collector                                    │
          │   reward_api.observe(decision_id, r)                │
          │   log.join(decision_id, reward=r)                   │
          └───────────────┬─────────────────────────────────────┘
                          │  joined 4-tuples
                          ▼
                    joined event log
                          │
          ┌───────────────┴────────────────────────────────────┐
          ▼                                                    ▼
┌───────────────────────┐                   ┌──────────────────────────┐
│ Training Pipeline     │                   │ Offline Eval + Monitor   │
│   ILTCB/VW on joined  │                   │   V_IPS, V_DR with CI    │
│   log → new policy    │                   │   overlap, variance,     │
│   candidate           │                   │   reward drift            │
└──────────┬────────────┘                   └──────────┬────────────────┘
           │   candidate_v+1                           │  pass / fail
           └───────────────────┬────────────────────────┘
                               ▼
                     Policy Registry → Decision Service
                     (next epoch)
```

Six components, each with a defensible scope:

1. **Decision Service (edge / policy server).** RPC that takes
   a decision request, fetches features, samples from the mixed
   exploration distribution, and **logs the propensity at
   decision time**. The service never recomputes propensity
   later — it logs what it did at the moment it did it.
2. **Feature Store.** Single source of truth for `context_x`.
   The training pipeline reads from the same store so training
   features match serving features (see
   [mod-103 — feature-hierarchy authoring](../../mod-103-features-feature-stores-and-parity/exercise-01-feature-hierarchy-authoring-for-one-surface/SOLUTION.md)
   for the surface-level contract).
3. **Reward Collector.** A separate pipeline keyed by
   `decision_id` that joins observed reward to the logged
   decision. Attribution windows (how long after a decision does
   a reward count?) are a policy choice and must be stated in
   the contract.
4. **Joined Event Log.** The 4-tuple stream VW / ILTCB trains on.
   Contract: exactly-once per decision, propensity-stamped,
   reward-joined.
5. **Training Pipeline.** Runs ILTCB (or any contextual-bandit
   algorithm) over the joined log, producing a candidate policy
   with a monotonically increasing version id.
6. **Offline Eval + Monitor.** Runs IPS/DR on a held-out slice
   of the log before any candidate is promoted. The promotion
   gate is explicit: `V_candidate > V_current + margin` with
   non-overlapping confidence intervals. "Monitor" is the
   long-running side of this — it tracks V_current over time
   and alerts on drift.

### 2.3 Four architectural decisions, each defended

#### Decision A — Algorithm choice: ILTCB vs LinUCB vs online VW

| Option | Strengths | Weaknesses | Use when |
|---|---|---|---|
| ILTCB (`--cb_explore_adf --cover`) | Any policy class; strong worst-case bound; oracle reusable | More machinery; needs log replay | Policy class is non-linear; large action space |
| LinUCB (disjoint/hybrid) | Simple; closed-form updates; explainable per-arm confidence bounds | Assumes linear reward in context | Reward actually linear in context; small K |
| Online VW `--cb_explore` (ε-greedy / softmax) | Dead simple; single-pass; works out of the box | Weaker regret in adversarial regimes | First-week MVP; small scale |

**Recommendation:** start with VW `--cb_explore` for the MVP,
move to ILTCB (`--cover`) once the first retrain cycle succeeds.
This matches the staged rollout in section 2.5.

#### Decision B — Propensity stamping: edge vs reconstructed

| Option | Strengths | Weaknesses |
|---|---|---|
| Stamp `p_t` at decision time (edge) | Truth — the propensity is what the policy did | Requires the service to compute and emit it |
| Reconstruct offline from model version | Simpler service | Model may have drifted; reconstruction is a lie |

**Recommendation:** **edge stamping, non-negotiable.** The
whole logging pattern collapses without it — IPS, DR, SNIPS,
rejection sampling, and ILTCB's own training reduction all
assume `p_t` is the actual probability the service used.

#### Decision C — Model update cadence: streaming vs batch

| Option | Strengths | Weaknesses |
|---|---|---|
| Streaming (`vw --save_resume`) | Fast adaptation; no deploy churn | Harder to roll back; evaluation is a moving target |
| Daily batch replacement | Each policy has an evaluable snapshot; easy rollback | Slower reaction; cold-start on new arms |

**Recommendation:** **daily batch** for the first production
cycle. Streaming adds engineering surface (model-poisoning
fenceposts, eval window choice) that is not free. Revisit once
the batch cycle is monitored and healthy.

#### Decision D — Central service vs per-surface libraries

| Option | Strengths | Weaknesses |
|---|---|---|
| Central service | One logger, one eval pipeline, one SLO | Latency hop; single point of failure |
| Per-surface libraries | No RPC hop; each surface owns its own policy | Logging drift; eval fragmentation |

**Recommendation:** **central service with a SDK**. The RPC hop
is 1–5 ms in-DC; the eval and logging consolidation is worth
much more than that. This matches how Azure Personalizer is
structured.

### 2.4 Failure-mode analysis

1. **Propensity leakage** — the service logs a decision but
   not its propensity.
   *Signal:* IPS variance spikes; some events have `p = 0` or
   missing fields.
   *Mitigation:* make propensity a non-nullable field at the
   log-schema level; reject events without it at the joiner;
   alert on "events with missing propensity > 0.01 %". ILTCB's
   cost-sensitive-classification reduction inherits the same
   requirement from VW's log format.

2. **Reward attribution drift** — the time between decision and
   reward changes (e.g., switching from "click within 30 s" to
   "any click within 24 h").
   *Signal:* reward rate per decision shifts without a policy
   change; the OPE estimate V_current drifts over months.
   *Mitigation:* publish the attribution window as a versioned
   contract; stamp decisions with the window used; re-train
   when the window is changed, do not silently extend it.
   NIST AI RMF's Manage function covers the change-management
   discipline here.

3. **Policy class too small** — the oracle cannot represent the
   optimal policy; ILTCB's regret bound is relative to `|Π|`.
   *Signal:* IPS upper-bound on *any* policy in the class
   plateaus below what a human-tuned policy achieves; the
   residual reward is in a structural feature the class can't
   use.
   *Mitigation:* add feature capacity (richer embeddings,
   higher-degree interactions); raise the policy class before
   raising exploration. ILTCB's regret is `O(sqrt(T log |Π|))`
   so growing `|Π|` by a factor only costs a `sqrt(log)` in
   regret — cheap in exchange for a representable optimum.

### 2.5 Rollout plan

1. **Dark launch.** Stand up the service, log 4-tuples, but
   have the application ignore the service's recommendation.
   Validate: log schema conforms; joiner joins >= 99.9 %;
   feature parity vs training.
2. **Shadow on 1 %.** Start serving on 1 % of traffic.
   Behaviour policy at this stage is uniform random (maximises
   OPE overlap for the replay step). Validate: V_IPS of
   candidate >= V of the incumbent on the same 1 % slice.
3. **Promote to ε-greedy on 10 %.** Replace uniform with an
   ε-greedy overlay on the shipped policy at `ε = 0.1`. OPE
   still has usable overlap because `ε = 0.1` floors the
   per-arm propensity at `ε / K > 0`.
4. **Full rollout with OPE-gated retraining.** Daily batch:
   train candidate → V_cand vs V_cur with CI → promote if
   lower-bound of V_cand > upper-bound of V_cur. Ship.

## 3. Validation steps (for the design document)

1. **ILTCB summary names the oracle.** The writeup must
   identify the cost-sensitive classifier (VW, GBM, …) and
   acknowledge that ILTCB's regret guarantee depends on the
   oracle being a good classifier for the induced cost-sensitive
   problem. "Uses ILTCB" without naming the oracle is incomplete.
2. **Diagram has six components.** Serving, feature store,
   reward joiner, log, training, monitor. Missing the monitor
   is the most common gap.
3. **Propensity flow traced.** Reader can trace one decision
   from request → propensity sampled → log entry →
   retraining → OPE match counter. If the trace has gaps, the
   diagram does.
4. **Four decisions each cite an alternative.** Decisions that
   are "we chose X" with no "instead of Y and here is why Y
   loses" do not meet the bar.
5. **Three failure modes mapped to NIST AI RMF functions.**
   Propensity leakage → Measure (metric integrity). Reward
   drift → Manage (change control). Policy class too small →
   Map (framing / scope).
6. **Rollout plan has explicit OPE gates.** A step that says
   "promote when the team agrees" does not meet the bar;
   "promote when lower-95 %-CI of V_cand > upper-95 %-CI of
   V_cur" does.
7. **Scope boundary stated.** Decision service does **not**
   do offline label joining, feature engineering, or online
   DAG-building; it does serve + sample + log. A design that
   lets the service compute features is out of scope and
   invites parity bugs (see
   [mod-103 — parity](../../mod-103-features-feature-stores-and-parity/exercise-04-online-offline-feature-parity-tests/SOLUTION.md)).

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| ILTCB explained (reduction to cost-sensitive classification) | Only cites the name | Reduction described vaguely | Smoothed dist, oracle call bound, regret bound |
| Oracle named; ILTCB depends on oracle quality | Not mentioned | Mentioned | Named oracle + impact on regret stated |
| Six-component architecture diagram | ≤ 3 components | ≥ 5 components; monitor missing | All six, labelled, with data flow |
| Propensity stamped at the edge | Reconstructed offline | Stated but not justified | Edge stamping + log-schema enforcement |
| Four decisions defended against named alternatives | ≤ 2 decisions | 4 decisions, 1-2 defended | 4 decisions, each cites an alternative |
| Three failure modes with mitigations | ≤ 1 failure | 2-3 failures, mitigations vague | 3 failures, each mapped to a NIST AI RMF function |
| Rollout plan with OPE gate | "ship when ready" | Phases, no gate formula | Dark / 1 % / 10 % / full with explicit CI gate |
| Scope boundary of the decision service | Not stated | Partial | "Service does X; does NOT do Y" |
| Reproducibility hooks (model version, feature version, policy version) | None | One present | All three present in log schema |
| Threat model (OWASP ML / MITRE ATLAS) | Not mentioned | Cited | Specific techniques mapped (ML02 Data Poisoning, ATLAS "Poison Training Data") |

A reference-quality submission scores **≥ 14/20** with no zero rows.

## 5. Common mistakes

- **Treating "decision service" as a model server.** It is a
  logger first and a model server second. A model-only service
  without edge-stamped propensity breaks every downstream
  estimator.
- **Reconstructing propensity after the fact.** Policy drifts
  between decision time and reconstruction time, so the
  reconstructed probability is a different distribution. IPS
  and ILTCB's reductions both become biased.
- **Omitting the monitor.** Without a running V_IPS / V_DR
  estimate for the deployed policy, there is no signal to
  retrain against. A quiet production bandit is almost always
  drifting.
- **Confusing ILTCB's "oracle" with LinUCB's `theta_a`.**
  ILTCB's oracle is a *classifier call*, not a per-arm
  parameter. A learner who describes ILTCB as "stores a theta
  per arm" has confused it with LinUCB.
- **Assuming `--cb_explore` is ILTCB.** VW ships multiple
  explorers — `epsilon`, `softmax`, `bag`, `cover` (the ILTCB
  implementation), `cover_nu`. The default is `epsilon`. State
  the flag.
- **Shipping with no exploration floor.** A greedy production
  policy generates logs with zero overlap; OPE is unusable and
  the next training iteration cannot compute bias-free costs.
  Keep `μ > 0` (or `ε > 0`) even in steady state.
- **No scope separation between decision service and feature
  pipeline.** A service that recomputes features from raw user
  events during serving will drift from training because the
  training pipeline uses the already-computed feature-store
  rows. Online/offline parity (mod-103) is a prerequisite for
  this exercise.
- **Rollout plan without a rollback.** The plan should name
  what happens when `V_cand` turns out worse than `V_cur` after
  promotion. "Hold at 10 %", "roll back via policy registry",
  "block promotion via gate" — pick one.
- **Not citing the two foundational papers.** The 2014 ILTCB
  paper and the 2016 decision service paper are the primary
  sources. A submission that cites only VW's wiki is
  insufficient.

## 6. References

- **Agarwal, A., Hsu, D., Kale, S., Langford, J., Li, L.,
  Schapire, R. E.** "Taming the Monster: A Fast and Simple
  Algorithm for Contextual Bandits." ICML 2014. The ILTCB
  algorithm. <https://arxiv.org/abs/1402.0555>
- **Agarwal, A., Bird, S., Cozowicz, M., Hoang, L., Langford,
  J., Lee, S., Li, J., Melamed, D., Oshri, G., Ribas, O.,
  Sen, S., Slivkins, A.** "Making Contextual Decisions with
  Low Technical Debt." arXiv:1606.03966, 2016. Microsoft
  Decision Service architecture. <https://arxiv.org/abs/1606.03966>
- **Li, L., Chu, W., Langford, J., Schapire, R. E.**
  "A Contextual-Bandit Approach to Personalized News Article
  Recommendation." WWW 2010. The LinUCB point in the
  algorithm-choice decision table.
  <https://arxiv.org/abs/1003.0146>
- **Vowpal Wabbit `--cb_explore_adf` / `--cover`.**
  <https://github.com/VowpalWabbit/vowpal_wabbit/wiki/Contextual-Bandit-algorithms>
- **Azure Personalizer** — Microsoft's productisation of the
  Decision Service. Official docs describe the same logging
  and policy-registry model this exercise designs.
  <https://learn.microsoft.com/azure/ai-services/personalizer/>
- **OWASP Machine Learning Security Top 10.** ML02 Data
  Poisoning: adversarial rewards against a deployed bandit.
  ML08 Model Skewing: adversarially biased contexts.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** "Poison Training Data" and "Evasion"
  techniques apply to the bandit's reward channel and
  contexts respectively. <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** Govern function
  defines policy-promotion and rollback accountability;
  Measure function covers the OPE monitor; Manage function
  is where reward-window change control lives.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-108 [exercise-02 — VW CB with logging and replay](../exercise-02-vw-contextual-bandit-with-logging-and-replay/SOLUTION.md) —
  the data plane of this service.
- Mod-103 [exercise-05 — online/offline parity audit tooling](../../mod-103-features-feature-stores-and-parity/exercise-05-online-offline-parity-audit-tooling/SOLUTION.md) —
  the feature-store parity audit this service depends on.
- Mod-111 — serving, MLOps, and continuous training —
  the daily-batch training cycle lives in the broader
  MLOps picture there (solutions being filled in the ongoing
  autonomous cycle).
