# exercise-03 — Cross-Peer Handoff Contract Authoring — Reference Solution

## 1. Solution overview

This exercise asks the learner to author **handoff contracts** between the
Staff Recsys Engineer and each adjacent peer team that the surface depends on:
Feature Platform / Data Engineering, Retrieval / ANN Infra, ML Platform,
Product, Trust & Safety, and SRE. The deliverable is a short per-peer contract
with five fields that make each boundary auditable:

1. **Inbound artifact** — what crosses the boundary into Recsys.
2. **Outbound artifact** — what Recsys sends back.
3. **SLA / SLO** — availability, latency, freshness, and parity targets.
4. **Breakage protocol** — who pages whom, in what order, with what evidence.
5. **Change control** — how a change on one side is announced to the other.

The contracts should be short — one page per peer — and must reconcile with
the scope contract from [exercise-01](../exercise-01-recsys-level-40-scope-and-deferral-contract/SOLUTION.md)
and the diagram from [exercise-02](../exercise-02-multi-stage-recsys-architecture-diagram-for-one-surface/SOLUTION.md).

## 2. Implementation

Each sub-contract below is a reference *template* with a filled example.
Replace the illustrative numbers and names with your local reality.

### 2.1 Handoff: Feature Platform / Data Engineering

```yaml
peer: feature-platform-eng
scope: feature store, pipelines, online/offline parity instrumentation

inbound_to_recsys:
  - artifact: feature view "fv_user_engagement_v3"
    schema_contract: schemas/fv_user_engagement_v3.proto
    freshness_sla: online p99 < 2 minutes behind event time
    parity_sla: offline/online skew < 1% on sampled population, daily report
    availability_sla: 99.9% monthly for read API

outbound_from_recsys:
  - artifact: feature request specification (new features Recsys wants to add)
    cadence: proposals submitted via <template>; triage weekly
  - artifact: parity break incident report (when Recsys detects skew first)

breakage_protocol:
  detect: parity dashboard alert OR Recsys-side evaluation shows unexpected skew
  page_order: feature-platform on-call → Recsys on-call (informed)
  evidence_required:
    - feature view name and version
    - timestamp window of the break
    - repro notebook or query
  rollback_authority: feature-platform on-call

change_control:
  schema_change: minimum 2 sprints notice, dual-publish old+new for one cycle
  pipeline_change: announce in shared changelog 1 week before
  deprecation: mark deprecated for ≥ 1 quarter before removal
```

### 2.2 Handoff: Retrieval / ANN Serving Infra

```yaml
peer: retrieval-infra-eng
scope: ANN index build + serving tier, embedding refresh pipeline

inbound_to_recsys:
  - artifact: ANN query API for index "u2i_discovery_v7"
    recall_sla: recall@1000 ≥ target published quarterly
    latency_sla: p99 < 25 ms for K=1000
    freshness_sla: index rebuild within 6 hours of embedding publish
    availability_sla: 99.95% monthly for the query path

outbound_from_recsys:
  - artifact: embedding tables (shape, version, publish cadence)
  - artifact: offline recall evaluation harness and target K per surface

breakage_protocol:
  detect: recall regression in offline eval OR serving latency alert
  page_order:
    - recall regression: Recsys on-call (model) → Retrieval infra (informed if infra cause suspected)
    - latency regression: Retrieval infra on-call → Recsys on-call (informed)
  evidence_required:
    - index name and version
    - embedding version
    - offline eval harness output with before/after
  rollback_authority: Retrieval infra on-call for serving;
                     Recsys on-call for embedding publish

change_control:
  embedding_dim_change: breaking; coordinated release window
  index_algorithm_change: announce + A/B on offline recall
  new_index_registration: standard onboarding checklist
```

### 2.3 Handoff: Product / Surface Owner

```yaml
peer: product-manager-discovery-feed
scope: surface goals, UX treatments, business rule inventory

inbound_to_recsys:
  - artifact: business rule register (eligibility, promo floors, caps)
    version: increments on each change
    sign_off: PM + Recsys staff
  - artifact: experiment request with hypothesis + success metric

outbound_from_recsys:
  - artifact: experiment design doc (metric, MDE, holdout, stopping rule)
  - artifact: launch readouts (offline + online) with guardrail status
  - artifact: ranking-model change log with user-visible implications

breakage_protocol:
  detect: north-star metric moves outside guardrail band
  page_order: Recsys on-call (model) + PM (informed) jointly triage
  evidence_required:
    - experiment ID or launch ID
    - metric readout with guardrail cut
  rollback_authority: Recsys staff eng in agreement with PM

change_control:
  business_rule_change: raised as a ticket; Recsys estimates impact before merge
  surface_entry_point_change: announce 1 week before; model owner can request re-fit
```

### 2.4 Handoff: Trust & Safety / Policy

```yaml
peer: trust-and-safety
scope: content eligibility, policy enforcement, post-rank re-check

inbound_to_recsys:
  - artifact: eligibility signal "ts_eligibility_v2" (per-item, per-user)
    freshness_sla: new policy flags visible within 15 minutes
    availability_sla: 99.95% monthly
  - artifact: emergency kill-switch API for ranker overrides

outbound_from_recsys:
  - artifact: ranked-slate samples for post-hoc policy audits
    cadence: daily sample export per surface

breakage_protocol:
  detect: policy violation observed in logs OR T&S alert
  page_order: T&S on-call → Recsys on-call (informed, immediate)
  evidence_required:
    - item IDs
    - ranking version
    - surface + user cohort
  rollback_authority: T&S on-call may invoke kill-switch unilaterally

change_control:
  new_policy_class: announce + require a dry-run day on logged slates
  kill_switch_test: scheduled quarterly
```

### 2.5 Handoff: ML Platform

```yaml
peer: ml-platform-eng
scope: training compute, orchestrator, checkpoint store, model registry

inbound_to_recsys:
  - artifact: training job API + GPU allocation
    availability_sla: 99.5% for job submission
  - artifact: model registry + rollout tooling

outbound_from_recsys:
  - artifact: model card for each registered model, including:
      intended_use, training_data_summary, evaluation_slices,
      known_limitations, risk_notes
  - artifact: capacity forecast per quarter

breakage_protocol:
  detect: training job failure signatures / platform outage
  page_order: ML Platform on-call → Recsys on-call (informed)
  rollback_authority: ML Platform on-call

change_control:
  framework_version_bump: announce; Recsys regression-tests against pinned version
```

### 2.6 Handoff: SRE / Serving On-call

```yaml
peer: sre-ranking-service
scope: production serving tier, dashboards, pager routing

inbound_to_recsys:
  - artifact: pager runbook template, on-call rotation slot
  - artifact: canary / rollout tooling for ranker binaries
  - artifact: live dashboards (QPS, p50/p99, error rate, saturations)

outbound_from_recsys:
  - artifact: ranker runbook with:
      known_failure_modes, model-specific triage steps,
      rollback_command, escalation_contacts
  - artifact: pre-production load test evidence for any major model change

breakage_protocol:
  detect: serving-tier alert
  page_order: SRE on-call → Recsys on-call (informed) if Recsys-specific cause
  rollback_authority: SRE on-call

change_control:
  new_model_version: canary required with explicit rollback criteria
  dependency_upgrade: announce; load-test before rollout
```

## 3. Validation steps

1. **Cross-reference with [exercise-01](../exercise-01-recsys-level-40-scope-and-deferral-contract/SOLUTION.md).** Every deferral row in the scope
   contract should appear here as a handoff with the same named peer.
2. **Cross-reference with [exercise-02](../exercise-02-multi-stage-recsys-architecture-diagram-for-one-surface/SOLUTION.md).** Every arrow in the architecture diagram
   that crosses a team boundary should correspond to an inbound/outbound row
   in one of the handoffs.
3. **Every SLA is numeric.** "Fresh enough" is not an SLA. "p99 < 2 minutes
   behind event time" is.
4. **Every breakage protocol names a page order.** If two peers both believe
   the other owns first-page, nobody is paged.
5. **Every change control names a cadence.** How much notice? What form?
   Who signs off? If any of these are undefined, the contract will fail on
   the next migration.
6. **Risk alignment.** The T&S handoff should reference at least one OWASP
   ML Top 10 category (e.g., *output integrity attack*) or MITRE ATLAS
   technique as the shared threat vocabulary.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| All six peer handoffs covered (or explicitly justified exclusion) | Fewer than 3 | 3–5 covered | All 6 covered, exclusions justified |
| Every SLA is numeric and measurable | None | Some rows numeric | Every row has units and a target |
| Every breakage protocol names a page order | None | Named but vague | Named page order + evidence list + rollback authority |
| Change control states a lead time | None | Mentions "notice" | Specific lead time + announcement channel |
| Reconciles with scope (ex-01) and diagram (ex-02) | Contradicts both | One alignment | All three documents are mutually consistent |
| Threat vocabulary cited | None | Framework named only | At least one OWASP ML Top 10 / ATLAS entry used in a protocol |

A reference-quality submission scores **≥10/12** with no zero rows.

## 5. Common mistakes

- **Writing one monolithic contract.** Each peer has a different failure
  mode, SLA shape, and change cadence. One contract hides all of them.
- **SLAs without units.** "High availability" is not an SLA; "99.95%
  monthly" is.
- **Page order left to common sense.** Common sense is the first thing to
  go in an outage. Make the page order explicit.
- **Omitting change control.** The painful handoff failures are not
  usually the acute outages — they are the quiet schema migrations that
  no one announced.
- **Forgetting the T&S handoff.** Trust & Safety is often treated as a
  downstream policy filter rather than a peer. At Staff altitude, the
  recsys engineer owns the shared contract with T&S for policy-safe
  ranking, not just their post-rank filter.
- **No logs / audit outbound.** The surface cannot be audited by T&S or
  Legal without ranked-slate samples. If that artifact is not in the
  outbound column, the model is unauditable in practice.

## 6. References

- **NIST AI Risk Management Framework (AI RMF 1.0)** — the `GOVERN` and
  `MANAGE` functions include change management and cross-functional roles,
  which this exercise instantiates. <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10** — threat vocabulary shared with
  Trust & Safety and SRE. <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — adversary tactics and techniques used as the shared
  vocabulary in the breakage protocols. <https://atlas.mitre.org/>
