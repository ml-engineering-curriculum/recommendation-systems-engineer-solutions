# exercise-01 — Feature Hierarchy Authoring for One Surface — Reference Solution

## 1. Solution overview

This exercise asks the learner to pick **one recommendation surface** and
author its **feature hierarchy**: the full, ownable catalogue of features
used by the retrieval and ranking stages, organised by *entity* (user,
item, context, user×item interaction) and *freshness tier* (batch daily,
batch hourly, near-real-time, request-time). The deliverable is a design
document, not a running pipeline — but it is the document every downstream
exercise in this module depends on.

A reference-quality submission produces:

1. A **feature inventory table** that names every feature expected to reach
   the model, with owner, entity, source, freshness tier, data type,
   default/imputation policy, and a privacy classification.
2. A **hierarchy diagram** that groups features by entity and freshness so
   a reader can see at a glance which features change per request vs per
   hour vs per day.
3. A **decision rationale** that explains two or three contested choices:
   e.g., "why `user_30d_click_count` is batch-daily rather than streaming",
   "why we store raw counts rather than ratios", "why request-time context
   is not persisted to the feature store".
4. A **PII / policy column** that maps each feature class to the relevant
   risk categories in the sources listed at the bottom of this file
   (OWASP ML Top 10, MITRE ATLAS, NIST AI RMF).

The document does *not* yet implement any batch jobs or online lookups —
those are exercise-02 through exercise-05. The purpose of this exercise is
to force the learner to name all features *before* code is written, so the
later exercises have a concrete contract to implement against.

## 2. Implementation

The example below is written for the same hypothetical **"Homepage For-You
Feed"** surface used in the mod-101 architecture diagram
([exercise-02](../../mod-101-recsys-role-and-multi-stage-architecture/exercise-02-multi-stage-recsys-architecture-diagram-for-one-surface/SOLUTION.md)).
All feature names, thresholds, and freshness choices are *illustrative
local context* — they are not sourced from any specific published system.
A learner writing their own answer should substitute real surface names
and real production constraints.

### 2.1 Hierarchy by entity × freshness

```
                       batch-daily         batch-hourly        near-real-time      request-time
                       (T-1 at best)       (≤ 1h staleness)    (≤ 30s staleness)   (computed at call)
┌───────────────┬─────────────────────┬─────────────────────┬────────────────────┬────────────────────┐
│ user          │ user_profile_*,     │ user_1h_click_count,│ user_last_5_items, │ user_tz_hour,      │
│               │ user_30d_*          │ user_1h_dwell_sum   │ user_session_start │ user_device_class  │
├───────────────┼─────────────────────┼─────────────────────┼────────────────────┼────────────────────┤
│ item          │ item_metadata_*,    │ item_1h_ctr,        │ item_1m_impression │ —                  │
│               │ item_30d_ctr        │ item_1h_imp_count   │ _count             │                    │
├───────────────┼─────────────────────┼─────────────────────┼────────────────────┼────────────────────┤
│ user × item   │ u_i_30d_click_count │ u_i_1h_click_count  │ u_i_has_clicked    │ —                  │
│               │                     │                     │ _this_session      │                    │
├───────────────┼─────────────────────┼─────────────────────┼────────────────────┼────────────────────┤
│ context       │ —                   │ —                   │ trending_shelf_ids │ request_country,   │
│               │                     │                     │ (from editorial)   │ request_locale,    │
│               │                     │                     │                    │ ab_bucket_ids      │
└───────────────┴─────────────────────┴─────────────────────┴────────────────────┴────────────────────┘
```

The columns are not materially freshness *values* — they are
**contracts**. "Batch-daily" is a *promise* the feature owner makes to
downstream consumers: the value may be up to 24 h old. Promising "≤ 1 h"
means an alert fires if it ever is not.

### 2.2 Feature inventory table (excerpt — a full submission names all features)

| Feature | Entity | Source | Freshness tier | Dtype | Default / imputation | Owner | PII / policy class |
|---|---|---|---|---|---|---|---|
| `user_profile_age_bucket` | user | profile service, daily snapshot | batch-daily | categorical (10 buckets) | `"unknown"` | Profile Platform | PII — direct user attribute |
| `user_30d_click_count` | user | event log, daily rollup | batch-daily | int64 ≥ 0 | 0 for new user | Recsys Features | behavioural |
| `user_1h_click_count` | user | event log, hourly rollup | batch-hourly | int64 ≥ 0 | 0 for new user | Recsys Features | behavioural |
| `user_last_5_items` | user | streaming rollup from click topic | near-real-time | list[int64] len≤5 | `[]` | Recsys Features | behavioural |
| `user_tz_hour` | user | request header + user profile tz | request-time | int8 ∈ [0, 23] | request tz, else UTC | Request handler | contextual |
| `item_metadata_category` | item | catalogue, daily snapshot | batch-daily | categorical | `"unknown"` | Catalogue | item attribute |
| `item_30d_ctr` | item | event log, daily rollup | batch-daily | float32 ∈ [0, 1] | global 30d CTR | Recsys Features | aggregate behavioural |
| `item_1h_ctr` | item | event log, hourly rollup | batch-hourly | float32 ∈ [0, 1] | `item_30d_ctr` | Recsys Features | aggregate behavioural |
| `item_1m_impression_count` | item | streaming aggregate from impression topic | near-real-time | int64 ≥ 0 | 0 | Recsys Features | aggregate behavioural |
| `u_i_30d_click_count` | user×item | event log, daily rollup | batch-daily | int32 ≥ 0 | 0 | Recsys Features | behavioural (cross) |
| `u_i_has_clicked_this_session` | user×item | session state, streamed | near-real-time | bool | false | Recsys Features | behavioural (cross) |
| `request_country` | context | GeoIP at edge | request-time | ISO-3166 | `"XX"` | Edge | contextual |
| `ab_bucket_ids` | context | experiment platform | request-time | list[str] | `[]` | Experimentation | contextual |

A complete submission will have ~30–80 rows. The point is not the count —
it is that every row is answerable without a second meeting.

### 2.3 Decision rationale (the three contested choices worth writing down)

The rationale section is where this exercise earns its keep. A strong
submission picks two or three non-obvious choices and explains them in
3–5 sentences each. Examples:

1. **Why `user_30d_click_count` is batch-daily, not streaming.**
   The 30-day window dominates: a single new click moves the counter by
   ≤ 0.1 % for an active user. The marginal lift from making it streaming
   does not justify the extra Flink job and the parity burden that comes
   with it (exercise-03 and exercise-05 both show that burden concretely).
   The feature stays batch-daily; the *short-window counterpart*
   `user_1h_click_count` is where streaming earns its keep.

2. **Why raw counts, not ratios.**
   `item_1h_ctr = clicks / impressions` is a derived feature. Storing the
   numerator and denominator separately lets downstream consumers choose
   their smoothing (Laplace prior, Wilson interval, Bayesian shrink). If
   the ratio is baked at feature-store time, every consumer is stuck with
   that one smoothing choice and cannot audit it. The feature store holds
   `clicks` and `impressions`; the model's feature view computes the
   ratio with a documented prior.

3. **Why request-time context is not persisted to the feature store.**
   `request_country`, `ab_bucket_ids`, and `user_tz_hour` are computed at
   request time from signals the request already carries (headers, user
   profile tz). Persisting them to the online store adds a write for every
   request and a parity problem for every bucket flip. Instead, they are
   assembled at the ranker's feature-view layer and *logged* with the
   training log, so offline training sees exactly the values the online
   model saw. This is the online/offline parity invariant that
   exercise-05 audits.

### 2.4 PII and policy mapping

Every behavioural or user-attribute feature should carry at least one
tag from the policy vocabulary. The mapping below is a starting point;
the organisation's data-governance team owns the authoritative list.

| Feature class | Example | OWASP ML Top 10 (2023) relevant risk | MITRE ATLAS tactic / technique relevant | NIST AI RMF function |
|---|---|---|---|---|
| Direct user attribute | `user_profile_age_bucket` | ML06 AI Supply Chain Attacks (if source is third-party); ML02 Data Poisoning Attack (if user-controllable) | Reconnaissance — Gather Victim Identity Information | Govern — data provenance; Map — context |
| Behavioural counter | `user_30d_click_count` | ML02 Data Poisoning Attack (ingested from user events) | ML Attack Staging — Poison Training Data | Measure — data quality; Manage — drift |
| Cross user×item counter | `u_i_30d_click_count` | ML02 Data Poisoning Attack | ML Attack Staging — Poison Training Data | Measure — data quality |
| Request-time context | `request_country`, `ab_bucket_ids` | ML01 Input Manipulation Attack (attacker-controlled headers) | Initial Access — ML-Enabled Product or Service | Map — context; Govern — logging |
| Streaming aggregate | `item_1m_impression_count` | ML02 Data Poisoning Attack (burst impressions) | ML Attack Staging — Poison Training Data | Measure — anomaly detection |

The mapping is *coarse on purpose*. Its job is to force the author to
pick up the vocabulary and label every row — not to replace a security
review. Rows that cannot be mapped get flagged for the security peer
team (the same handoff the mod-101 exercise-03 contract covers).

## 3. Validation steps

A reviewer can walk the hierarchy document against this sequence:

1. **Every feature in the inventory appears in the hierarchy diagram, and
   every cell of the hierarchy diagram is covered by at least one row in
   the inventory.** No orphans in either direction.
2. **Every feature row has a non-empty value in every column.** A missing
   owner, missing freshness tier, or missing default is a defect — the
   job of this exercise is to *force* those answers up front.
3. **Freshness tier matches the source system.** A feature sourced from a
   daily batch snapshot cannot be labelled "near-real-time"; a feature
   sourced from a Kafka topic cannot be labelled "batch-daily" unless the
   ingestion is explicitly batched with a stated cadence.
4. **Defaults are not silently "NaN" or "null".** Every feature has a
   policy for the new-entity case: a documented imputation (0, global
   mean, a sentinel category). The online store returns the default on a
   miss; the offline join applies the same default. This is the parity
   invariant exercise-05 audits.
5. **Derived features are either computed consistently in one place, or
   stored in both offline and online stores.** Example: `item_1h_ctr` is
   either stored as a float in both stores, or stored as `(clicks,
   impressions)` and computed inside a shared feature-view library. The
   document states which.
6. **Each feature class has at least one policy tag.** Rows that cannot
   be tagged are listed in a follow-up table for security review.
7. **The rationale section explains at least two contested choices.** If
   every choice "looks obvious", the author has not shown their work.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Surface named and scope stated | No surface | Named but no traffic / request context | Named with request shape and funnel scale from mod-101 |
| Hierarchy by entity × freshness drawn | None | Only entity grouping | Both axes, every cell either populated or explicitly empty |
| Feature inventory table complete | < 10 rows or gaps | ≥ 20 rows, some columns blank | ≥ 30 rows, every column populated |
| Freshness tier is a *contract*, not a wish | No tier | Tier stated | Tier stated with the alerting/SLO consequence |
| Defaults / imputations specified | None | Some | Every row has a documented default |
| Owner per feature (not "recsys") | None | "Recsys team" everywhere | Specific peer teams where sourcing crosses a boundary |
| Derived vs stored features disambiguated | Not addressed | Mentioned | Stated per feature, with the shared feature-view approach |
| PII / policy tagging per row | None | A few rows | Every row has ≥ 1 tag from the listed sources |
| Decision rationale on contested choices | None | One obvious choice explained | 2–3 non-obvious choices defended |

A reference-quality submission scores **≥ 14/18** with no zero rows.

## 5. Common mistakes

- **Treating the document as an inventory, not a contract.** If the
  freshness column is a description ("usually within an hour") rather
  than a promise ("≤ 1 h, alert at 2 h"), downstream consumers cannot
  depend on it.
- **One owner for everything.** When every row says "Recsys team", the
  ownership column is noise. The whole point of naming an owner is that
  peer teams (Catalogue, Profile Platform, Edge, Experimentation) are
  the authoritative sources of entire families of features.
- **No default policy.** Shipping a new user into an online lookup that
  returns `null` is the single most common production bug after a
  feature rollout. The default column is the right place to prevent it.
- **Mixing raw and derived features in the same tier without saying so.**
  Storing `item_1h_ctr` as a float and `item_30d_ctr` as a float, both
  computed from `clicks / impressions` with silently different
  smoothing, is where offline/online drift begins. State the recipe.
- **Promising streaming freshness for features that do not need it.**
  Every streaming feature is a Flink job, a parity test, and an on-call
  risk. "Daily is enough" is a defensible answer — justify it.
- **Omitting the policy column.** The exercise is not a security review,
  but a feature hierarchy without any policy labels is a liability.
  Every row carries at least one tag from a named source.
- **Attributing illustrative numbers to a company.** If the author
  writes "YouTube uses 1h windows for X", they need a citation. Without
  one, write "we use" or label the number as a local assumption. Do not
  attribute design choices to a specific company's unpublished system.

## 6. References

- **OWASP Machine Learning Security Top 10** — threat vocabulary for the
  per-feature policy column. <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — adversary tactics and techniques against ML systems;
  the "ML Attack Staging" tactic is the natural home for ingested
  behavioural features. <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework (AI RMF 1.0)** — the Govern / Map /
  Measure / Manage functions anchor the policy column's audit intent.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-101 [exercise-02 — Multi-Stage Recsys Architecture Diagram](../../mod-101-recsys-role-and-multi-stage-architecture/exercise-02-multi-stage-recsys-architecture-diagram-for-one-surface/SOLUTION.md) — the
  surface and funnel scale this hierarchy is written against.
- Mod-101 [exercise-03 — Cross-Peer Handoff Contract](../../mod-101-recsys-role-and-multi-stage-architecture/exercise-03-cross-peer-handoff-contract-authoring/SOLUTION.md) — the
  ownership column of this hierarchy feeds the handoff contract.
