# exercise-05 — Online/Offline Parity Audit Tooling — Reference Solution

## 1. Solution overview

This exercise asks the learner to build **audit tooling** that
continuously verifies the single most load-bearing invariant of a
feature pipeline: **the feature values the ranker read at inference
time equal the feature values the training set will see for the same
`(entity, timestamp)` tuple**. Any divergence is *training/serving
skew*, and it is the single most common silent cause of production
recsys regressions.

The tooling is not a model and it is not a feature pipeline — it is a
monitoring system whose job is to make parity visible and alertable.

A reference-quality submission produces:

1. A **feature log** emitted at the ranker (schema:
   `(request_id, entity_ids, event_timestamp, feature_name, served_value, schema_version)`),
   written to object storage and/or a Kafka topic.
2. A **re-computation harness** that takes the same
   `(entity, event_timestamp)` tuples and asks the offline pipeline
   (Spark + Feast `get_historical_features`) what value *would have*
   been served.
3. A **comparison report** per feature: match rate, per-feature
   distributions (PSI / KS), top offender buckets.
4. An **alert rule** tied to each feature's SLO (e.g., match rate ≥
   99.9 %) and a dashboard.
5. A **documented remediation playbook** linking each likely divergence
   class to its root cause (watermarks, late events, SCD2, workflow
   drift, default-value mismatch).

## 2. Implementation

### 2.1 Audit loop

```
   ┌──────────────────────────────┐
   │   Ranker serves request      │
   │   calls Feast get_online     │
   │   features(service_v1, ...)  │
   └──────────────┬───────────────┘
                  │  same vector sent to model
                  ▼
   ┌──────────────────────────────┐
   │ feature_log topic            │          sampled: 1-10% of requests
   │ (request_id, entity_ids,     │          full on specific users for debug
   │  event_ts, feature, value,   │
   │  schema_version)             │
   └──────────────┬───────────────┘
                  │
                  ▼
   ┌──────────────────────────────┐          joins
   │ audit job (daily / hourly)   │◀────────── Feast offline PIT join
   │  compute offline value for   │            same service_v1, same
   │  each (entity, event_ts)     │            event_timestamp
   └──────────────┬───────────────┘
                  │
                  ▼
   ┌──────────────────────────────┐
   │ parity_report dataset        │
   │ per feature: n, match rate,  │
   │ PSI, KS, top offenders       │
   └──────────────┬───────────────┘
                  │
                  ▼
      dashboard + alert manager
```

### 2.2 Feature log schema

The log is the audit's source of truth. If it is lossy or imprecise,
nothing downstream matters.

```
feature_log
  request_id       uuid                      one per ranker request
  entity_ids       struct<user_id,item_id>   whatever the view keys on
  event_timestamp  timestamp                 request arrival time, UTC
  feature_name     string                    "user_30d_click_count"
  served_value     union<i64,f32,str,list>   value handed to the model
  schema_version   string                    feature_service version
  ranker_version   string                    code sha of the ranker
  sampled          bool                      true if emitted
```

Properties:

- **`event_timestamp` is request time.** This is the timestamp Feast's
  historical join will use. Not the ingest time, not the log-write
  time.
- **`schema_version`** pins the parity check to a known
  `FeatureService`. A service change invalidates the audit until the
  new version has enough log samples.
- **Sampling.** Full logging of every feature on every request is
  typically cost-prohibitive; 1–10 % is enough to achieve the SLO
  confidence interval at scale. Sampled-vs-full is a flag, and a
  specific set of debug entities is always fully logged.

### 2.3 Audit job — reconstruct the same vector offline

```python
# audit/parity_job.py
import pandas as pd
from feast import FeatureStore

fs = FeatureStore(repo_path="feature_repo")

def run_audit(run_date):
    served = spark.read.parquet(
        f"s3://recsys-feature-log/dt={run_date}/"
    ).toPandas()   # downsample first if the log is large

    entity_df = served[["user_id", "item_id", "event_timestamp"]].drop_duplicates()
    # Same service the ranker used. Pin the service version from the log.
    assert served["schema_version"].nunique() == 1
    service = fs.get_feature_service(served["schema_version"].iloc[0])

    offline = fs.get_historical_features(
        entity_df=entity_df,
        features=service,
    ).to_df()

    # Melt both sides to long form, join on (user_id, item_id, event_ts, feature_name).
    served_long = (served[["user_id", "item_id", "event_timestamp",
                           "feature_name", "served_value"]])
    offline_long = offline.melt(
        id_vars=["user_id", "item_id", "event_timestamp"],
        var_name="feature_name",
        value_name="offline_value",
    )
    joined = served_long.merge(offline_long,
                               on=["user_id", "item_id", "event_timestamp", "feature_name"],
                               how="inner")
    return joined
```

### 2.4 Comparison — exact match, drift, and top offenders

Match definitions differ by dtype. A reference-quality tool handles all
three:

- **Integers and booleans:** exact equality after both-sides-null
  normalisation. Both-null counts as a match.
- **Floats:** `abs(served - offline) / (abs(offline) + eps) < tol`, with
  `tol` chosen per feature (count-based features typically `tol = 0`;
  normalized floats `tol = 1e-5`).
- **Lists / strings:** canonicalised (sorted or trimmed) then exact
  compare. Order-sensitive features (`user_last_5_items`) compare in
  order.

```python
def match_mask(df, feature):
    s = df["served_value"]; o = df["offline_value"]
    if feature in INT_FEATURES:
        return (s.fillna(-1) == o.fillna(-1))
    if feature in FLOAT_FEATURES:
        both_null = s.isna() & o.isna()
        close = (s.sub(o).abs() / (o.abs() + 1e-9)) < 1e-5
        return both_null | close
    if feature == "user_last_5_items":
        return s.astype(str) == o.astype(str)
    return s.astype(str) == o.astype(str)

def per_feature_report(df):
    rows = []
    for feat, g in df.groupby("feature_name"):
        n = len(g)
        matches = match_mask(g, feat).sum()
        rows.append({"feature": feat, "n": n,
                     "match_rate": matches / n,
                     "mismatch_count": n - matches})
    return pd.DataFrame(rows).sort_values("match_rate")
```

Distribution drift is the second half of the report. Match rate catches
value-level divergence; **Population Stability Index (PSI)** catches
distributional drift between served and offline values even when both
pass an element-wise match on most rows. Standard PSI:

```python
def psi(served, offline, buckets=10):
    edges = pd.qcut(offline.dropna(), q=buckets, retbins=True,
                    duplicates="drop")[1]
    s_dist = pd.cut(served,  edges, include_lowest=True).value_counts(normalize=True).sort_index()
    o_dist = pd.cut(offline, edges, include_lowest=True).value_counts(normalize=True).sort_index()
    s_dist = s_dist.replace(0, 1e-6); o_dist = o_dist.replace(0, 1e-6)
    return float(((s_dist - o_dist) * (s_dist / o_dist).apply("log")).sum())
```

PSI interpretation is the standard heuristic from the risk-modeling
literature (<0.1 negligible, 0.1–0.25 moderate, >0.25 significant);
tune the threshold per feature based on sensitivity testing rather
than the heuristic alone.

### 2.5 Top-offender slice

A match-rate of 99.7 % tells you nothing about *why*. Slice the
mismatches:

```python
def top_offenders(joined, feature):
    g = joined[(joined.feature_name == feature) &
               (~match_mask(joined, feature))]
    return (g.assign(hour=g.event_timestamp.dt.floor("H"))
             .groupby("hour")
             .size()
             .sort_values(ascending=False)
             .head(20))
```

The usual slices are: hour-of-day (catches stream-lag spikes), user
cohort (catches new-user default mismatches), schema_version transition
(catches a mid-deploy audit), and item category (catches a category
that only appears in the batch tier's current-dim backfill). The
dashboard surfaces the top-1 slice per feature as a single-glance
diagnostic.

### 2.6 Alert rules

Each feature has an owner-set parity SLO. The alert fires on:

| Feature class | Match-rate SLO | PSI SLO | Burn-rate alert |
|---|---|---|---|
| Static dim (e.g. category) | 100.0 % | — | any mismatch |
| Count counter (hourly rollup) | ≥ 99.95 % | ≤ 0.10 | 1-hour window + 24-hour window |
| Stream counter (near-real-time) | ≥ 99.5 % | ≤ 0.15 | 1-hour window + 24-hour window |
| Normalized / transformed float | ≥ 99.9 % | ≤ 0.10 | 24-hour window |
| Request-time context | 100.0 % | — | any mismatch |

The numbers above are *illustrative local context*; the actual SLOs
should come from the stakeholder review and the model's observed
sensitivity. SRE-standard burn-rate alerts
(<https://sre.google/workbook/alerting-on-slos/>) are the default
rather than fixed-threshold alerts — a fixed threshold on a noisy
match-rate paginates oncall on background noise and misses sustained
small regressions.

### 2.7 Remediation playbook — divergence class to root cause

Every mismatch class maps to a recognizable root cause. The playbook
below is what oncall opens first.

| Symptom | Likely root cause | First action |
|---|---|---|
| Hour-of-day spike in a streaming feature | Flink watermark lag or late-event drop (exercise-03) | Check `watermarkLag` metric and late-event side-output counter |
| Mismatch limited to "new users" (user_id > threshold) | Online-store default differs from offline default (exercise-01) | Diff the default policy in the serving shim vs the hierarchy |
| Mismatch jumps at `schema_version` boundary | FeatureService changed mid-audit; pin the version | Filter the audit to one schema_version |
| Mismatch on a specific `category` or `creator_id` | Dimension SCD2 wrong in the batch job (exercise-02) | Compare `item_dim` as-of and current; re-run with as-of |
| Float mismatch at ~1e-3 scale | NVTabular normalize params drifted between fit and serve | Reload workflow artifact; diff means/stddevs |
| Match rate drops at Feast re-materialization time | Online store overwritten with stale PIT value | Check materialization cursor vs feature TTL |
| `user_last_5_items` differs only in order | List feature compared as set instead of ordered | Fix the comparator; audit real ordering drift separately |

## 3. Validation steps

1. **The audit catches a synthetic bug it is supposed to catch.** Push
   a bad value to the online store for one entity; confirm the audit
   flags that `(entity, feature)` as mismatched the next run.
2. **The audit does not false-alarm on known-correct state.** For a
   fixture where online and offline agree exactly, match rate == 100 %
   and PSI ≈ 0 for every feature.
3. **PSI threshold is calibrated, not copied.** Walk the top-10
   features through a sensitivity test: inject a 1 % distributional
   shift and confirm PSI moves past the alert threshold; inject a
   0.1 % shift and confirm it does not.
4. **Sampling is unbiased.** The sampled 1–10 % of requests must match
   the full-traffic distribution on each entity axis to within a
   reasonable tolerance. If sampling is keyed on `request_id`, confirm
   that hash is uniform.
5. **The alert actually pages.** End-to-end from "injected bad value"
   to "pager fires in staging alertmanager". A parity audit that
   generates a dashboard nobody reads is not an audit.
6. **Playbook links are current.** Each remediation link points at the
   current code or runbook. The playbook rots quickly; it has an owner
   and a quarterly review date.
7. **Schema version transitions are handled.** Two consecutive
   `FeatureService` versions in the log do not break the audit; the
   report separates by version and does not blend them.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Feature log schema includes event_ts + schema_version | Missing / ambiguous | Present but some fields hand-rolled | Schema registered, versioned, `event_timestamp` = request time |
| Offline re-computation uses the *same* FeatureService | Different service | Same service but filter missing | Same service and audit pinned to log's schema_version |
| Comparison handles int/float/list/str correctly | Exact `==` only | Separate dtype paths, no tolerance | Per-dtype matcher, per-feature tolerance from a config |
| Distribution drift (PSI or KS) alongside match rate | Match rate only | PSI computed, thresholds hard-coded | PSI with per-feature thresholds justified by sensitivity test |
| Top-offender slicing | None | Single slice | Hour, cohort, schema_version, category slices |
| SLO + burn-rate alerts | Fixed-threshold alerts | SLO only | SLO + multi-window burn-rate (1 h + 24 h) |
| Remediation playbook | None | Links to code | Per-symptom root cause + first action |
| End-to-end test of the audit itself | None | Synthetic bug caught | Synthetic bug caught *and* known-correct state does not fire |

A reference-quality submission scores **≥ 12/16** with no zero rows.

## 5. Common mistakes

- **Comparing by processing time, not event time.** Joining the
  offline PIT at `event_timestamp = log_write_time` sees a different
  feature value than the ranker saw; the audit appears to find
  mismatches that are really its own clock skew.
- **One global tolerance.** A `1e-5` tolerance is right for a
  normalized float and absurd for a count feature. Per-feature.
- **Fixed-threshold alerts on match rate.** Pages on background noise.
  Use SRE burn-rate rules.
- **Audit sampling biased by entity.** Hashing on `user_id` makes the
  audit blind to specific users. Hash on `request_id` or a stable
  random bit.
- **No schema_version pin.** The audit silently mixes
  `ranker_v1_features` and `ranker_v2_features` rows and flags half
  the rows as mismatched because they reference different features.
- **Ignoring order on list features.** `user_last_5_items` is
  order-significant. A `set`-based matcher hides real ordering drift,
  which matters for the ranker.
- **Comparing without a defaults map.** Online returns `None` on miss;
  offline returns `None` from the join; the ranker turned both into
  `0`. The audit must apply the *same* default on both sides before
  compare.
- **Dashboard with no owner.** Parity audits that nobody owns rot.
  Pick an owner at exercise-01 time; the hierarchy's "owner" column is
  the natural source.
- **No end-to-end test.** The audit is a monitoring system. Monitoring
  systems need their own synthetic tests or they decay silently.

## 6. References

- **Feast — point-in-time joins and online retrieval** (the pair this
  audit compares).
  <https://docs.feast.dev/getting-started/concepts/point-in-time-joins>,
  <https://docs.feast.dev/getting-started/architecture-and-components/overview>
- **Google SRE Workbook — Alerting on SLOs** (burn-rate alerting).
  <https://sre.google/workbook/alerting-on-slos/>
- **NIST AI Risk Management Framework — Measure / Manage.** The
  parity audit is the concrete control that implements "Measure" for
  the training/serving skew risk.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02 Data Poisoning Attack.** Parity divergence
  is both a quality signal and a detection channel for poisoning of
  the online tier.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS — ML Attack Staging: Poison Training Data; Impact: ML
  Intellectual Property Theft / Denial of ML Service.** The parity
  audit's purpose is to detect divergence early enough that the
  downstream staging and impact steps can be interrupted.
  <https://atlas.mitre.org/>
- Mod-103 [exercise-01 — Feature Hierarchy](../exercise-01-feature-hierarchy-authoring-for-one-surface/SOLUTION.md) — the
  defaults, owners, and freshness SLOs this audit measures against.
- Mod-103 [exercise-02 — Batch Features](../exercise-02-batch-features-with-spark-and-nvtabular/SOLUTION.md) — the
  batch tier whose dimension SCD and workflow artifact this audit
  catches regressions on.
- Mod-103 [exercise-03 — Streaming Features](../exercise-03-streaming-features-with-kafka-and-flink/SOLUTION.md) — the
  stream whose watermark and late-event behaviour this audit measures.
- Mod-103 [exercise-04 — Feast PITR](../exercise-04-feast-feature-store-end-to-end-with-point-in-time-correctness/SOLUTION.md) — the
  point-in-time join this audit relies on.
