# exercise-04 — Feast Feature Store End-to-End with Point-in-Time Correctness — Reference Solution

## 1. Solution overview

This exercise asks the learner to wire **[Feast](https://docs.feast.dev/)**
as the feature store that sits between the batch tier
([exercise-02](../exercise-02-batch-features-with-spark-and-nvtabular/SOLUTION.md))
and the streaming tier
([exercise-03](../exercise-03-streaming-features-with-kafka-and-flink/SOLUTION.md))
on one side, and the training and serving code on the other. The
deliverable is an end-to-end Feast repo:

1. **Entity and FeatureView definitions** that match the hierarchy from
   [exercise-01](../exercise-01-feature-hierarchy-authoring-for-one-surface/SOLUTION.md).
2. A **historical feature retrieval** path (`get_historical_features`)
   that performs a **point-in-time join** against the offline store —
   the single most important property to get right.
3. A **materialization** path that pushes online feature values from the
   offline store into the online store at a stated cadence.
4. An **online serving** path (`get_online_features`) that returns the
   feature vector to the ranker in single-digit milliseconds.
5. A **point-in-time correctness harness** that proves the historical
   join does not leak future data.

Feast's own
[point-in-time docs](https://docs.feast.dev/getting-started/concepts/point-in-time-joins)
and
[architecture overview](https://docs.feast.dev/getting-started/architecture-and-components/overview)
are the right companion reading.

## 2. Implementation

### 2.1 Repo layout

```
feature_repo/
  feature_store.yaml          # provider + offline/online store config
  entities.py                 # User, Item entities
  sources.py                  # offline sources (Parquet, BigQuery, Snowflake, ...)
  views/
    user_batch.py             # user_30d_click_count, user_30d_distinct_items
    item_batch.py             # item_30d_ctr
    user_stream.py            # user_1h_click_count (push source)
    item_stream.py            # item_1m_impression_count (push source)
  services.py                 # FeatureService — the ranker-facing contract
  tests/
    test_point_in_time.py
```

### 2.2 `feature_store.yaml`

```yaml
project: recsys_homepage
provider: local                         # or gcp / aws / azure for real deployments
registry: s3://recsys-feast/registry.db
online_store:
  type: redis
  connection_string: redis:6379
offline_store:
  type: file                            # or bigquery / snowflake / redshift
```

In a production-shaped submission `provider: local` is replaced by `gcp`
or `aws` and the offline store is BigQuery / Redshift / Snowflake. The
local setup is the one that actually runs in CI.

### 2.3 Entities and sources

```python
# entities.py
from feast import Entity, ValueType

user = Entity(name="user_id", value_type=ValueType.INT64)
item = Entity(name="item_id", value_type=ValueType.INT64)
```

```python
# sources.py
from feast import FileSource
from feast.data_format import ParquetFormat

user_batch_source = FileSource(
    path="s3://recsys-features/user_30d/",
    event_timestamp_column="dt",
    file_format=ParquetFormat(),
)

item_batch_source = FileSource(
    path="s3://recsys-features/item_30d/",
    event_timestamp_column="dt",
    file_format=ParquetFormat(),
)
```

The `event_timestamp_column` **is** the point-in-time axis. For batch
features produced by the exercise-02 Spark job it is `dt` (the
partition date); for streaming features produced by exercise-03 it is
the event-time `event_ts`. Getting this column wrong is the single most
common cause of point-in-time leakage.

### 2.4 Feature views

```python
# views/user_batch.py
from datetime import timedelta
from feast import FeatureView, Field
from feast.types import Int64, Float32

from entities import user
from sources import user_batch_source

user_30d_fv = FeatureView(
    name="user_30d",
    entities=[user],
    ttl=timedelta(days=2),               # TTL vs batch cadence; see note below
    schema=[
        Field(name="user_30d_click_count", dtype=Int64),
        Field(name="user_30d_distinct_items", dtype=Int64),
    ],
    source=user_batch_source,
    online=True,
)
```

Two levers to defend:

- **`ttl`** governs how far back a point-in-time join will look when a
  row for the entity cannot be found at the exact event timestamp. With
  daily batch, `ttl=2 days` tolerates one missed partition; much larger
  TTLs quietly turn a feature-missing-today into a feature-from-last-
  week without the caller noticing.
- **`online=True`** flags that this view is materialized to the online
  store. Views used only in offline training can be `online=False`.

Streaming features use a **push source** so events arrive from Flink:

```python
# views/user_stream.py
from feast import FeatureView, Field
from feast.data_source import PushSource

user_1h_push = PushSource(
    name="user_1h_push",
    batch_source=user_batch_source,   # used for backfill parity
)

user_1h_fv = FeatureView(
    name="user_1h",
    entities=[user],
    ttl=timedelta(hours=2),
    schema=[Field(name="user_1h_click_count", dtype=Int64)],
    source=user_1h_push,
    online=True,
)
```

The `batch_source` on the `PushSource` is not decoration — it is the
fallback Feast uses when you want to re-materialize history from
offline. If the batch and stream encodings of the same feature diverge,
the re-materialization will quietly produce a different number than
production saw, which is exactly the parity bug exercise-05 catches.

### 2.5 FeatureService — the ranker's contract

```python
# services.py
from feast import FeatureService
from views.user_batch  import user_30d_fv
from views.item_batch  import item_30d_fv
from views.user_stream import user_1h_fv
from views.item_stream import item_1m_fv

homepage_ranker_v1 = FeatureService(
    name="homepage_ranker_v1",
    features=[user_30d_fv, item_30d_fv, user_1h_fv, item_1m_fv],
)
```

The `FeatureService` is the versioned, model-facing contract. When the
model adds a feature, a new service (`homepage_ranker_v2`) is defined;
the old one keeps serving the production model while the new one
backfills and materializes. This is the mechanism that lets the ranker
update its feature set without a lockstep deploy of the pipeline.

### 2.6 Historical retrieval — point-in-time join

```python
# training/make_training_set.py
from feast import FeatureStore
import pandas as pd

fs = FeatureStore(repo_path="feature_repo")

# Entity dataframe: the (entity, as-of-timestamp, label) rows that
# actually drive training. event_timestamp is the model's decision time,
# NOT any later label-collection time.
entity_df = pd.read_parquet("training/labels_homepage.parquet")[
    ["user_id", "item_id", "event_timestamp", "label"]
]

training_df = fs.get_historical_features(
    entity_df=entity_df,
    features=fs.get_feature_service("homepage_ranker_v1"),
).to_df()

training_df.to_parquet("training/joined_homepage_ranker_v1.parquet")
```

What this call does: for each `(user_id, item_id, event_timestamp)`
row in `entity_df`, Feast looks up each referenced feature view and
returns the **latest feature row whose `event_timestamp` ≤ the row's
timestamp and whose `event_timestamp` ≥ row's timestamp − `ttl`**. This
is what point-in-time correctness means in practice. Feast's docs
diagram this at
<https://docs.feast.dev/getting-started/concepts/point-in-time-joins>.

### 2.7 Materialization — offline → online

```bash
# One-shot: push history up to "now" into the online store.
feast materialize-incremental $(date -u +%Y-%m-%dT%H:%M:%S)

# Scheduled: typically a daily job that runs just after the batch
# features land (exercise-02). Streaming views are not re-materialized
# from this path — they are pushed from Flink directly.
```

Materialization reads each online-enabled view's source, finds the
latest row per entity whose `event_timestamp` is ≤ the cutoff, and
writes to the online store. The online store ends up holding, for each
entity, a single "latest" row per feature view.

### 2.8 Online serving

```python
# serving/feature_view.py
from feast import FeatureStore

fs = FeatureStore(repo_path="feature_repo")

def get_features(user_id: int, item_ids: list[int]):
    entity_rows = [{"user_id": user_id, "item_id": i} for i in item_ids]
    return fs.get_online_features(
        features=fs.get_feature_service("homepage_ranker_v1"),
        entity_rows=entity_rows,
    ).to_dict()
```

Properties to pin down in the writeup:

1. **One round-trip to the online store per request.** The ranker calls
   `get_online_features` once with a batch of (user, item) rows. Behind
   the scenes Feast groups by entity and issues a minimal set of
   lookups. One-request-per-item is a p99 latency disaster.
2. **Defaults must match exercise-01.** A new user whose row is not in
   the online store should produce a vector with the default from the
   feature hierarchy, not a `None`. Feast returns `None` for missing
   keys; the thin serving layer here maps those to the agreed defaults.

### 2.9 Point-in-time correctness test

```python
# tests/test_point_in_time.py
import pandas as pd
from feast import FeatureStore
from pandas.testing import assert_frame_equal

FS = FeatureStore(repo_path="feature_repo")

def test_future_rows_do_not_leak():
    # user 1 has features stamped at 2026-06-01, 2026-06-15, 2026-07-01.
    # A training row at 2026-06-20 must see the 2026-06-15 value — never
    # the 2026-07-01 one.
    entity_df = pd.DataFrame([{
        "user_id": 1, "item_id": 99,
        "event_timestamp": pd.Timestamp("2026-06-20", tz="UTC"),
    }])
    got = FS.get_historical_features(
        entity_df=entity_df,
        features=["user_30d:user_30d_click_count"],
    ).to_df()
    assert int(got["user_30d_click_count"].iloc[0]) == 17   # value at 2026-06-15

def test_ttl_boundary():
    # Same user, entity row timestamp 100 days after last feature row.
    # ttl=2 days means the join returns NULL (default applies downstream).
    entity_df = pd.DataFrame([{
        "user_id": 1, "item_id": 99,
        "event_timestamp": pd.Timestamp("2026-10-01", tz="UTC"),
    }])
    got = FS.get_historical_features(
        entity_df=entity_df,
        features=["user_30d:user_30d_click_count"],
    ).to_df()
    assert got["user_30d_click_count"].isna().all()
```

Both tests exist for the same reason: the feature store's job is to
*refuse* to leak future data and to *refuse* to serve a stale value
past the TTL. If either assertion ever fails, the training data is no
longer a faithful replay of what the model saw at serving time.

## 3. Validation steps

1. **`feast apply` is idempotent.** Running it twice must produce no
   diff in the registry. If the registry changes on no-op, the author
   is almost certainly regenerating a timestamp inside a view and
   needs to pin it.
2. **Point-in-time leak test passes on a hand-crafted fixture.** The
   fixture above, or an equivalent — the assertion is that a row at
   `event_timestamp = T` sees the latest feature at `t ≤ T`, never
   `t > T`.
3. **TTL boundary test passes.** A row beyond TTL returns NULL;
   downstream serving applies the exercise-01 default.
4. **Materialization is time-bounded.** `feast materialize-incremental`
   for a 1-hour window finishes within the SLA. A pathological
   implementation will scan all history every run.
5. **Online store matches offline PIT at `now`.** For a sampled set of
   entities, `get_online_features` and
   `get_historical_features(entity_df with event_timestamp=now)` return
   the same values (within the materialization lag). This is the
   smaller, in-store analogue of the parity audit in exercise-05.
6. **Streaming push lands in the online store.** A row pushed via
   `fs.push("user_1h_push", df)` is retrievable via
   `get_online_features` within the stated freshness bound.
7. **FeatureService versioning is enforced.** Removing a feature from
   `homepage_ranker_v1` and running `feast apply` fails or warns — the
   service is a frozen contract, not a mutable list. New features go
   into `homepage_ranker_v2`.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Entities, sources, views mirror exercise-01 hierarchy | Random features | Most features present | Every batch/streaming row from exercise-01 has a view; names match |
| `event_timestamp_column` set correctly on every source | Missing / wrong | Set but not justified | Set, and matches the authoring tier (batch=`dt`, stream=`event_ts`) |
| TTL per view, justified | No TTL | Default TTL everywhere | TTL per view, matching the freshness contract from exercise-01 |
| Point-in-time test fixture | None | Tests existence only | Explicit past/future fixture that would fail under a naive join |
| FeatureService versioning | No service | Service exists but mutated | Immutable `_v1`, new service for new features |
| Materialization pattern documented | Ad-hoc | `materialize-incremental` used | Scheduled incremental + explicit streaming push path |
| Online lookup is batched | One call per item | Batched but entity grouping unclear | Single call per request, entity-grouped, p99 budget stated |
| Defaults applied on online miss | Raw None reaches ranker | Defaults in some code paths | Defaults come from exercise-01 and are applied in one place |

A reference-quality submission scores **≥ 12/16** with no zero rows.

## 5. Common mistakes

- **Wrong `event_timestamp_column`.** Using `ingest_ts` or a label
  timestamp instead of the real event-time silently leaks label data
  into the training features. The point-in-time test above exists to
  catch this.
- **`ttl=None` or multi-year TTL.** With a long TTL, a missing feature
  silently becomes a *stale* feature. The TTL should match the
  freshness contract in exercise-01 plus a small slack for missed
  partitions.
- **Mutating a FeatureService.** A FeatureService is the model's
  contract. Changing it changes the meaning of the model's inputs. New
  features go into a new service.
- **Unbounded entity dataframe into `get_historical_features`.** For
  billions of rows, the join is a distributed Spark job, not a Pandas
  op. Use the offline store's native Spark / BigQuery execution path.
- **Running materialization against the full history every hour.**
  `materialize` scans from the last materialized timestamp forward;
  `materialize-incremental` is the right default. Document the cron.
- **Treating streaming pushes as "free parity".** A push source only
  achieves parity if its `batch_source` can reproduce the same values
  during re-materialization. Audit this in exercise-05.
- **Returning `None` to the ranker.** The ranker should never see a
  raw `None`. Apply the exercise-01 default once, in the thin serving
  shim — not scattered across model code.
- **No test harness in CI.** The point-in-time property is one that
  only matters when it breaks, and it breaks silently. The fixture
  test must run on every commit that touches the feature repo.

## 6. References

- **Feast — concepts, point-in-time joins, architecture.**
  <https://docs.feast.dev/getting-started/concepts/point-in-time-joins>,
  <https://docs.feast.dev/getting-started/architecture-and-components/overview>,
  <https://docs.feast.dev/>
- **Feast — push sources and stream materialization.**
  <https://docs.feast.dev/reference/data-sources/push>
- **NIST AI Risk Management Framework — Measure / Manage.** The TTL,
  default policy, and point-in-time test are the concrete controls
  implementing the "Measure" function for feature quality.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02 Data Poisoning Attack.** The point-in-time
  property defends against training on labels-as-features, which is a
  self-inflicted poisoning mode.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- Mod-103 [exercise-01 — Feature Hierarchy](../exercise-01-feature-hierarchy-authoring-for-one-surface/SOLUTION.md) — the
  freshness contracts and defaults this exercise encodes into Feast.
- Mod-103 [exercise-02 — Batch Features](../exercise-02-batch-features-with-spark-and-nvtabular/SOLUTION.md) — the
  offline source Feast reads.
- Mod-103 [exercise-03 — Streaming Features](../exercise-03-streaming-features-with-kafka-and-flink/SOLUTION.md) — the
  push source Feast's streaming views consume.
- Mod-103 [exercise-05 — Parity Audit](../exercise-05-online-offline-parity-audit-tooling/SOLUTION.md) — the
  audit that sits across the online/offline boundary this exercise
  stands up.
