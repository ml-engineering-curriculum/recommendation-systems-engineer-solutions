# exercise-02 — Batch Features with Spark and NVTabular — Reference Solution

## 1. Solution overview

This exercise asks the learner to compute a representative set of **batch
features** for the surface designed in
[exercise-01](../exercise-01-feature-hierarchy-authoring-for-one-surface/SOLUTION.md),
using **Apache Spark** for the aggregation step and **NVIDIA NVTabular**
for the model-facing preprocessing step. The two tools do different jobs
and both are needed for a reference-quality pipeline:

- **Spark** owns the *aggregation* and the *historical point-in-time
  snapshot* — joining event logs against entity dimensions and emitting
  partitioned Parquet into the offline feature store. Spark is the right
  tool because the input is terabytes of events sitting in object
  storage and the operation is a wide groupBy + window.
- **NVTabular** (part of NVIDIA Merlin — see <https://github.com/NVIDIA-Merlin/NVTabular>)
  owns the *per-example preprocessing* — categorify, fill-missing,
  normalize, bucketize, list features — emitted as training-ready
  Parquet (and optionally compiled to a `nvt.Workflow` artifact that is
  then applied online). NVTabular is the right tool because the per-row
  transforms it ships are the same ones the recsys deep-ranking models
  in later modules expect, and because the workflow object makes the
  **exact same transforms** available at inference time — which is the
  parity property exercise-05 audits.

A reference-quality submission produces:

1. A Spark job that reads raw event logs and dimension tables and writes
   partitioned Parquet aggregates to the offline store.
2. An NVTabular workflow that loads those aggregates, applies categorify
   / fill-missing / normalize / log-transform, and emits training
   Parquet plus a persisted `workflow.pkl` artifact.
3. A correctness harness: schema checks, null-rate checks, an idempotent
   backfill test, and a point-in-time assertion against a tiny fixture.

## 2. Implementation

### 2.1 Pipeline shape

```
   raw events (clicks, impressions, dwell)       dimensions (user, item)
            |                                              |
            v                                              v
    ┌─────────────────────────────────────────────────────────────┐
    │              Spark aggregation (this exercise)              │
    │   groupBy(user, day) → user daily rollups                   │
    │   groupBy(item, day) → item daily rollups                   │
    │   groupBy(user, item, day) → cross daily rollups            │
    │                                                             │
    │   output: offline/features/<view>/dt=<date>/*.parquet       │
    └─────────────────────────────────────────────────────────────┘
            |
            v
    ┌─────────────────────────────────────────────────────────────┐
    │          NVTabular workflow (this exercise)                 │
    │   Categorify(user_id, item_id, category)                    │
    │   FillMissing(count_features, fill=0)                       │
    │   Normalize(count_features)                                 │
    │   LogOp(count_features)                                     │
    │                                                             │
    │   output: training/parquet/ + workflow.pkl                  │
    └─────────────────────────────────────────────────────────────┘
```

### 2.2 Input schema (illustrative local context)

```
events (one row per interaction)
  event_ts         timestamp   UTC
  user_id          int64
  item_id          int64
  surface          string      "homepage_feed"
  event_type       string      "click" | "impression" | "dwell"
  dwell_ms         int32       null for click/impression

user_dim
  user_id          int64
  profile_age_bucket string
  signup_date      date

item_dim
  item_id          int64
  category         string
  creator_id       int64
  created_at       timestamp
```

### 2.3 Spark job — daily rollups with a defensive partition pattern

```python
# jobs/batch_features_daily.py
from pyspark.sql import SparkSession, functions as F, Window

def build_user_daily(events, run_date):
    return (
        events.filter(F.col("dt") == run_date)                                # pushdown on partition
              .groupBy("user_id")
              .agg(
                  F.sum(F.when(F.col("event_type") == "click", 1).otherwise(0)).alias("click_count"),
                  F.sum(F.when(F.col("event_type") == "impression", 1).otherwise(0)).alias("impression_count"),
                  F.sum("dwell_ms").alias("dwell_ms_sum"),
              )
              .withColumn("dt", F.lit(run_date))
    )

def build_user_30d(events, run_date):
    # 30-day window including run_date itself
    window_start = F.date_sub(F.lit(run_date), 29)
    scoped = events.filter((F.col("dt") >= window_start) & (F.col("dt") <= F.lit(run_date)))
    return (
        scoped.groupBy("user_id")
              .agg(
                  F.sum(F.when(F.col("event_type") == "click", 1).otherwise(0)).alias("user_30d_click_count"),
                  F.countDistinct("item_id").alias("user_30d_distinct_items"),
              )
              .withColumn("dt", F.lit(run_date))
    )

def build_item_30d(events, run_date):
    window_start = F.date_sub(F.lit(run_date), 29)
    scoped = events.filter((F.col("dt") >= window_start) & (F.col("dt") <= F.lit(run_date)))
    agg = (scoped.groupBy("item_id")
                 .agg(
                     F.sum(F.when(F.col("event_type") == "click", 1).otherwise(0)).alias("clicks"),
                     F.sum(F.when(F.col("event_type") == "impression", 1).otherwise(0)).alias("impressions"),
                 ))
    # Smooth with a global prior to keep CTR stable on cold items.
    global_clicks     = agg.agg(F.sum("clicks")).first()[0] or 0
    global_impressions = agg.agg(F.sum("impressions")).first()[0] or 0
    prior = (global_clicks + 1.0) / (global_impressions + 10.0)
    alpha = 10.0  # pseudo-count strength; document this
    return (
        agg.withColumn("item_30d_ctr",
                       (F.col("clicks") + alpha * prior) / (F.col("impressions") + alpha))
           .withColumn("dt", F.lit(run_date))
    )

def main(spark, run_date, events_path, out_root):
    events = spark.read.parquet(events_path)   # partitioned by dt
    user_daily  = build_user_daily(events,  run_date)
    user_30d    = build_user_30d(events,    run_date)
    item_30d    = build_item_30d(events,    run_date)

    (user_daily
       .write.mode("overwrite")
       .partitionBy("dt")
       .parquet(f"{out_root}/user_daily"))
    (user_30d
       .write.mode("overwrite")
       .partitionBy("dt")
       .parquet(f"{out_root}/user_30d"))
    (item_30d
       .write.mode("overwrite")
       .partitionBy("dt")
       .parquet(f"{out_root}/item_30d"))
```

Properties worth defending in the writeup:

1. **Idempotence by partition.** Each run writes exactly one `dt=<date>`
   partition with `mode="overwrite"`. Re-running the same `run_date`
   yields a byte-identical partition. Downstream readers filter by `dt`
   and never see a half-written state.
2. **Point-in-time correctness at the batch boundary.** `build_user_30d`
   uses *only* events strictly before or at `run_date`. Nothing from
   `dt > run_date` can leak into a feature stamped `dt = run_date`. This
   is the batch-layer analogue of the point-in-time join Feast enforces
   in exercise-04.
3. **Smoothing with a prior, documented.** `item_30d_ctr` is
   `(clicks + α·prior) / (impressions + α)` with `α = 10` and a global
   CTR prior. The exercise-01 hierarchy already committed to storing
   this as a float (not raw `clicks`/`impressions`), so the prior lives
   inside the Spark job and is version-controlled.
4. **No `collect()` on event-scale data.** The two `agg(...).first()`
   calls pull down a single scalar each. Avoid the common anti-pattern
   of `df.collect()` to compute a prior in Python.

### 2.4 NVTabular workflow — per-row preprocessing

The NVTabular workflow is the artifact the training pipeline and the
online feature view both load. Making it a single serialised object is
what the exercise-05 parity audit will later test against.

```python
# jobs/nvt_workflow.py
import nvtabular as nvt
from nvtabular import ops

CATEGORICAL = ["user_id", "item_id", "category", "creator_id"]
COUNT_COLS  = ["user_30d_click_count",
               "user_30d_distinct_items",
               "item_30d_ctr"]
LABEL_COL   = ["label"]

def build_workflow():
    cat     = CATEGORICAL >> ops.Categorify(freq_threshold=5, max_size=10_000_000)
    counts  = COUNT_COLS  >> ops.FillMissing(fill_val=0) \
                          >> ops.LogOp() \
                          >> ops.Normalize()
    return nvt.Workflow(cat + counts + LABEL_COL)

def fit_and_transform(wf, train_dataset, out_path):
    wf.fit(train_dataset)
    wf.transform(train_dataset).to_parquet(out_path,
                                           out_files_per_proc=4,
                                           shuffle=nvt.io.Shuffle.PER_PARTITION)
    wf.save("artifacts/workflow")   # directory with workflow.pkl + schema
```

Properties worth defending:

1. **`freq_threshold` on Categorify.** Categories seen fewer than 5
   times in the training window collapse to a shared `OOV` bucket. This
   bounds the embedding-table growth across retrains. Document the
   threshold; see
   [NVTabular Categorify docs](https://nvidia-merlin.github.io/NVTabular/).
2. **`LogOp` before `Normalize` for counts.** Raw click counts are
   heavy-tailed. Normalizing a heavy-tailed feature pushes the median
   near zero and makes gradients unstable. Log first, normalize second.
3. **Fit on train only.** `wf.fit` learns the categorify vocabularies
   and the normalize means/stddevs from the training partition only.
   Transforming validation and test with the *fit* workflow is what
   prevents leakage. Re-fitting on each new split is a silent bug.
4. **Persist the workflow.** `wf.save(...)` is what lets the online
   feature view reload the same transforms. The exercise-05 parity
   tooling loads this artifact and runs it against logged production
   feature values to detect drift.

### 2.5 Backfill pattern

A minimum-viable backfill script wraps the Spark job in a date loop and
uses the same `mode="overwrite"` per partition. Important details:

```python
# jobs/backfill.py
from datetime import date, timedelta

def daterange(start, end):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)

def backfill(spark, start, end, events_path, out_root):
    for d in daterange(start, end):
        iso = d.isoformat()
        main(spark, iso, events_path, out_root)
```

Backfill-specific risks the learner should write down:

- **Retroactive dimension changes.** If `item_dim.category` was
  corrected yesterday, re-running yesterday's partition will produce a
  different answer than the one the model trained on. The job must join
  against the dimension *as of* `run_date` (SCD2) or the writeup must
  explicitly say "we backfill with current dimensions".
- **Window straddles backfill start.** `build_user_30d` with
  `run_date = start` only sees 30 days back if those partitions exist.
  Backfilling 60 days and claiming the first 29 are "30-day" counts is
  a common quiet bug.

## 3. Validation steps

A learner can verify their implementation against this sequence.

1. **Schema and partitioning check.** Read the output directory with
   `spark.read.parquet(...).printSchema()` and `.inputFiles()`; confirm
   `dt` is a partition column and every row has a non-null
   `user_id`/`item_id`.
2. **Null-rate budget per column.** For every column in the feature
   inventory from exercise-01, compute `null_rate = count(null) / count`.
   Assert `null_rate < budget` where the budget is the exercise-01
   default policy (typically 0 for count features, ≤ 1 % for joined
   dimensions).
3. **Idempotent re-run.** Run the job twice for the same `run_date`;
   `diff` the two outputs with a Parquet-aware tool (`parquet-tools cat`
   or a `spark.read.parquet(...).subtract(...)` with count == 0).
4. **Point-in-time assertion.** With a fixture of 3 events at
   `2026-06-01`, `2026-06-15`, `2026-07-05`, run the job for
   `run_date = 2026-06-30`. Assert the `2026-07-05` event does not
   appear in any count.
5. **Smoothing spot-check.** For an item with `impressions = 0`, assert
   `item_30d_ctr` equals the global prior (within float tolerance), not
   `0/0 = NaN`.
6. **NVTabular refit determinism.** `fit` twice on the same training
   partition with the same seed — categorify vocabularies and normalize
   means/stddevs must match. Nondeterminism here means the artifact is
   not reproducible and parity in exercise-05 will not hold.
7. **NVTabular schema matches Spark output.** Load `workflow/schema.pbtxt`
   (NVTabular writes a schema alongside the workflow). Every column
   referenced in the workflow must exist in the Spark output with the
   same dtype.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Spark aggregates emit partitioned Parquet | Single file, no partition | Partitioned but overwrite mode unsafe | `partitionBy("dt")`, `mode="overwrite"` on the partition only |
| Point-in-time safe at the batch boundary | Future events leak | Filter on `dt` only, no window end | Window has both ends; test fixture asserts the property |
| Smoothing / prior for ratio features | Raw `clicks / impressions`, divide-by-zero | Smoothing applied but undocumented | Pseudo-count smoothing with `α` and prior in config |
| Idempotent re-run | Produces different rows each run | Idempotent-ish, hard to test | Byte-identical partition on re-run; test demonstrates it |
| NVTabular workflow is a persisted artifact | No workflow or inline transforms only | Workflow built but not saved | `workflow.save(...)` and schema persisted alongside |
| `fit` only on training partition | Fit on full data | Fit scope unclear | Explicitly fits on train; transforms val/test with the fit workflow |
| Backfill handles dimension SCD | Joins "current" dimension silently | Documented limitation | SCD2 join at `run_date` or explicit "current-dim" contract |
| Null-rate and schema checks in the test harness | None | Schema only | Schema + per-column null-rate budgets wired into CI |

A reference-quality submission scores **≥ 12/16** with no zero rows.

## 5. Common mistakes

- **Writing without `partitionBy`.** A single Parquet directory with no
  partition column means every downstream reader scans the whole feature
  history. Partition by `dt` from day one.
- **Overwriting the whole directory.** `mode="overwrite"` on the
  *root path* deletes history. Overwrite the *partition* only — Spark
  supports this with `spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")`.
- **`countDistinct` as the default aggregate.** HyperLogLog
  (`approx_count_distinct`) is almost always what is actually wanted;
  exact distinct over tens of millions of rows per group blows up the
  shuffle. Decide and document which one, per feature.
- **Computing CTR with `clicks / impressions`.** Divide-by-zero on new
  items. Smooth with a prior.
- **Fitting NVTabular on the union of train+val.** This is the
  categorify analogue of fitting a model on test — the categorify
  vocabulary learns IDs that the real deployment would never have seen
  during training.
- **No workflow artifact.** If the NVTabular transforms only exist
  inside the training job, there is no artifact to apply at inference
  and no way to audit online/offline parity in exercise-05.
- **Backfilling without the dimension-as-of concern.** The job appears
  to work and the feature values are *wrong* in a way that only shows
  up when the model regresses and the oncall tries to compare training
  data against reality.
- **Treating ratio features as "stored raw".** If exercise-01 committed
  to storing `clicks` and `impressions` separately with the ratio
  computed in a shared view, the Spark job must honour that contract.
  Shipping a pre-computed `item_30d_ctr` without the raw counters hides
  the smoothing choice.

## 6. References

- **Apache Spark** — SQL & DataFrames programming guide.
  <https://spark.apache.org/docs/latest/sql-programming-guide.html>
- **NVIDIA Merlin / NVTabular** — official docs for `Workflow`,
  `Categorify`, `FillMissing`, `LogOp`, `Normalize`, schema
  persistence. <https://nvidia-merlin.github.io/NVTabular/> and
  <https://github.com/NVIDIA-Merlin/NVTabular>
- **NIST AI RMF — Measure function** — data-quality and provenance
  controls that this exercise operationalises via the null-rate and
  schema checks. <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02 Data Poisoning Attack** — motivates the
  idempotent re-run property and the dimension-SCD discipline, since a
  silent dimension overwrite is one attacker-controlled path to
  poisoning training data.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- Mod-103 [exercise-01 — Feature Hierarchy](../exercise-01-feature-hierarchy-authoring-for-one-surface/SOLUTION.md) — this
  job implements the batch-daily tier of that hierarchy.
- Mod-103 [exercise-04 — Feast PITR](../exercise-04-feast-feature-store-end-to-end-with-point-in-time-correctness/SOLUTION.md) — the
  offline store this job writes to is the one Feast reads.
- Mod-103 [exercise-05 — Parity Audit](../exercise-05-online-offline-parity-audit-tooling/SOLUTION.md) — the
  NVTabular workflow artifact this job emits is the artifact the parity
  audit reloads.
