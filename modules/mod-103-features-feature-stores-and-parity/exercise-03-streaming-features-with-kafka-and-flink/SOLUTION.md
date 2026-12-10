# exercise-03 — Streaming Features with Kafka and Flink — Reference Solution

## 1. Solution overview

This exercise asks the learner to compute the **near-real-time** tier of
the feature hierarchy from
[exercise-01](../exercise-01-feature-hierarchy-authoring-for-one-surface/SOLUTION.md)
using **Apache Kafka** as the event bus and **Apache Flink** as the
stateful stream processor. The target features are the ones the
hierarchy promised under the "near-real-time" freshness contract:

- `user_1h_click_count` — rolling 1-hour window over click events.
- `user_last_5_items` — ordered list of the last 5 items the user
  interacted with.
- `item_1m_impression_count` — rolling 1-minute window over impressions.
- `u_i_has_clicked_this_session` — session-scoped boolean.

A reference-quality submission produces:

1. A Flink job (PyFlink or Java/Scala Table API) that consumes the
   Kafka event topics, computes the features with **event-time**
   semantics and **watermarks**, and writes to the online feature store.
2. A documented policy for **late events**, **out-of-order events**,
   and **exactly-once** delivery.
3. A **testable** topology: at least a unit test for the windowing logic
   on a fixture of event-time records.

The deep pitfalls of streaming features — late events, re-processing,
and online/offline parity against the batch rollups from exercise-02 —
are the parts most worth the learner's time, and they are what the
rubric below actually grades.

## 2. Implementation

### 2.1 Topology

```
   kafka: clicks           kafka: impressions      kafka: session_start
          |                        |                       |
          v                        v                       v
   ┌────────────────────────────────────────────────────────────────┐
   │  Flink job — event time, watermarks = max(event_ts) - 30s      │
   │                                                                │
   │  clicks                                                        │
   │    ├─ keyBy(user_id) → sliding(1h, 1m) → user_1h_click_count   │
   │    ├─ keyBy(user_id) → stateful last-N → user_last_5_items     │
   │    └─ keyBy(user,item,session) → stateful bool → u_i_clicked   │
   │  impressions                                                   │
   │    └─ keyBy(item_id) → tumbling(1m) → item_1m_impression_count │
   └────────────────────────────────────────────────────────────────┘
          |                                           |
          v                                           v
    online store sink (Redis / DynamoDB)        feature log topic
    (idempotent writes keyed by entity)         (for exercise-05)
```

Both sinks matter. The online sink is what the ranker reads. The
feature-log sink is the source of truth exercise-05 compares against
re-computed offline features to audit parity.

### 2.2 Event schemas (illustrative)

Events on each topic are Avro or Protobuf; the fields that matter:

```
click_event
  user_id     int64
  item_id     int64
  session_id  string
  event_ts    timestamp (ms since epoch, UTC, source-of-truth timestamp)
  ingest_ts   timestamp (ms since epoch, set by producer)

impression_event
  user_id     int64
  item_id     int64
  session_id  string
  event_ts    timestamp
  ingest_ts   timestamp
```

Both `event_ts` and `ingest_ts` matter and they are different things.
`event_ts` is *when it happened* and drives windowing and point-in-time
correctness. `ingest_ts` is *when Kafka saw it* and is used only to
measure end-to-end latency.

### 2.3 PyFlink job — sliding 1-hour user click count

```python
# jobs/streaming_features.py
from pyflink.common import Types, WatermarkStrategy, Duration
from pyflink.datastream import StreamExecutionEnvironment
from pyflink.datastream.connectors.kafka import KafkaSource, KafkaOffsetsInitializer
from pyflink.datastream.formats.avro import AvroRowDeserializationSchema
from pyflink.datastream.window import SlidingEventTimeWindows
from pyflink.common.time import Time

def build_env():
    env = StreamExecutionEnvironment.get_execution_environment()
    env.enable_checkpointing(60_000)          # 60s, exactly-once
    env.get_checkpoint_config().set_min_pause_between_checkpoints(30_000)
    env.get_checkpoint_config().set_checkpoint_timeout(5 * 60_000)
    return env

def clicks_source():
    return (KafkaSource.builder()
            .set_bootstrap_servers("kafka:9092")
            .set_topics("clicks.v1")
            .set_group_id("recsys-features-clicks")
            .set_starting_offsets(KafkaOffsetsInitializer.committed_offsets())
            .set_value_only_deserializer(AvroRowDeserializationSchema(schema_str=CLICK_SCHEMA))
            .build())

WM = (WatermarkStrategy
      .for_bounded_out_of_orderness(Duration.of_seconds(30))
      .with_idleness(Duration.of_minutes(1)))

def main():
    env = build_env()
    clicks = env.from_source(clicks_source(), WM, "clicks")

    # user_1h_click_count — 1h sliding, slide 1m
    user_1h = (clicks
               .key_by(lambda e: e["user_id"])
               .window(SlidingEventTimeWindows.of(Time.hours(1), Time.minutes(1)))
               .reduce(lambda a, b: {"user_id": a["user_id"], "count": a["count"] + 1},
                       lambda window, agg: {
                           "user_id": agg["user_id"],
                           "count":   agg["count"],
                           "window_end": window.end,
                       }))

    user_1h.sink_to(online_store_sink("user_1h_click_count"))
    user_1h.sink_to(feature_log_sink("user_1h_click_count"))

    env.execute("recsys-streaming-features")
```

Properties worth defending:

1. **Event-time windowing + bounded-out-of-orderness watermark.** The
   job uses `event_ts` as the time axis, not processing time. A 30 s
   `BoundedOutOfOrderness` watermark tolerates upstream reordering; the
   value should be chosen from measured p99 event-time lag, not a
   guess. The Flink docs have the canonical treatment of watermarks:
   <https://nightlies.apache.org/flink/flink-docs-stable/docs/concepts/time/>.
2. **Allowed lateness vs dropped lateness.** Windows beyond the
   watermark either go to a side-output (`allowedLateness + sideOutput`)
   or are dropped. The job must *pick one* and declare it. Dropped
   events must be counted in a metric so SREs know when the watermark
   tuning is wrong.
3. **Checkpointing for exactly-once.** `enable_checkpointing(60_000)`
   plus a sink that supports transactional writes gives the end-to-end
   exactly-once contract Flink and Kafka together provide. Without it,
   a job restart duplicates events and inflates the counts.
4. **Keyed state scales with key cardinality, not event rate.** The
   `user_last_5_items` state is `O(users × 5 × ~8 B)`. For 100 M users
   that is a few GB, well inside a RocksDB state backend's working set.
   For 10 B users it is not — the writeup should sanity-check this.

### 2.4 Session-scoped boolean — `u_i_has_clicked_this_session`

```python
from pyflink.datastream.functions import KeyedProcessFunction

class SessionClicked(KeyedProcessFunction):
    def open(self, ctx):
        self.state = ctx.get_state(ValueStateDescriptor("clicked", Types.BOOLEAN()))

    def process_element(self, click, ctx):
        self.state.update(True)
        # Expire state 30 minutes after the last click in this session.
        ctx.timer_service().register_event_time_timer(ctx.timestamp() + 30 * 60 * 1000)
        yield {
            "user_id":    click["user_id"],
            "item_id":    click["item_id"],
            "session_id": click["session_id"],
            "value":      True,
            "event_ts":   ctx.timestamp(),
        }

    def on_timer(self, ts, ctx):
        self.state.clear()
```

The `(user_id, item_id, session_id)` keying is deliberate: the state
expires when the session ends, so the state size does not grow
unboundedly with historical interactions. The 30-minute session timeout
must match the session definition used in offline training
(exercise-02), or the two environments will disagree about whether
"this session" is still open — which is the parity bug exercise-05
exists to catch.

### 2.5 Sinks

Two sinks per feature:

1. **Online store sink.** Writes to Redis / DynamoDB / Bigtable keyed by
   the entity ID. The write is **idempotent**: `SET user:12345:f_1h_click 42`
   can be replayed. If the sink is non-idempotent, exactly-once requires
   transactional output (Flink's `TwoPhaseCommitSinkFunction`).
2. **Feature log topic.** The same row, serialised with
   `(entity_id, feature_name, event_ts, value, schema_version)`, written
   to a Kafka topic. Downstream, a Spark batch job lands it in the
   offline store so training sees the same values the ranker served.
   This is the key parity invariant.

### 2.6 Testability

Flink's `MiniClusterWithClientResource` (JVM) or PyFlink's
`DataStream.from_collection` with injected watermarks lets the learner
run the topology on a fixture:

```python
def test_user_1h_window_counts_only_in_window():
    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_parallelism(1)
    fixture = [
        {"user_id": 1, "item_id": 10, "event_ts": 1_000_000},   # t = 0
        {"user_id": 1, "item_id": 11, "event_ts": 1_300_000},   # t = +5m
        {"user_id": 1, "item_id": 12, "event_ts": 5_000_000},   # t = +67m, outside 1h window
    ]
    stream = env.from_collection(fixture, type_info=CLICK_TYPE).assign_timestamps_and_watermarks(WM)
    out = run_pipeline(stream).execute_and_collect(limit=10)
    # The window ending at t = +60m sees events 0 and +5m but not +67m.
    at_60m = [r for r in out if r["window_end"] == 60 * 60 * 1000]
    assert at_60m[0]["count"] == 2
```

## 3. Validation steps

1. **Watermark advances.** With the fixture above, inspect
   `currentWatermark` via the metrics endpoint; it must advance toward
   the event-time of the latest observed event minus the configured
   out-of-orderness. If it is stuck at `Long.MIN_VALUE`, the watermark
   strategy is not firing.
2. **Window-boundary correctness.** For a hand-crafted fixture of
   events at `[t, t+30s, t+1h+1s]`, the 1-hour window closing at `t+1h`
   emits a count of 2, not 3. The unit test enforces this.
3. **Late-event policy enforced.** Emit an event with
   `event_ts = now() - 10 minutes` into a topic whose watermark has
   advanced past that time. Confirm the event lands in the side-output
   or increments the `latenessDropped` metric, per the declared policy.
4. **Restart idempotence.** Kill the job between checkpoints; restart
   from the latest checkpoint. Confirm the online store has the same
   final values it would have had with no restart. Confirm the feature
   log topic has no duplicate `(entity, feature, event_ts)` tuples.
5. **Session boundary matches offline.** Fixture: click at `t`, click at
   `t + 31 min`. The session state must have expired between the two,
   so the second click starts a new session. The session definition
   used in the offline job (exercise-02) must match within a stated
   tolerance.
6. **Online/offline agreement at the event-time boundary.** For an
   event at `event_ts = T`, the online counter at wall-clock `T + 60s`
   must match the offline recomputation of the same feature as of
   `T + 60s`. This is the specific invariant exercise-05 automates.
7. **Backpressure metric is clean under load.** Run the job at
   2× expected peak rate; confirm `busyTimeMsPerSecond` stays below
   900 on every operator. If any operator saturates, scale it out or
   tune state backend memory.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Event-time windowing with watermarks | Processing-time or no watermarks | Watermarks declared but out-of-orderness not justified | Watermarks tuned from measured lag, out-of-orderness documented |
| Late-event policy explicit | Implicit / dropped silently | Dropped with a metric | Side-output + metric + replay plan |
| Exactly-once end-to-end | At-least-once or at-most-once | Checkpointing on, non-transactional sink | Transactional sink or idempotent key design; documented |
| State scope and size reasoned about | Unbounded keyed state | State size mentioned | State size, cardinality, and backend chosen with numbers |
| Session semantics match offline | No session logic | Declared but differs from batch | Shared session timeout constant, tested |
| Parallel online + log sinks | Online only | Log emitted but to a different schema | Both sinks, same schema, same keying |
| Testable topology | No tests | Integration test only | Unit test on windowing with hand-crafted event-time fixture |
| Backpressure and metrics instrumented | None | Flink defaults only | Operator busy time, lateness-drop counter, watermark lag exported |

A reference-quality submission scores **≥ 12/16** with no zero rows.

## 5. Common mistakes

- **Processing-time windows.** Easy to write, impossible to reason
  about once there is replay. Use event-time with watermarks from day
  one. See <https://nightlies.apache.org/flink/flink-docs-stable/docs/concepts/time/>.
- **Watermark set by guessing.** "30 seconds feels fine" is not a
  justification. The watermark bound should be chosen from the measured
  p99 of (ingest_ts - event_ts) on the real topic.
- **Dropped lateness with no metric.** Dropped late events disappear
  into silence; the first symptom is a parity failure in exercise-05.
  Always expose a counter.
- **Enabling checkpointing but using a non-idempotent sink.** This gets
  you at-least-once, not exactly-once. Either make the sink
  transactional or make the write idempotent by key.
- **Keying session state by `(user_id, item_id)` without a session
  bound.** The state grows forever. Add `session_id` to the key or an
  event-time timer that clears the state.
- **Mismatched session timeout between batch and streaming.** The two
  pipelines will agree 99 % of the time; the 1 % is where the parity
  audit catches a real production bug.
- **Unit tests that use processing time.** The whole point of the unit
  test is to pin down event-time semantics. Use `from_collection` with
  an injected watermark, not `Thread.sleep`.
- **One sink, not two.** Without the feature log, there is no training
  data that matches online behaviour, and exercise-05 has nothing to
  compare against.

## 6. References

- **Apache Flink — Concepts: Timely Stream Processing.** Canonical
  treatment of event-time, watermarks, lateness, and windowing.
  <https://nightlies.apache.org/flink/flink-docs-stable/docs/concepts/time/>
- **Apache Flink — Stateful Stream Processing** (keyed state, timers,
  state backends).
  <https://nightlies.apache.org/flink/flink-docs-stable/docs/concepts/stateful-stream-processing/>
- **Apache Flink — End-to-End Exactly-Once with Kafka**, two-phase
  commit sink.
  <https://nightlies.apache.org/flink/flink-docs-stable/docs/connectors/datastream/kafka/>
- **Apache Kafka — Design & Semantics.** Idempotent and transactional
  producer guarantees. <https://kafka.apache.org/documentation/>
- **OWASP ML Top 10 — ML02 Data Poisoning Attack.** The event stream
  this job consumes is directly user-influenced; the late-event and
  backpressure policies here are part of the mitigation surface.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS — ML Attack Staging: Poison Training Data.** The
  feature-log sink is where that poisoned training data would land; the
  parity audit in exercise-05 is the detection step.
  <https://atlas.mitre.org/>
- Mod-103 [exercise-02 — Batch Features](../exercise-02-batch-features-with-spark-and-nvtabular/SOLUTION.md) — the
  batch rollups this job's near-real-time features must be consistent
  with.
- Mod-103 [exercise-05 — Parity Audit](../exercise-05-online-offline-parity-audit-tooling/SOLUTION.md) — the
  audit this job's feature-log sink is designed to feed.
