# exercise-01 — Latency Budget Authoring for a 50 ms Recsys Surface — Reference Solution

## 1. Solution overview

A **latency budget** is a written contract that decomposes an
end-to-end response-time target into per-stage targets, each with
an owner, a measurement point, and a stated behaviour when the
budget is exceeded. "50 ms P99 end-to-end on the recommendation
response" is a *goal*; the budget is what makes that goal
actionable for the engineers who own feature fetch, retrieval,
ranking, and policy.

Three structural choices define the deliverable:

1. **Which percentile is the budget.** A P50 budget is not a
   serving contract — tail users decide churn, and tail latency
   is what wedges onto adjacent SLOs. The default budget
   percentile for user-visible recsys surfaces is **P99 on the
   service entry point**. P95 is acceptable for internal batch;
   P50 is acceptable for cost tracking only.
2. **Which stages are sequential and which are parallel.** A
   naive decomposition sums every stage; a real recsys can fetch
   user and candidate features in parallel with retrieval. The
   budget must explicitly state the dependency graph, because a
   50 ms budget under "add all stages" is a different design than
   under "max of parallel branches, plus the sequential tail".
3. **Which stages shed load and which block.** A late candidate-
   generator that returns `top-K` seeds to the ranker is a
   degraded-quality response, not an outage. A late ranker that
   times out causes an outage. The budget records the **fallback
   behaviour per stage** — timeout value, fallback policy,
   whether the surface responds with a staler cache or 500s.

A reference-quality submission produces:

1. A **stage decomposition diagram** of the serving path from
   ingress through response, labelled with sequential / parallel
   edges.
2. A **budget table** with per-stage P50 / P99 targets, a
   measurement location, an owner, and a fallback behaviour.
3. A **deadline-propagation note** explaining how the remaining
   budget is passed to downstream stages (gRPC deadlines, context
   cancellation) so that a slow upstream does not silently cost
   the ranker its budget.
4. A **validation plan** that proves the budget is meetable at
   target QPS before it is signed.

Related solutions:

- [exercise-02 — TorchRec sharding and warm-start reload](../exercise-02-torchrec-embedding-sharding-and-warm-start-reload/SOLUTION.md)
  — the ranker that consumes most of the budget.
- [exercise-03 — Vespa / FAISS sharded ANN serving](../exercise-03-vespa-or-faiss-sharded-ann-serving/SOLUTION.md)
  — the retrieval stage whose scatter-gather tail is the usual
  budget breaker.
- [exercise-04 — Triton + ONNX serving](../exercise-04-triton-serving-with-batch-aware-latency-plus-onnx-export/SOLUTION.md)
  — the batching dial that trades P50 against P99.
- [exercise-05 — Continuous training and backfill-safe deploy](../exercise-05-continuous-training-and-backfill-safe-deploy-recipe/SOLUTION.md)
  — how model rollouts must not silently shift the budget.
- Mod-103 [exercise-05 — feature-serving parity](../../mod-103-features-feature-stores-and-parity/SOLUTION.md)
  (feature-fetch stage).

## 2. Worked implementation

### 2.1 Stage decomposition

A representative decomposition of a user-facing recsys surface
with a 50 ms P99 end-to-end target:

```
                 ┌─── user-feature fetch (parallel) ────┐
ingress ─┬──────►│                                       ├──► ranker ──► policy / filter ──► serialize ──► egress
         │       └─── retrieval (ANN / candidate gen) ──┘
         │
         └── request validation + routing
```

Dependency edges:

- `ingress → {user-feature-fetch, retrieval}` **in parallel**.
  The ranker depends on both.
- `ranker → policy / filter → serialize → egress` **sequential**.

Candidate features (per-item features for the ranker's input
tensor) are fetched **inside the ranker** at the start of its
stage, batched over the retrieval output, so they are not a
separate parallel branch — they are a sequential sub-step of
"ranker".

### 2.2 Budget table (reference)

Numbers are a reference decomposition for a 50 ms P99 end-to-end
surface on commodity CPU retrieval + single-GPU ranking. They are
the **starting point** for the exercise; the submitter adjusts
them to their actual hardware profile and defends every change in
the write-up.

| Stage | P50 | P99 | Measurement point | Owner | Fallback |
|---|---|---|---|---|---|
| Ingress + request validation | 0.5 ms | 1 ms | LB → app server span | Platform | 400 on malformed, no fallback |
| User-feature fetch (parallel) | 3 ms | 8 ms | feature-store client span | Feature store team | On timeout: use default user vector + flag request `degraded=true` |
| Retrieval / ANN (parallel) | 6 ms | 15 ms | ANN scatter-gather span | Retrieval team | On timeout: fallback to popularity candidates + flag `degraded=true` |
| Candidate-feature fetch (inside ranker) | 4 ms | 10 ms | ranker's feature span | Feature store team | On per-item miss: zero-fill + log; on batch timeout: drop item from slate |
| Ranker inference | 6 ms | 15 ms | model-server span | Ranking team | On timeout: fall back to retrieval-score ordering |
| Policy / business rules / filter | 1 ms | 3 ms | policy span | Policy team | On rule-eval error: apply whitelist-only policy |
| Serialize + egress | 1 ms | 3 ms | response-build span | Platform | None — this must not fail |
| **End-to-end** | **~18 ms** | **~50 ms** | ingress → egress | Service owner | 500 only if ingress/serialize fail |

The P99 column does **not** sum to 50 ms because user-feature
fetch and retrieval are parallel branches. The effective
sequential path at P99 is:

```
ingress (1) + max(user-fetch 8, retrieval 15) + cand-feat (10) + ranker (15) + policy (3) + serialize (3)
= 1 + 15 + 10 + 15 + 3 + 3 = 47 ms  → fits the 50 ms budget with 3 ms slack
```

The 3 ms slack is deliberate. A budget that is engineered to the
wall has no headroom for a cache miss, a GC pause, or a tail
request that falls in the 99.9-th percentile — each of which is
observed in production. Keep 5–10 % slack and document it.

### 2.3 Deadline propagation

Each stage receives a **remaining budget**, not its own static
target. The ingress stamps a deadline on the request
(`context.WithDeadline(ctx, now + 50ms)` in Go or the gRPC
`deadline` header); every downstream stage reads the remaining
time and shortens its own timeout accordingly.

```python
# serving/deadline.py
import time
from contextlib import contextmanager


class Deadline:
    """Monotonic deadline stamped at ingress and propagated downstream.

    Downstream clients call .remaining_ms() and set their RPC
    timeout to min(local_budget, remaining). This is the single
    biggest lever against upstream slowness silently consuming
    downstream budget.
    """

    def __init__(self, budget_ms: float):
        self.start = time.monotonic()
        self.budget_ms = budget_ms

    def remaining_ms(self) -> float:
        elapsed_ms = (time.monotonic() - self.start) * 1000
        return max(0.0, self.budget_ms - elapsed_ms)

    def would_exceed(self, cost_ms: float) -> bool:
        return self.remaining_ms() < cost_ms


@contextmanager
def stage(name: str, dl: Deadline, p99_ms: float):
    """Context manager that records per-stage latency and shed-decisions."""
    t0 = time.monotonic()
    shed = dl.would_exceed(p99_ms * 0.5)  # shed if we can't afford half of the stage's P99
    try:
        yield {"shed": shed, "remaining_ms": dl.remaining_ms()}
    finally:
        dt_ms = (time.monotonic() - t0) * 1000
        # emit span (dt_ms, name, shed, dl.remaining_ms())
```

The budget table above and the `Deadline` object together let
the service answer two questions at request time:

1. "Should I start this stage, or has the budget already been
   consumed upstream?" — the `shed` flag.
2. "What's my remaining time?" — `remaining_ms()`, passed into
   the downstream RPC's timeout.

### 2.4 Parallelism on the pre-ranker branches

The two parallel branches (user-feature fetch and retrieval) are
scheduled with an explicit join:

```python
# serving/pipeline.py
import asyncio

async def pre_ranker(ctx, dl: Deadline):
    # Both branches read the same deadline; neither is allowed to
    # exceed remaining_ms(). The ranker only starts after both
    # settle, so its budget is bounded by the slower branch.
    user_fut = asyncio.create_task(fetch_user_features(ctx, dl))
    retr_fut = asyncio.create_task(retrieve_candidates(ctx, dl))
    user, retr = await asyncio.gather(user_fut, retr_fut, return_exceptions=True)
    return _coerce_or_fallback(user, retr)
```

`return_exceptions=True` is deliberate: one branch failing must
not cancel the other. The join site decides which branch is
critical and which has a fallback.

### 2.5 Load shedding and admission control

The budget is **not** a shape-the-workload-at-request-time
mechanism — it is a shape-the-fleet-at-planning-time mechanism.
Still, three admission-side controls are part of the deliverable:

1. **Queue-time shedding.** If the inbound queue depth in front
   of the service exceeds `queue_ms_threshold = 5 ms`, return
   early with a staler cached response. Queue time is budget
   already spent.
2. **Per-stage circuit breakers.** If a stage's P99 has exceeded
   its budget for N consecutive minutes, circuit-break it to its
   fallback path for that stage until a health signal clears.
3. **Request-level priority classes.** Internal / batch requests
   are tagged lower-priority so the user-facing P99 is protected
   during degraded conditions.

### 2.6 Validation plan (pre-signing)

Before the budget is signed, the submitter runs a **loadtest at
1.3× target QPS** and reports:

- End-to-end P50 / P95 / P99 / P99.9 latency.
- Per-stage P99 latency (from traces), checked against the table.
- Error rate, fallback-trigger rate.
- GC pause distribution for stages on managed runtimes.
- Memory and CPU utilisation (budget is unmeaningful if the
  target hardware is already at 95 % CPU — tail latency will
  blow up at any load increase).

Only when the loadtest numbers match the budget is the budget
*signed*. Signing is a documented hand-off between the service
owner and every stage owner — the budget table becomes an SLO.

## 3. Validation steps

1. **Budget arithmetic matches the parallel-sequential graph.**
   The end-to-end P99 target is the max over the parallel branches
   plus the sum over the sequential tail, not the sum over all
   stages. A submission that sums every column is wrong.
2. **Each stage has an explicit owner.** Un-owned stages are
   SLO-equivalent to un-owned alarms — they will not be fixed.
3. **Each stage has an explicit fallback.** "No fallback" is a
   valid answer for ingress and serialize; for every other stage
   it must be named (retrieval → popularity; user features →
   default vector; ranker → retrieval ordering).
4. **Deadline propagation is implemented, not just described.**
   A loadtest with a synthetic 20 ms stall injected on the
   user-feature branch must show the ranker **shedding** and
   responding in < 50 ms, not blocking and responding in > 70 ms.
5. **Budget has slack.** The sum-under-parallel-join must be ≤
   ~45 ms for a 50 ms P99 budget. Zero slack means a GC pause,
   a page cache miss, or a P99.9 tail will blow the budget.
6. **P99.9 is measured, not inferred from P99.** A tail that is
   dominated by rare events (GC, scheduler pre-emption,
   cross-rack hops) has P99.9 that can be 5–10× P99. The
   submission must report P99.9 even if the SLO is P99.
7. **Tracing granularity.** Every stage in the budget table
   has a named span in the trace. If "retrieval" is one 15 ms
   span with no sub-spans, the budget can be met but the next
   regression will be unattributable.
8. **Measurement point is the service boundary, not the client.**
   Client-side latency includes the network and is not what the
   budget contracts on. The budget is measured at the service
   ingress and egress.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Stage decomposition with parallel vs sequential edges | Flat list | Decomposition without edges | Diagram with explicit edges and join sites |
| Budget table with P50 and P99 per stage | P50 only, or no P99 | P99 only | Both percentiles, measurement point, owner, fallback |
| Deadline propagation design | No deadlines | Deadlines described | Deadlines implemented in code with worked example |
| Fallback per stage | Unspecified | Some stages | Every stage, including "no fallback" where appropriate |
| Parallel-branch join correctness | Sequential sum | Correct join described | Correct join + exception-safe gather |
| Slack / headroom in the budget | 0 % or > 20 % | Some slack, undocumented | 5–10 % slack, documented |
| Load shedding / admission control | None | Mentioned | Queue-time shed + circuit breakers + priority classes |
| Validation / loadtest plan | None | Described only | Executed at 1.3× target QPS with reported numbers |
| P99.9 reported | No | P99 only | P99 and P99.9 both reported |
| Hand-off / signing process | Not described | One sentence | Owners sign SLO, breach triggers named reviews |

A reference-quality submission scores **≥ 14/20** with no zero
rows.

## 5. Common mistakes

- **Budgeting on P50.** P50 is a cost metric, not a user-facing
  SLO. The budget percentile must match the surface's actual SLO
  (P99 for user-facing, P95 for internal batch, P50 for cost
  reports only).
- **Summing parallel branches.** The join site's cost is `max`,
  not `sum`. Treating them as sum reserves budget that the
  pipeline never uses and leaves the sequential tail
  under-budgeted.
- **No deadline propagation.** Every stage sets its own 10 ms
  timeout, upstream burns 30 ms, ranker still waits 10 ms, and
  the response is late. Deadline on the request, not timeouts
  per stage.
- **Zero slack.** A budget engineered to the wall is a budget
  that will be breached by the first GC pause or cache miss. The
  5–10 % slack line is deliberate.
- **Un-owned stages.** An SLO with no owner cannot be enforced.
  Every stage must map to a team that can be paged on breach.
- **Silent degradation.** A fallback that fires without marking
  the response `degraded=true` makes the model team think a bad
  model is a bad budget. Tag every degraded response.
- **"Load shedding = turning off traffic".** Shedding is *moving
  the traffic to a cheaper path*, not dropping it. Return the
  staler cached response or the popularity fallback.
- **Measuring at the client.** The budget contracts on what the
  service controls. Client-side latency includes network RTT and
  the client's own JS / native work and is not the right
  measurement point.
- **Not re-running the loadtest when the ranker changes.** A new
  ranker that is 20 % slower silently pushes the ranker stage
  from 15 ms P99 to 18 ms P99 and eats the slack without
  tripping an alarm. Every model rollout re-runs the loadtest —
  see [exercise-05](../exercise-05-continuous-training-and-backfill-safe-deploy-recipe/SOLUTION.md).

## 6. References

- **Dean, J., Barroso, L. A.** "The Tail at Scale." *Communications
  of the ACM*, 56(2), 2013. The foundational paper on why P99 and
  P99.9 are the right latency targets for user-facing services and
  how parallel fan-out amplifies tail latency.
  <https://research.google/pubs/the-tail-at-scale/>
- **Google SRE Book.** "Service Level Objectives" (Ch. 4) and
  "Addressing Cascading Failures" (Ch. 22). The canonical treatment
  of SLO decomposition, error budgets, load shedding, and deadline
  propagation. <https://sre.google/sre-book/service-level-objectives/>
- **gRPC "Deadlines".** The reference semantic for deadline
  propagation across RPC boundaries used throughout this solution.
  <https://grpc.io/blog/deadlines/>
- **OpenTelemetry Tracing Specification.** The standard span model
  the per-stage measurement in the budget table assumes.
  <https://opentelemetry.io/docs/specs/otel/trace/>
- **OWASP Machine Learning Security Top 10.** `ML05 Model Theft`
  and `ML07 Transfer Learning Attack` intersect with the serving
  path — an under-budgeted stage that silently falls back reveals
  model behaviour under probing.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** `AML.T0024 Exfiltration via ML Inference API`
  — latency side-channels (including fallback-triggered timing
  shifts) are a documented exfiltration vector. The budget must
  not leak which fallback fired via response-time signal.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** The Manage function's
  "monitoring and metrics for AI system performance" maps to the
  budget table being treated as an SLO with named owners and a
  loadtest that gates sign-off.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-103 [exercise-05 — feature-serving parity](../../mod-103-features-feature-stores-and-parity/) —
  the feature-fetch stage whose P99 lives in this budget.
- [exercise-03 — Vespa / FAISS sharded ANN serving](../exercise-03-vespa-or-faiss-sharded-ann-serving/SOLUTION.md)
  — the retrieval stage in the parallel pre-ranker branch.
- [exercise-04 — Triton + ONNX serving](../exercise-04-triton-serving-with-batch-aware-latency-plus-onnx-export/SOLUTION.md)
  — the ranker-inference stage this budget allocates 15 ms to at P99.
