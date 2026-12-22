# exercise-03 — Vespa or FAISS Sharded ANN Serving — Reference Solution

## 1. Solution overview

Candidate generation at industrial scale is almost always an
**approximate nearest-neighbour (ANN)** search over a tens-to-
hundreds-of-millions-row item embedding space. A single node
can hold a few tens of millions of vectors in memory with
compressed indexes; beyond that, the index is **sharded**
across nodes and queries are **scatter-gathered** — fanned out
to every shard in parallel, then merged at a coordinator.

Two engines dominate the open-source practitioner choice:

- **FAISS** (`facebookresearch/faiss`) — a vector library with
  quantised indexes (IVF-PQ, HNSW, OPQ, ScaNN-style IVF+Flat
  reranking). The library ships index types; the sharding and
  scatter-gather are the serving author's responsibility.
- **Vespa** (`vespa-engine/vespa`) — a full serving platform
  with a built-in content cluster, grouping / sharding, tensor
  fields, nearest-neighbour operator, and query dispatchers. The
  sharding is declarative; the author owns the schema and the
  rank profile.

Three structural choices define the deliverable:

1. **Which index type.** IVF-PQ compresses heavily (small
   memory, lossy); HNSW is memory-hungry (graph) and higher
   quality at a given latency budget; a two-stage IVF-Flat +
   rerank is the standard quality-tuned choice. State the
   choice and its recall-at-latency trade-off.
2. **Which sharding strategy.** Random assignment of rows to
   shards gives uniform load but sacrifices quality (the top-K
   over the full corpus is strictly better than the merge of
   top-K per shard when shards are not independent). Semantic
   sharding (e.g., by cluster) is quality-preserving but causes
   load imbalance. State and defend the choice.
3. **Which merge rule.** Each shard returns its local top-K;
   the coordinator reads `S × K` candidates and keeps the top-K
   over all. Over-fetch per shard is the standard tail-recall
   fix — `K' = K + margin` per shard.

A reference-quality submission produces:

1. A **schema** (Vespa) or **index + loader** (FAISS) for a
   non-trivial corpus (10M–100M vectors).
2. A **sharding configuration** that names the strategy, the
   number of shards, the fan-out, and the per-shard over-fetch.
3. A **scatter-gather query path** (Vespa dispatcher or a
   FAISS `IndexShards` / custom proxy).
4. A **recall@K vs. latency** evaluation on a held-out query
   set with a ground-truth brute-force baseline.
5. A **validation protocol** against known failure modes
   (shard skew, cold-shard tail, re-index safety).

Related solutions:

- [exercise-01 — Latency budget authoring](../exercise-01-latency-budget-authoring-for-a-50ms-recsys-surface/SOLUTION.md)
  — retrieval occupies the 15 ms P99 parallel branch; scatter-
  gather tail is the usual breaker.
- [exercise-04 — Triton + ONNX serving](../exercise-04-triton-serving-with-batch-aware-latency-plus-onnx-export/SOLUTION.md)
  — the ranker that consumes the ANN output.
- Mod-104 [exercise-03 — HNSW and IVF-PQ](../../mod-104-candidate-generation-and-ann-retrieval/)
  — the index-type / recall-at-latency curves this exercise
  deploys.

## 2. Worked implementation (two parallel tracks)

Pick one track. Each is complete; both satisfy the exercise.

### Track A — FAISS with custom scatter-gather

#### A.1 Build a sharded IVF-PQ index

```python
# faiss_shards/build.py
import numpy as np
import faiss

DIM = 128
NLIST = 4096      # IVF cells
M = 32            # PQ subquantizers (DIM % M == 0)
NBITS = 8         # bits per subquantizer code
N_SHARDS = 8


def build_shard(xb: np.ndarray, shard_id: int, path: str, train_sample_size: int = 1_000_000):
    """Build one IVF-PQ shard.

    Each shard is trained independently on a random sample of its own rows.
    This is a deliberate choice; the alternative (shared quantizer across all
    shards) is covered in section 2.4.
    """
    assert xb.dtype == np.float32
    quantizer = faiss.IndexFlatIP(DIM)  # inner-product cells
    index = faiss.IndexIVFPQ(quantizer, DIM, NLIST, M, NBITS)
    index.metric_type = faiss.METRIC_INNER_PRODUCT

    # Train on a random subset (full training is expensive, unnecessary).
    train_idx = np.random.default_rng(shard_id).choice(
        len(xb), size=min(len(xb), train_sample_size), replace=False)
    index.train(xb[train_idx])
    index.add_with_ids(xb, np.arange(len(xb), dtype="int64"))

    # nprobe is a per-shard tuning knob; defer to section 2.5.
    index.nprobe = 16

    faiss.write_index(index, path)
```

#### A.2 Shard assignment

```python
# faiss_shards/assign.py
import numpy as np


def assign_random(ids: np.ndarray, n_shards: int, seed: int = 0) -> np.ndarray:
    """Uniform random assignment — balanced load, worst quality under merge."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_shards, size=len(ids))


def assign_by_cluster(xb: np.ndarray, n_shards: int,
                      kmeans_iters: int = 20, seed: int = 0) -> np.ndarray:
    """Semantic sharding: k-means on embeddings, one centroid per shard.

    Quality-preserving under scatter-gather because near neighbours tend to
    live in the same shard and the global top-K is more likely to be found
    in a small number of shards. Load imbalance is proportional to cluster
    size imbalance — monitor and reshard if any shard exceeds 1.5× mean.
    """
    km = faiss.Kmeans(xb.shape[1], n_shards, niter=kmeans_iters, seed=seed)
    km.train(xb.astype("float32"))
    _, I = km.index.search(xb.astype("float32"), 1)
    return I.reshape(-1).astype("int64")


def assign_by_hash(ids: np.ndarray, n_shards: int) -> np.ndarray:
    """Deterministic hash-based assignment — the default choice.

    Combines load balance with stability across rebuilds: the same item_id
    lands on the same shard every time. Semantic sharding only pays off when
    quality loss under random is large enough to justify the imbalance.
    """
    return (ids.astype("int64") % n_shards)
```

Three strategies, three contracts:

| Strategy | Load balance | Quality | Stability |
|---|---|---|---|
| Random | Uniform | Worst (near neighbours scattered) | Changes every reshard |
| Hash | Uniform | Equivalent to random | Stable across rebuilds |
| Semantic (k-means) | Imbalanced | Best (neighbours co-located) | Changes if clusters change |

Default: **hash**. Semantic is a quality-tuning move, not a
default, and is used only if measured recall@K under hash /
random is below target.

#### A.3 Scatter-gather proxy

```python
# faiss_shards/proxy.py
import asyncio
import heapq
import numpy as np


class ShardClient:
    def __init__(self, shard_id: int, index_path: str):
        import faiss
        self.shard_id = shard_id
        self.index = faiss.read_index(index_path)

    def search(self, q: np.ndarray, k: int):
        D, I = self.index.search(q, k)
        return D, I


class ScatterGather:
    def __init__(self, shards: list[ShardClient], over_fetch: int = 32):
        self.shards = shards
        self.over_fetch = over_fetch  # per-shard extra margin on top of K

    async def query(self, q: np.ndarray, k: int, timeout_ms: float = 12.0):
        per_shard_k = k + self.over_fetch

        async def one(shard):
            # Each shard gets the SAME deadline; late shards are dropped.
            return await asyncio.wait_for(
                asyncio.to_thread(shard.search, q, per_shard_k),
                timeout=timeout_ms / 1000.0,
            )

        results = await asyncio.gather(*(one(s) for s in self.shards),
                                       return_exceptions=True)

        # Merge: inner-product metric → larger is better. Heap over negatives
        # so heapq's min-heap gives us the largest.
        heap = []
        for res in results:
            if isinstance(res, Exception):
                continue  # shard timeout; mark response degraded upstream
            D, I = res
            for d, i in zip(D[0], I[0]):
                if i == -1:  # faiss sentinel for "no more results"
                    continue
                heapq.heappush(heap, (float(d), int(i)))
                if len(heap) > k:
                    heapq.heappop(heap)

        merged = sorted(heap, key=lambda x: -x[0])
        return merged  # [(score, item_id), ...]
```

Two choices to defend:

- **`over_fetch`.** If every shard returns exactly K, the merged
  top-K is biased toward whichever shard had more of the true
  top-K. Over-fetch per shard (reference: `over_fetch = 2K` is
  the IR default; smaller is fine if measured recall is
  acceptable).
- **Exception-safe gather.** A timed-out shard is dropped and
  the response is flagged `degraded=true`. The retrieval branch
  cannot cancel other shards or fail the request; see the
  budget contract in
  [exercise-01](../exercise-01-latency-budget-authoring-for-a-50ms-recsys-surface/SOLUTION.md).

### Track B — Vespa with declarative sharding

Vespa models the same pattern declaratively. The submission ships
a schema, a services.xml with a content cluster of N nodes, and a
rank profile.

#### B.1 Schema

```sdl
# schemas/item.sd
schema item {
    document item {
        field item_id type long {
            indexing: attribute | summary
        }
        field title type string {
            indexing: index | summary
        }
        field embedding type tensor<float>(x[128]) {
            indexing: attribute | index
            attribute {
                distance-metric: innerproduct
            }
            index {
                hnsw {
                    max-links-per-node: 16
                    neighbors-to-explore-at-insert: 200
                }
            }
        }
    }

    rank-profile ann_retrieval {
        inputs {
            query(q) tensor<float>(x[128])
        }
        first-phase {
            expression: closeness(field, embedding)
        }
        match-features: closeness(field, embedding)
    }
}
```

#### B.2 services.xml (shard count = content node count)

```xml
<services version="1.0">
  <container id="query" version="1.0">
    <search />
    <document-api />
  </container>

  <content id="items" version="1.0">
    <redundancy>2</redundancy>
    <documents>
      <document type="item" mode="index" />
    </documents>
    <nodes>
      <!-- 8 content nodes → 8 shards; Vespa distributes documents
           uniformly across nodes via its bucket space. -->
      <node distribution-key="0" hostalias="node0" />
      <node distribution-key="1" hostalias="node1" />
      <node distribution-key="2" hostalias="node2" />
      <node distribution-key="3" hostalias="node3" />
      <node distribution-key="4" hostalias="node4" />
      <node distribution-key="5" hostalias="node5" />
      <node distribution-key="6" hostalias="node6" />
      <node distribution-key="7" hostalias="node7" />
    </nodes>
  </content>
</services>
```

#### B.3 Query

```json
{
  "yql": "select item_id, title from item where {targetHits: 100}nearestNeighbor(embedding, q)",
  "input.query(q)": "[0.12, -0.03, ...]",
  "ranking.profile": "ann_retrieval",
  "hits": 100,
  "timeout": "12ms"
}
```

Vespa's dispatcher automatically scatter-gathers over the
content nodes, merges by the `first-phase` score, and returns
`hits` results. `targetHits` is Vespa's equivalent of
per-shard `K + over_fetch`; raising it improves recall at the
cost of per-shard work.

### 2.4 Shared quantizer vs per-shard quantizer (FAISS)

Two reference choices for IVF-PQ training:

- **Per-shard quantizer (default here).** Each shard trains
  its own IVF centroids on its own rows. Simple to operate; no
  shared state. Quality under scatter-gather is slightly
  worse because shards' IVF cells partition different regions
  and inner-product distances across shards are not calibrated
  against a shared reference.
- **Shared quantizer.** Train IVF centroids once on a sample
  of the full corpus; every shard reuses the same quantizer.
  Quality is higher, operationally more coupled (a rebuild of
  the quantizer invalidates every shard).

Default: per-shard quantizer when recall@K is acceptable;
shared otherwise. State the choice in the write-up.

### 2.5 Per-shard `nprobe` (FAISS) / `hnsw.ef` (Vespa)

`nprobe` (how many IVF cells per shard query visits) and
`hnsw.ef` / `neighbors-to-explore-at-insert` (HNSW effort) are
the latency-recall knobs. Report:

- Recall@K vs `nprobe` ∈ {4, 8, 16, 32, 64} at fixed shard count.
- P99 latency vs `nprobe`.
- The chosen operating point and its recall/latency numbers.

### 2.6 Rebuild and hot-swap

Rebuilding an index while serving is the standard operational
story. Two modes:

- **Blue/green index version.** Build v+1 offline, warm cache in
  staging, swap the pointer atomically. Vespa: deploy new
  package. FAISS: double-buffer in the proxy.
- **Incremental add.** Only for index types that support it
  (IVF with `add_with_ids`; HNSW with incremental insertion).
  PQ codebooks drift over time; schedule a full rebuild weekly.

Ensure rebuild does not change shard assignment for existing
items — the shard-assignment function is **content-addressed**
(hash on `item_id`), not recomputed from scratch.

## 3. Validation steps

1. **Recall@K against a brute-force baseline.** On a 100k-query
   evaluation set, compare top-100 recall against `IndexFlatIP`
   (exact, exhaustive) on the full corpus. Report the mean and
   P5 (worst-case queries) recall. A target curve is problem-
   specific; a representative acceptable range for IVF-PQ at
   serving budgets is recall@100 in the 0.80–0.95 band at
   compressed memory budgets.
2. **P99 latency under load.** Scatter-gather at target QPS and
   shard count. The P99 is the max over shards' P99 (plus merge
   cost), not the mean — one slow shard is the whole response.
3. **Shard skew.** Per-shard QPS at steady state must be within
   20 % of the mean. Larger skew means the assignment function
   is biased (e.g., modulo of a non-uniform id space).
4. **Cold-shard tail.** After a cold restart, the first 1 000
   queries on a shard are slower (page cache cold). Warm the
   index on startup — Vespa prefill, or a FAISS "touch all
   pages" step — and report the warm/cold P99 gap.
5. **Over-fetch sensitivity.** Vary `over_fetch` (FAISS) or
   `targetHits` (Vespa) from K to 10K; recall should rise
   quickly and plateau. Report the plateau point; set
   over-fetch there.
6. **Scatter-gather partial-failure behaviour.** Kill one shard
   mid-benchmark. The scatter-gather must return (with
   `degraded=true`) and the recall must degrade **gracefully**
   (lose ~1/N of the candidates for that query), not fail.
7. **Rebuild is content-addressed.** Build the index twice from
   the same corpus with different random seeds. Every item_id
   must land on the same shard; a difference means the shard
   assignment function is not deterministic.
8. **Deadline respected.** Scatter-gather honours the request's
   remaining budget (see
   [exercise-01](../exercise-01-latency-budget-authoring-for-a-50ms-recsys-surface/SOLUTION.md));
   a 20 ms stall injected on one shard must not push end-to-end
   P99 past the 15 ms retrieval budget.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Non-trivial corpus (≥ 10M vectors) | < 1M | 1M–10M | ≥ 10M |
| Index type chosen with recall/latency justification | Default picked silently | Named without justification | Named + recall@K curve + P99 curve |
| Sharding strategy justified | Random with no note | One strategy only | Three strategies compared, one chosen with reason |
| Over-fetch / `targetHits` explained | Not mentioned | Fixed value | Varied, plateau reported |
| Scatter-gather implemented | Single-shard search | Scatter but no gather merge | Full scatter-gather + partial-failure handling |
| Recall@K vs brute-force | Not measured | Point measurement | Mean + P5 reported on ≥ 10k queries |
| P99 latency under load | Not measured | Single QPS | Curves vs QPS and shard count |
| Shard skew within 20 % | Unknown | Noted | Measured and under 20 % |
| Cold-shard warmup handled | Ignored | Mentioned | Warmed, cold/warm gap reported |
| Content-addressed shard assignment | Random | Hash with recomputed salt | Hash or k-means with documented stability |

A reference-quality submission scores **≥ 14/20** with no zero
rows.

## 5. Common mistakes

- **Per-shard top-K without over-fetch.** The scatter-gather
  merge reads `S × K` items and keeps the best K. Without over-
  fetch per shard, the merged top-K is biased toward the shard
  that happened to have more true neighbours; recall drops ~5–
  15 % at K=100 depending on corpus structure.
- **Mean per-shard latency, not max.** The scatter-gather
  response waits for the slowest shard, not the average. Report
  P99 over shards' P99, not over mean.
- **Non-deterministic shard assignment.** Hashing by a column
  that gets re-salted on rebuild (e.g., `uuid4()` tied to the
  row) silently reassigns every item on every rebuild, breaking
  cache locality and downstream feature joins.
- **Training the quantizer on one shard.** PQ codebooks are a
  *global* projection; training only on one shard's distribution
  skews the codebook toward that shard's items and tanks recall
  on the others.
- **Sampling from the brute-force baseline on the same engine.**
  Comparing FAISS IVF-PQ to FAISS Flat on the *same shard layout*
  does not test whether scatter-gather lost recall vs full-
  corpus search. Baseline brute-force over the **full corpus**,
  not the sharded layout.
- **Full rebuild blocking traffic.** A naive `faiss.write_index`
  while the old file is still read causes a page-cache thrash
  and inflates P99 for minutes. Blue/green with an atomic
  pointer swap is standard.
- **Ignoring metric type.** IVF-PQ defaults to L2; inner-product
  retrieval requires setting `metric_type = METRIC_INNER_
  PRODUCT` (FAISS) or `distance-metric: innerproduct` (Vespa). A
  mismatch between training embedding and index metric silently
  returns wrong neighbours.
- **No deadline propagation into shards.** A shard without a
  deadline will keep searching even when the request has already
  returned, wasting CPU. Pass the remaining-budget into every
  shard call.

## 6. References

- **FAISS (official).** `facebookresearch/faiss`. Index types
  (IVF-PQ, HNSW, OPQ), `IndexShards`, `add_with_ids`.
  <https://github.com/facebookresearch/faiss>
- **Johnson, J., Douze, M., Jégou, H.** "Billion-Scale Similarity
  Search with GPUs." *IEEE Transactions on Big Data*, 2019. The
  FAISS paper covering IVF-PQ at billion-scale.
  <https://arxiv.org/abs/1702.08734>
- **Jégou, H., Douze, M., Schmid, C.** "Product Quantization for
  Nearest Neighbor Search." *IEEE TPAMI*, 33(1), 2011. The
  foundational PQ paper.
  <https://inria.hal.science/inria-00514462/document>
- **Malkov, Y., Yashunin, D.** "Efficient and Robust Approximate
  Nearest Neighbor Search Using Hierarchical Navigable Small
  World Graphs." *IEEE TPAMI*, 42(4), 2020. The HNSW paper.
  <https://arxiv.org/abs/1603.09320>
- **Vespa (official).** `vespa-engine/vespa` — documentation
  covering `tensor` fields, `nearestNeighbor` operator,
  content clusters, bucket distribution.
  <https://docs.vespa.ai/>
- **Dean, J., Barroso, L. A.** "The Tail at Scale." *CACM*, 56(2),
  2013. The canonical treatment of scatter-gather tail amplification.
  <https://research.google/pubs/the-tail-at-scale/>
- **OWASP Machine Learning Security Top 10.** `ML05 Model Theft`
  — the item-embedding corpus is extractable through nearest-
  neighbour probing; reconstructable from enough queries.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** `AML.T0024 Exfiltration via ML Inference API`
  — the ANN endpoint is a documented exfiltration surface; rate
  limits and access controls are in scope for this exercise.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** The Measure function's
  "robustness and performance under distribution shift" applies
  to shard-skew metrics — a reshard that silently changes the
  distribution of items per shard is a measured risk.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- [exercise-01 — Latency budget authoring](../exercise-01-latency-budget-authoring-for-a-50ms-recsys-surface/SOLUTION.md)
  — retrieval's 15 ms P99 budget under scatter-gather tail.
- [exercise-04 — Triton + ONNX serving](../exercise-04-triton-serving-with-batch-aware-latency-plus-onnx-export/SOLUTION.md)
  — the ranker that consumes the merged candidates.
- Mod-104 [exercise-03 — HNSW and IVF-PQ](../../mod-104-candidate-generation-and-ann-retrieval/)
  — the index-type curves this exercise deploys.
