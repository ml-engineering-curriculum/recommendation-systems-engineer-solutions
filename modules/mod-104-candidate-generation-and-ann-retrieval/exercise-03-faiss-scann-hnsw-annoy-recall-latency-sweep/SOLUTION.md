# exercise-03 — FAISS / ScaNN / HNSW / Annoy — Recall-vs-Latency Sweep — Reference Solution

## 1. Solution overview

Once the two-tower model from [exercise-01](../exercise-01-two-tower-retrieval-with-tfrs-and-sampled-softmax/SOLUTION.md)
is trained, the candidate tower's job is finished — the retrieval
stage runs on an **ANN (approximate nearest neighbour) index** over
precomputed item embeddings. The choice of ANN library and its
parameters moves **Recall@K**, **p50/p95/p99 latency**, **memory
footprint**, and **index-build time**, and the right choice is
surface-specific.

This exercise asks the learner to **measure** those axes on one
dataset's embeddings across four ANN libraries, produce a
recall-vs-latency Pareto frontier, and defend a ship recommendation
for their stated surface.

The four libraries, briefly:

| Library | Algorithm family | Strengths | Weaknesses |
|---|---|---|---|
| **FAISS** (Meta) | IVF-PQ / IVF-Flat / HNSW / Flat | Large catalogue, GPU option, mature tooling | Many knobs; IVF needs training |
| **ScaNN** (Google) | Asymmetric Hashing + partitioning + reordering | Best recall-at-low-latency on CPU for dense embeddings; optimised AVX | Narrower algo menu; TF-centric tooling |
| **HNSW** (`hnswlib`) | Hierarchical Navigable Small World graphs | High recall at low latency; no training | RAM-heavy; build time scales with M |
| **Annoy** (Spotify) | Random projection forest | Memory-mapped indices; cheap builds | Lower recall ceiling at comparable latency; dated |

A reference-quality submission produces:

1. A benchmark harness that loads a fixed embedding matrix, builds
   an index per library across a parameter grid, and measures
   Recall@K and per-query latency against an exact baseline.
2. A **Pareto plot** of Recall@K versus p95 latency, one curve per
   library. Also tabular results.
3. A reporting contract: index-build time, RAM at build, RAM at
   query, index file size on disk.
4. A ship recommendation for the surface described in the mod-101
   funnel, with a defence tied to the measured numbers.

Two warnings up front:

- **Results are embedding- and hardware-dependent.** The reference
  numbers in §2.5 are directional, not targets. A learner must run
  the harness on *their* embeddings and *their* hardware.
- **Recall@K here is library-vs-exact**, not model Recall@K.
  ANN Recall@K of 0.98 means the index returns 98 % of the items
  that a brute-force cosine search would return. It is orthogonal
  to the model's retrieval quality.

## 2. Implementation

### 2.1 Pipeline shape

```
   embeddings.npy                    held-out queries .npy
   [N × d] float32                   [Q × d] float32
          │                                  │
          ▼                                  │
   build index (per library,                 │
   per parameter cell)                       │
          │                                  │
          ▼                                  ▼
   top_k = index.search(queries, k=100) ──▶ exact_top_k from Flat index
          │                                  │
          └──── compare ─────────────────────┘
                    │
                    ▼
            Recall@K, latency,
            index size, build time
                    │
                    ▼
            results.parquet
                    │
                    ▼
       Pareto plot (Recall@K vs p95 latency)
```

### 2.2 Dataset contract

```
embeddings     [N, d]    float32   L2-normalised (cosine mode) or not (dot)
ids            [N]       int64     dense catalogue IDs, aligned to embeddings
queries        [Q, d]    float32   same metric treatment as embeddings
ground_truth   [Q, K]    int64     brute-force top-K from Flat/exact search
```

Typical fixture sizes for the ablation:

- MovieLens-25M embeddings: `N ≈ 60 k`, `d = 64`. Too small to
  stress ANN; useful for pipeline debugging.
- Random-projected GloVe (1 M vectors, `d = 100`): the
  [ann-benchmarks](http://ann-benchmarks.com/) GloVe-1M set.
  Big enough to show real Pareto differences on CPU.
- Synthetic clustered Gaussians at `N = 10 M`, `d = 64–128`:
  standard scale-test for IVF-PQ.

### 2.3 Benchmark harness skeleton

```python
# bench.py
from dataclasses import dataclass
from time import perf_counter
import numpy as np, faiss, hnswlib, annoy, scann

@dataclass
class Result:
    library: str
    params: dict
    recall_at_k: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    build_s: float
    index_mb: float
    peak_rss_mb: float

def exact_topk(embeddings, queries, k):
    # faiss Flat = exact; use IP after normalise = cosine
    d = embeddings.shape[1]
    idx = faiss.IndexFlatIP(d)
    idx.add(embeddings)
    return idx.search(queries, k)[1]

def run_faiss_ivfpq(embeddings, queries, gt, k, nlist, nprobe, m):
    d = embeddings.shape[1]
    quantizer = faiss.IndexFlatIP(d)
    idx = faiss.IndexIVFPQ(quantizer, d, nlist, m, 8, faiss.METRIC_INNER_PRODUCT)
    t0 = perf_counter(); idx.train(embeddings); idx.add(embeddings)
    build_s = perf_counter() - t0
    idx.nprobe = nprobe
    latencies = []
    hits = 0
    for i in range(len(queries)):
        t0 = perf_counter()
        _, I = idx.search(queries[i:i+1], k)
        latencies.append((perf_counter() - t0) * 1e3)
        hits += len(np.intersect1d(I[0], gt[i]))
    return Result("faiss_ivfpq",
                  dict(nlist=nlist, nprobe=nprobe, m=m),
                  recall_at_k=hits / (len(queries) * k),
                  p50_ms=np.percentile(latencies, 50),
                  p95_ms=np.percentile(latencies, 95),
                  p99_ms=np.percentile(latencies, 99),
                  build_s=build_s,
                  index_mb=faiss.write_index(idx, "/tmp/i") / 1e6,
                  peak_rss_mb=_rss_mb())

def run_hnsw(embeddings, queries, gt, k, M, ef_construction, ef_search):
    d = embeddings.shape[1]
    idx = hnswlib.Index(space="cosine", dim=d)
    t0 = perf_counter()
    idx.init_index(max_elements=embeddings.shape[0],
                   M=M, ef_construction=ef_construction)
    idx.add_items(embeddings, np.arange(embeddings.shape[0]))
    build_s = perf_counter() - t0
    idx.set_ef(ef_search)
    latencies = []; hits = 0
    for i in range(len(queries)):
        t0 = perf_counter()
        I, _ = idx.knn_query(queries[i:i+1], k=k)
        latencies.append((perf_counter() - t0) * 1e3)
        hits += len(np.intersect1d(I[0], gt[i]))
    return Result("hnsw",
                  dict(M=M, ef_c=ef_construction, ef_s=ef_search),
                  recall_at_k=hits / (len(queries) * k),
                  p50_ms=np.percentile(latencies, 50),
                  p95_ms=np.percentile(latencies, 95),
                  p99_ms=np.percentile(latencies, 99),
                  build_s=build_s,
                  index_mb=_size_on_disk(idx),
                  peak_rss_mb=_rss_mb())

def run_scann(embeddings, queries, gt, k,
              num_leaves, num_leaves_to_search, dims_per_block):
    # ScaNN prefers L2-normalised vectors with dot_product scoring.
    searcher = (scann.scann_ops_pybind.builder(embeddings, k, "dot_product")
                      .tree(num_leaves=num_leaves,
                            num_leaves_to_search=num_leaves_to_search,
                            training_sample_size=250_000)
                      .score_ah(dimensions_per_block=dims_per_block)
                      .reorder(100)
                      .build())
    latencies = []; hits = 0
    for i in range(len(queries)):
        t0 = perf_counter()
        I, _ = searcher.search(queries[i], final_num_neighbors=k)
        latencies.append((perf_counter() - t0) * 1e3)
        hits += len(np.intersect1d(I, gt[i]))
    return Result("scann",
                  dict(num_leaves=num_leaves, nls=num_leaves_to_search,
                       dpb=dims_per_block),
                  recall_at_k=hits / (len(queries) * k),
                  p50_ms=np.percentile(latencies, 50),
                  p95_ms=np.percentile(latencies, 95),
                  p99_ms=np.percentile(latencies, 99),
                  build_s=0.0,   # ScaNN builder times differently
                  index_mb=0.0,
                  peak_rss_mb=_rss_mb())

def run_annoy(embeddings, queries, gt, k, n_trees, search_k):
    d = embeddings.shape[1]
    idx = annoy.AnnoyIndex(d, "angular")
    t0 = perf_counter()
    for i, v in enumerate(embeddings):
        idx.add_item(i, v)
    idx.build(n_trees)
    build_s = perf_counter() - t0
    latencies = []; hits = 0
    for i in range(len(queries)):
        t0 = perf_counter()
        I = idx.get_nns_by_vector(queries[i], k, search_k=search_k)
        latencies.append((perf_counter() - t0) * 1e3)
        hits += len(np.intersect1d(I, gt[i]))
    return Result("annoy",
                  dict(n_trees=n_trees, search_k=search_k),
                  recall_at_k=hits / (len(queries) * k),
                  p50_ms=np.percentile(latencies, 50),
                  p95_ms=np.percentile(latencies, 95),
                  p99_ms=np.percentile(latencies, 99),
                  build_s=build_s,
                  index_mb=_size_on_disk(idx),
                  peak_rss_mb=_rss_mb())
```

### 2.4 Parameter grid (starting point)

| Library | Knob | Values |
|---|---|---|
| FAISS IVF-PQ | `nlist` × `nprobe` × `m` | `nlist ∈ {256, 1024, 4096}`, `nprobe ∈ {8, 32, 128}`, `m ∈ {8, 16, 32}` |
| HNSW | `M` × `efConstruction` × `efSearch` | `M ∈ {8, 16, 32}`, `efC ∈ {100, 200}`, `efS ∈ {16, 64, 200}` |
| ScaNN | `num_leaves` × `num_leaves_to_search` × `dimensions_per_block` | `{1000, 2000}` × `{50, 100, 200}` × `{1, 2}` |
| Annoy | `n_trees` × `search_k` | `{10, 50, 100}` × `{-1, 1000, 10000}` |

The grid has ~27–54 cells per library. On a modest VM it fits in an
afternoon; on a small cluster it runs as embarrassingly parallel
jobs with `results.parquet` as the merge point.

### 2.5 Expected qualitative picture

Published ann-benchmarks numbers (see `ann-benchmarks.com`) and
the FAISS and ScaNN own benchmark docs agree on broad shapes;
verify with your embeddings before quoting any absolute number.

- **For recall ≥ 0.95 at the lowest p95 latency on a single CPU,
  HNSW and ScaNN are typically the top two.** HNSW wins on
  simplicity (no training); ScaNN wins on AVX-tuned CPU latency.
- **For memory-constrained deployments (10^8+ items on commodity
  nodes), FAISS IVF-PQ with product quantisation is the pragmatic
  choice.** PQ `m = 32`, 8 bits per sub-vector gets `d = 128` down
  to 32 bytes per item plus the quantiser; the recall tax is
  parameter-tunable.
- **Annoy is a good fit when the index is read-mostly, memory-mapped,
  and rebuilt infrequently** (its forest is append-only and the
  file can be mmapped by many readers), but its Recall@K ceiling
  at comparable latency is below the other three on most dense
  embeddings.
- **For index build time, HNSW scales ~`O(N · M · log N)` and can
  be slow at `M = 32`.** FAISS IVF-PQ needs a training step but
  the index itself builds fast after that. ScaNN has an internal
  training step similar in character.
- **GPU FAISS (`StandardGpuResources`)** can swing the latency
  ranking entirely if the serving host has a GPU; the reference
  marks it as a separate deployment class, not a line on the
  single-CPU Pareto.

The learner reports their actual numbers; §2.5 only sets
expectations about *which direction* the data should move.

### 2.6 Pareto plot and ship recommendation

```python
# plot.py
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_parquet("results.parquet")
fig, ax = plt.subplots(figsize=(7, 5))
for lib, group in df.groupby("library"):
    # Keep the Pareto-optimal points per library:
    g = group.sort_values("p95_ms")
    best = []; max_r = -1
    for _, row in g.iterrows():
        if row["recall_at_k"] > max_r:
            best.append(row); max_r = row["recall_at_k"]
    pareto = pd.DataFrame(best)
    ax.plot(pareto["p95_ms"], pareto["recall_at_k"], marker="o", label=lib)
ax.set_xscale("log")
ax.set_xlabel("p95 latency (ms)")
ax.set_ylabel("Recall@100 (vs exact)")
ax.legend()
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig("pareto.png")
```

The ship recommendation lives in the writeup and cites specific
Pareto points. A good shape:

> For the Homepage For-You Feed with the funnel from
> mod-101/exercise-02 (10 k candidates retrieved, p95 ≤ 25 ms
> at the retrieval stage), ScaNN at `num_leaves=1000,
> num_leaves_to_search=100, dimensions_per_block=2` hits
> Recall@100 ≈ 0.98 at p95 ≈ 3.1 ms on the measured embeddings
> and host. HNSW at `M=16, efSearch=64` is comparable
> (Recall@100 ≈ 0.98 at p95 ≈ 3.6 ms) and does not require a
> training pass. We will ship HNSW first because our catalogue
> grows between retrains and HNSW is incrementally addable;
> ScaNN is on the backlog as an option if HNSW's RAM footprint
> becomes a constraint at ~100 M items.

The *decision* is what is being graded, not the specific numbers.

## 3. Validation steps

1. **Ground truth is exact.** The baseline for Recall@K is a
   `faiss.IndexFlatIP` (or L2) over the same vectors, same metric.
   Assert the baseline returns `K` items for every query and that
   the top-1 self-distance is 0 when a query exists in the index.
2. **One metric across the board.** Cosine vs dot-product vs L2 is
   library-dependent in subtle ways (ScaNN prefers L2-normalised
   dot; HNSW's `"cosine"` space is inner-product on normalised
   vectors). Normalise once up front; assert `‖v‖ ≈ 1`; use the
   per-library "cosine-equivalent" metric.
3. **Warm up before measuring latency.** CPU caches, Python
   JIT-warmth (ScaNN), and NUMA placement move p50 by 2–3× between
   the first 100 queries and the next 100. Discard the first 1–2 %.
4. **Measure single-query latency, not throughput.** Recsys serving
   is one query per request; the relevant quantile is "how long
   does a single call take?". Batch throughput is a different graph.
5. **Pin the runtime.** Fix the thread count, disable turbo, pin to
   NUMA 0. Latency measurements with the kernel freely scheduling
   threads across sockets are noise.
6. **Report build time and memory alongside recall/latency.** A
   library that is 5 % faster but needs 2× RAM is a different ship
   decision.
7. **Run against the embeddings you will actually ship.** Published
   ann-benchmarks numbers on GloVe do not predict your trained
   two-tower embeddings' Pareto. Build the harness; run it on your
   data.
8. **Pareto frontier is per-library and global.** Plot both. The
   per-library curves show how each knob behaves; the global
   envelope says which library dominates in which operating region.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Exact baseline for Recall@K | No baseline | Approximate baseline | Flat exact index with assert on self-distance |
| Metric consistency across libraries | Mixed cosine/dot | Normalised implicitly | Normalised up front; per-library mapping documented |
| Parameter grid per library | ≤ 1 cell | A few cells, ad hoc | ≥ 3 knobs × 3 values; grid script in repo |
| Latency measured per-query, warm | Throughput only | Per-query, no warmup | Per-query, warmup dropped, runtime pinned |
| Build time and memory reported | None | Build time only | Build time, index size on disk, peak RSS |
| Pareto plot produced | None | Scatter | Per-library Pareto + global envelope |
| Ship recommendation on named surface | None | "FAISS is fine" | Recommendation ties Pareto point to the mod-101 funnel SLO |
| Caveats on hardware / embeddings | None | One-liner | Hardware, embedding source, metric choice; warning against transfer |

A reference-quality submission scores **≥ 12/16** with no zero rows.

## 5. Common mistakes

- **Using the model's test-set Recall@K as the ANN Recall@K.** They
  measure different things. ANN Recall@K here is library-vs-exact
  over the embeddings. The model's Recall@K is item-vs-user-history.
- **Comparing libraries at different operating points.** FAISS at
  `nprobe=8` versus HNSW at `efSearch=200` is not an apples-to-apples
  comparison. Report each library's Pareto frontier, then compare
  points at the same recall level.
- **Measuring throughput and calling it latency.** `batch_size=128`
  divided by batch wall time is not per-query latency; recsys
  serving pays per request.
- **Forgetting ScaNN's reorder step.** `score_ah(...)` without
  `reorder(K)` gives Pareto-worse points because the final rerank
  on the asymmetric-hashing candidates is what recovers recall.
- **Running on a shared/noisy host.** p99 latency is 10× more
  sensitive to noise than p50. A single-tenant benchmark host with
  threads pinned is non-negotiable.
- **Mixing metric spaces.** `hnswlib`'s `"cosine"` space normalises
  internally; `"ip"` does not. Choose one convention; assert it.
- **Omitting memory from the report.** A library that looks great
  at 10^6 items because it holds everything in RAM may not survive
  the next 10× catalogue growth; the memory number is the one that
  answers that question.
- **Treating published ann-benchmarks numbers as production
  predictions.** GloVe-1M says one thing about SIFT-like vectors; a
  trained two-tower on retail items behaves differently. Reproduce
  the harness on your embeddings.

## 6. References

- **FAISS** — docs and tutorials for `IndexFlat*`, `IndexIVFPQ`,
  `IndexHNSWFlat`, and the GPU resources. <https://faiss.ai/>
- **ScaNN** — Google's ANN library and the "Accelerating Large-Scale
  Inference with Anisotropic Vector Quantization" paper (ICML 2020).
  <https://github.com/google-research/google-research/tree/master/scann>
- **HNSW (`hnswlib`)** — "Efficient and robust approximate nearest
  neighbor search using Hierarchical Navigable Small World graphs"
  (Malkov & Yashunin, 2018). <https://github.com/nmslib/hnswlib>
- **Annoy** — Spotify's random-projection forest ANN library.
  <https://github.com/spotify/annoy>
- **ann-benchmarks** — standard methodology for ANN benchmarking;
  the harness above borrows its reporting conventions (Recall@K
  versus QPS) but reports *latency* rather than QPS because recsys
  serving is one-query-per-request. <http://ann-benchmarks.com/>
- **NIST AI RMF — Measure function** — the "report multiple
  dimensions, not a single score" discipline the exercise enforces.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML10 Model Theft** — a shipped candidate
  embedding index is a model artifact; access control to the index
  file deserves a line in the writeup.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS — ML Supply Chain Compromise** — the integrity of
  the ANN index file is in scope for this tactic's mitigations
  (checksum, signed load).
  <https://atlas.mitre.org/>
- Mod-104 [exercise-01 — Two-Tower Retrieval](../exercise-01-two-tower-retrieval-with-tfrs-and-sampled-softmax/SOLUTION.md) — produces the embeddings this benchmark indexes.
- Mod-104 [exercise-04 — Hybrid Retrieval](../exercise-04-vespa-or-elastic-knn-hybrid-retrieval/SOLUTION.md) — compares Vespa/Elastic kNN against the standalone ANN libraries benchmarked here.
