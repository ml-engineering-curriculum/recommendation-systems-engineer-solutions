# exercise-04 — Triton Serving with Batch-Aware Latency + ONNX Export — Reference Solution

## 1. Solution overview

The ranker in a multi-stage recsys is a dense neural model that
scores O(hundreds–thousands) candidates per request. At serve
time, two levers dominate its latency profile:

1. **Export format.** The training-time graph (PyTorch, JAX,
   TensorFlow) is rarely the right serving format. ONNX gives a
   framework-neutral, graph-optimised artifact that model
   servers (Triton, ONNX Runtime, TensorRT) consume directly.
2. **Dynamic batching.** Individual requests arrive with
   per-request fan-outs of 500–2 000 candidates. Serving them
   one-by-one wastes GPU; batching across requests amortises
   the per-launch overhead. Triton's **dynamic batcher**
   groups requests up to `preferred_batch_size` with a bounded
   `max_queue_delay_microseconds` queue wait.

Four structural choices define the deliverable:

1. **Which ONNX opset and which fallback for unsupported ops.**
   The exporter will fail (or silently fall back to a slow op)
   on certain PyTorch patterns. State the opset version and the
   fallback strategy.
2. **`preferred_batch_size` and `max_queue_delay_microseconds`.**
   The two knobs together determine the P99/P50 trade-off. A
   large batch amortises cost (lower P50) but can inflate P99
   when a small-batch request waits for its queue to fill.
3. **Instance count.** `instance_group.count` determines how
   many model replicas run concurrently on the GPU. One per
   SM-pair is a rough default; benchmarks tune it.
4. **Latency SLO measured at the right boundary.** Triton
   reports `compute_input`, `compute_infer`, `compute_output`,
   and `queue` separately. The budget contracted in
   [exercise-01](../exercise-01-latency-budget-authoring-for-a-50ms-recsys-surface/SOLUTION.md)
   is the sum of these, not `compute_infer` alone.

A reference-quality submission produces:

1. A **working ONNX export** of a PyTorch ranker with validated
   numerical parity.
2. A **Triton model repository** with a correct `config.pbtxt`
   including dynamic batching.
3. A **benchmark run** via `perf_analyzer` across QPS and batch
   sizes, reporting P50 / P95 / P99 / queue latency.
4. A **tuning table** showing the chosen operating point and
   the sensitivity of P99 to each knob.
5. A **validation protocol** against known failure modes (ONNX
   drift, batch-shape mismatch, queue-delay misconfiguration).

Related solutions:

- [exercise-01 — Latency budget authoring](../exercise-01-latency-budget-authoring-for-a-50ms-recsys-surface/SOLUTION.md)
  — the 15 ms P99 ranker-inference budget this exercise lives
  under.
- [exercise-02 — TorchRec sharding and warm-start reload](../exercise-02-torchrec-embedding-sharding-and-warm-start-reload/SOLUTION.md)
  — the model whose dense part is exported here; embedding
  tables are handled separately (see §2.4 below).
- [exercise-05 — Continuous training + backfill-safe deploy](../exercise-05-continuous-training-and-backfill-safe-deploy-recipe/SOLUTION.md)
  — the lifecycle around which the ONNX artifact is rotated.

## 2. Worked implementation

### 2.1 Example PyTorch ranker and ONNX export

```python
# serving/export.py
import torch
import torch.nn as nn


class RankerDense(nn.Module):
    """Dense-only ranker. Takes already-looked-up user/item embeddings
    and dense features. The sparse (embedding-table) half is handled
    outside this graph — see section 2.4.
    """

    def __init__(self, user_dim: int = 64, item_dim: int = 128,
                 dense_dim: int = 32, hidden: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(user_dim + item_dim + dense_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, user_emb: torch.Tensor, item_emb: torch.Tensor,
                dense: torch.Tensor) -> torch.Tensor:
        x = torch.cat([user_emb, item_emb, dense], dim=1)
        return self.mlp(x).squeeze(-1)


def export_onnx(model: RankerDense, path: str, opset: int = 17):
    model.eval()
    # Dummy inputs sized for export; we mark batch as dynamic so Triton
    # can choose the batch size at runtime.
    B = 1
    dummies = (
        torch.randn(B, 64),
        torch.randn(B, 128),
        torch.randn(B, 32),
    )
    torch.onnx.export(
        model,
        dummies,
        path,
        input_names=["user_emb", "item_emb", "dense"],
        output_names=["score"],
        dynamic_axes={
            "user_emb": {0: "batch"},
            "item_emb": {0: "batch"},
            "dense":    {0: "batch"},
            "score":    {0: "batch"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
```

Two choices to defend in the write-up:

- **Opset 17.** Modern enough to cover Attention, LayerNorm, and
  GELU without decomposition; new enough to be supported by
  current ONNX Runtime and TensorRT builds. Earlier opsets
  silently decompose common ops into slower patterns.
- **`dynamic_axes` on the batch dimension.** Without it, the
  graph is fixed to `B = 1` and Triton cannot batch. This is a
  recurring export bug — the exporter succeeds but the graph is
  not batchable.

### 2.2 Numerical parity check (PyTorch vs ONNX Runtime)

```python
# serving/parity.py
import numpy as np
import onnxruntime as ort
import torch


def check_parity(torch_model, onnx_path: str, n: int = 32,
                 atol: float = 1e-5, rtol: float = 1e-4):
    torch_model.eval()
    user = torch.randn(n, 64)
    item = torch.randn(n, 128)
    dense = torch.randn(n, 32)

    with torch.no_grad():
        y_torch = torch_model(user, item, dense).cpu().numpy()

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    y_onnx = sess.run(
        ["score"],
        {
            "user_emb": user.numpy(),
            "item_emb": item.numpy(),
            "dense":    dense.numpy(),
        },
    )[0]

    np.testing.assert_allclose(y_torch, y_onnx, atol=atol, rtol=rtol)
```

Parity is a **release gate**: the ONNX artifact does not
promote to production unless parity on a fixed probe set passes
within the stated tolerance.

### 2.3 Triton model repository and `config.pbtxt`

```
model_repository/
├── ranker/
│   ├── 1/
│   │   └── model.onnx
│   └── config.pbtxt
```

```protobuf
# model_repository/ranker/config.pbtxt
name: "ranker"
platform: "onnxruntime_onnx"
max_batch_size: 1024

input [
  {
    name: "user_emb"
    data_type: TYPE_FP32
    dims: [ 64 ]
  },
  {
    name: "item_emb"
    data_type: TYPE_FP32
    dims: [ 128 ]
  },
  {
    name: "dense"
    data_type: TYPE_FP32
    dims: [ 32 ]
  }
]

output [
  {
    name: "score"
    data_type: TYPE_FP32
    dims: [ ]
  }
]

instance_group [
  {
    count: 2
    kind: KIND_GPU
    gpus: [ 0 ]
  }
]

dynamic_batching {
  preferred_batch_size: [ 64, 128, 256 ]
  max_queue_delay_microseconds: 2000
}

# Optimisation: enable TensorRT / CUDA EP if available. Start with
# ORT CUDA EP; move to TensorRT EP after shape stability is confirmed.
optimization {
  execution_accelerators {
    gpu_execution_accelerator : [ {
      name : "tensorrt"
      parameters { key: "precision_mode" value: "FP16" }
      parameters { key: "max_workspace_size_bytes" value: "1073741824" }
    } ]
  }
}
```

Field-by-field reasoning for the dynamic batching block:

- **`preferred_batch_size: [64, 128, 256]`.** Triton will try
  these sizes in decreasing order when forming a batch. The
  model should be benchmarked at each; the preferred list
  excludes sizes that regress P99 or cross a GPU-kernel cliff.
- **`max_queue_delay_microseconds: 2000`.** Two milliseconds is
  a reference starting point for a 15 ms P99 budget: it is small
  enough to not dominate the budget and large enough to form
  useful batches at target QPS. Tune by sweep; see §2.5.
- **`max_batch_size: 1024`.** An upper bound; the batcher will
  not form batches above this. Must exceed the largest
  `preferred_batch_size`.
- **`instance_group.count: 2`.** Two replicas on the same GPU
  overlap compute with H2D/D2H. The ceiling is GPU memory and
  SM contention; benchmark across 1/2/4 replicas.

### 2.4 Handling the sparse (embedding) side

The ONNX export in §2.1 does not include the embedding tables.
Two production layouts:

- **Embedding lookup upstream.** The feature-fetch stage (see
  the budget in
  [exercise-01](../exercise-01-latency-budget-authoring-for-a-50ms-recsys-surface/SOLUTION.md))
  looks up embeddings via a feature store or a sidecar service
  and passes dense vectors into Triton. Simpler; the ONNX
  artifact stays small and framework-neutral.
- **Triton ensemble with a sparse-lookup Python backend.** A
  Python backend model owns the embedding tables; a Triton
  **ensemble** wires it to the ONNX ranker. More operational
  complexity; useful when you must colocate for latency.

Default: **upstream lookup**. The sparse half's sharding is
governed by
[exercise-02](../exercise-02-torchrec-embedding-sharding-and-warm-start-reload/SOLUTION.md);
training-serving parity on the lookup is the subject of mod-103.

### 2.5 Benchmarking with `perf_analyzer`

```bash
# Measure sensitivity to concurrency (think QPS) at fixed batch size.
perf_analyzer -m ranker \
    -b 1 \
    --concurrency-range 1:32:1 \
    --measurement-interval 10000 \
    --percentile 99 \
    --shape user_emb:64 --shape item_emb:128 --shape dense:32 \
    -f results_conc.csv

# Measure sensitivity to request batch size at fixed concurrency.
for B in 1 4 16 64 256; do
  perf_analyzer -m ranker \
      -b $B \
      --concurrency-range 8:8 \
      --measurement-interval 10000 \
      --percentile 99 \
      --shape user_emb:64 --shape item_emb:128 --shape dense:32 \
      -f results_b${B}.csv
done
```

The output of these sweeps populates a tuning table — a
representative shape (numbers illustrative; the submission
reports real numbers for the target hardware):

| B (per-req) | Concurrency | P50 (ms) | P99 (ms) | Queue P99 (ms) | QPS | Notes |
|---|---|---|---|---|---|---|
| 1 | 1 | 1.1 | 1.5 | 0 | 900 | No batching benefit |
| 1 | 16 | 3.8 | 6.2 | 1.8 | 4 100 | Queue delay starts biting |
| 64 | 8 | 4.6 | 6.9 | 1.9 | 11 000 | Good operating point |
| 256 | 8 | 10.1 | 13.8 | 1.9 | 11 400 | Over-batched; P99 inflates |
| 256 | 32 | 15.3 | 24.0 | 8.1 | 11 600 | Queue saturated |

Rule of thumb: pick the row whose P99 is within the stage
budget (15 ms here) **and** whose QPS covers expected load with
at least 30 % headroom.

### 2.6 Warmup

Triton does not JIT-warm the ONNX session until the first
request; the cold request is often 2–5× slower. Configure
`model_warmup`:

```protobuf
model_warmup [
  {
    name: "sample"
    batch_size: 64
    inputs [
      { key: "user_emb" value: { data_type: TYPE_FP32 dims: [64,64] zero_data: true } },
      { key: "item_emb" value: { data_type: TYPE_FP32 dims: [64,128] zero_data: true } },
      { key: "dense"    value: { data_type: TYPE_FP32 dims: [64,32]  zero_data: true } }
    ]
  }
]
```

Warmup runs after model load, before the model accepts real
traffic. Load tests must include a cold-start measurement.

## 3. Validation steps

1. **ONNX parity on a fixed probe set.** 32 random inputs, all
   zero inputs, large inputs. PyTorch vs ONNX Runtime outputs
   must match within `atol=1e-5, rtol=1e-4`. Larger gaps mean
   the exporter decomposed an op into a numerically-different
   one; chase the op down with `onnx.checker.check_model` and
   `onnxruntime` verbose logs.
2. **Dynamic batch works.** Send one request with batch 1 and
   one with batch 1024 to the same model instance. Both must
   succeed. If batch > 1 fails, `dynamic_axes` was not set on
   export (recurring bug).
3. **Queue delay is bounded.** At steady state at target QPS,
   `inference_request_latency - compute_input - compute_infer -
   compute_output` (= queue time) must be ≤
   `max_queue_delay_microseconds / 1000` on average. Larger
   means a batch is not forming and the queue is stuck.
4. **Batch-size sensitivity curve reported.** The tuning table
   above exists in the submission with real numbers for the
   target hardware.
5. **Warm vs cold P99.** Cold P99 (first 1 000 requests after
   load) vs warm P99 must be ≤ 2×. If worse, warmup is not
   configured.
6. **FP16 does not regress recall.** If TensorRT FP16 is on,
   rerun the offline recall@K / NDCG@K evaluation of
   [mod-110 exercise-01](../../mod-110-evaluation-and-online-experimentation/exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md)
   and confirm the FP16 serve metrics are within noise of FP32.
   FP16 silently clipping scores is a classic deployment bug.
7. **Instance count is tuned.** `instance_group.count` ∈ {1, 2,
   4} benchmarked; chosen value justified by throughput at
   P99 ≤ budget.
8. **`max_batch_size` does not exceed GPU memory.** A naive
   large `max_batch_size` can OOM at peak load. Measure peak
   HBM at the max batch and leave 20 % headroom.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| ONNX export with `dynamic_axes` | Fixed batch | Dynamic without axis labels | Named dynamic axes + opset justified |
| Parity check PyTorch vs ONNX Runtime | None | Point check | Multi-shape probe + reported tolerance |
| Model repo + `config.pbtxt` | Minimal | Dynamic batching off | Dynamic batching + preferred sizes + queue-delay tuned |
| Instance group tuned | Default 1 | Fixed 2 | Benchmarked across {1,2,4} + chosen with reason |
| `perf_analyzer` sweep | Single run | Concurrency only | Concurrency + batch size + percentile reported |
| P99 within exercise-01 budget | Not measured | Measured, not within | Measured, within, with headroom documented |
| Queue delay bounded | Ignored | Reported | Reported + sweep sensitivity |
| Warmup configured | Off | Mentioned | Cold/warm gap reported ≤ 2× |
| FP16 / TensorRT optional path | Not considered | Enabled without parity check | Enabled with downstream recall parity check |
| Sparse/embedding boundary documented | Not mentioned | One line | Named: upstream vs ensemble, with reason |

A reference-quality submission scores **≥ 14/20** with no zero
rows.

## 5. Common mistakes

- **`dynamic_axes` omitted.** Export succeeds, parity check at
  B=1 succeeds, Triton accepts the model, and every batched
  request fails with a shape mismatch. Always set
  `dynamic_axes` for the batch dim.
- **Opset too old.** Opsets below ~13 decompose common ops
  (LayerNorm, Attention) into slow sub-graphs. ONNX Runtime
  reports correctness, not performance; the regression is
  invisible without benchmarking.
- **`max_queue_delay_microseconds = 0`.** Disables batching
  silently — the dynamic batcher never forms a batch larger
  than 1 because it never waits. Set a non-zero delay (reference
  starting point: 1–3 ms for a 15 ms P99 budget).
- **`preferred_batch_size` way above what the GPU can handle.**
  The dynamic batcher will form the large batch, the kernel will
  spill to global memory, P99 regresses. Benchmark the step
  function of batch → latency and pick preferred sizes below
  the cliff.
- **Benchmarking only P50.** The batching trade-off *is* a
  P99 trade-off. Always report P99 (ideally P99.9) and queue
  latency separately.
- **Running `perf_analyzer` on the same box as the model
  server.** The CPU contention between the benchmark and the
  server skews measurements. Run the client on a separate host.
- **FP16 without downstream check.** FP16 reduces latency but
  may silently clip scores at the tails; offline recall@K on the
  FP16 model must be re-verified before shipping.
- **Treating `compute_infer` as the serving latency.** The
  budget contracts on `queue + compute_input + compute_infer +
  compute_output`. Reporting only `compute_infer` makes the
  model look faster than it is.
- **No warmup.** The first request after deploy is 2–5× slower
  (CUDA context warm-up, ORT session init). `model_warmup`
  moves that cost out of the request path.

## 6. References

- **Triton Inference Server (official).**
  `triton-inference-server/server` — documentation on model
  configuration, dynamic batching, perf_analyzer, model_warmup.
  <https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/>
- **ONNX (official).** `onnx/onnx` — specification, opset
  versions, operator semantics.
  <https://onnx.ai/>
- **ONNX Runtime (official).** `microsoft/onnxruntime` — the
  default execution provider for ONNX graphs in Triton.
  <https://onnxruntime.ai/>
- **TensorRT (official).** NVIDIA TensorRT — GPU-optimised
  execution provider for ONNX; used in the optional path.
  <https://developer.nvidia.com/tensorrt>
- **PyTorch ONNX exporter (official).** `torch.onnx` — covers
  `dynamic_axes`, opset selection, operator support.
  <https://pytorch.org/docs/stable/onnx.html>
- **Jouppi, N. et al.** "In-Datacenter Performance Analysis of
  a Tensor Processing Unit." ISCA 2017. The canonical treatment
  of batch size vs latency trade-offs for ML inference
  accelerators.
  <https://dl.acm.org/doi/10.1145/3079856.3080246>
- **Dean, J., Barroso, L. A.** "The Tail at Scale." *CACM*, 56(2),
  2013. P99 serving reasoning that the dynamic-batcher tuning
  here rests on.
  <https://research.google/pubs/the-tail-at-scale/>
- **OWASP Machine Learning Security Top 10.** `ML05 Model Theft`
  — the ONNX artifact *is* the model; checkpoint-at-rest
  storage and transport are in scope.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** `AML.T0044 Full ML Model Access` — a leaked
  ONNX artifact is extractable; the serving path must enforce
  access controls on the model repo.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** The Measure function's
  "AI system performance reliability" maps to the dynamic-batcher
  tuning: P99 is a measured risk, not an inferred one.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- [exercise-01 — Latency budget authoring](../exercise-01-latency-budget-authoring-for-a-50ms-recsys-surface/SOLUTION.md)
  — the 15 ms P99 ranker-inference stage budget this exercise lives
  under.
- [exercise-02 — TorchRec sharding and warm-start reload](../exercise-02-torchrec-embedding-sharding-and-warm-start-reload/SOLUTION.md)
  — the sparse half of the model.
- [exercise-05 — Continuous training + backfill-safe deploy](../exercise-05-continuous-training-and-backfill-safe-deploy-recipe/SOLUTION.md)
  — ONNX artifact rotation and the release gate the parity check
  feeds.
