# exercise-06 — Embedding Sharding and a Monolith-Style Collisionless Table — Reference Solution

## 1. Solution overview

At production catalogue scale, the **embedding table** is the
expensive part of a ranking model. A single Criteo-style feature
can have 10 M+ unique IDs; a large social graph's user-id vocab is
10^9+. A single-GPU dense table does not fit, and even a multi-GPU
replicated table wastes memory. **Embedding sharding** solves this
by partitioning the table across devices.

Separately, growing vocabularies create a second problem: a fixed-
size table hashes new IDs into existing rows, introducing
**collisions** that degrade quality the longer the model lives in
production. Bytedance's **Monolith** (Liu et al., 2022) introduces
a **collisionless, dynamically-growing table** that allocates a
fresh row for each new ID and evicts cold rows on an LRU-like
cadence.

This exercise asks the learner to:

1. Take the DLRM backbone from [exercise-01](../exercise-01-dlrm-training-on-criteo-with-torchrec/SOLUTION.md)
   and run a **sharding sweep** — table-wise, row-wise, column-
   wise, data-parallel — on the top-k largest Criteo tables.
   Measure embedding lookup latency, communication cost, and
   memory per rank.
2. Replace one of the fixed-size tables with a **collisionless
   dynamic embedding table** inspired by Monolith. Benchmark it
   against the fixed-size + hash-collision baseline on a dataset
   with an evolving vocabulary (simulated by replaying Criteo
   over time, or using a timestamped slice of MovieLens).
3. Document the operational tradeoffs: when does each sharding
   strategy win? When is a collisionless table worth the
   complexity?

## 2. Implementation

### 2.1 Sharding strategies in TorchRec

TorchRec's planner supports four sharding types per table. The
mental model:

```
┌───────────────┬───────────────────────────────┬───────────────────┐
│ Strategy      │ Placement                     │ Communication     │
├───────────────┼───────────────────────────────┼───────────────────┤
│ TABLE_WISE    │ Entire table on one rank.     │ All-to-all for    │
│               │ Other ranks route lookups.    │ lookup traffic    │
│ ROW_WISE      │ Rows partitioned across       │ Reduce-scatter    │
│               │ ranks. Each rank owns a       │ on lookups        │
│               │ disjoint id range.            │                   │
│ COLUMN_WISE   │ Each rank holds a slice of    │ All-gather on     │
│               │ the embedding dim.            │ embedding dim     │
│ DATA_PARALLEL │ Full table replicated per     │ None (free lookup)│
│               │ rank.                         │ all-reduce on     │
│               │                               │ gradient          │
└───────────────┴───────────────────────────────┴───────────────────┘
```

Rule-of-thumb assignment (confirm by profile, not by rule):

- **Small tables (≤ few MB).** DATA_PARALLEL. Replication cost is
  negligible; lookups cost nothing.
- **Medium tables (≤ 1 GB).** TABLE_WISE. One rank owns the whole
  table; all-to-all handles the lookup routing.
- **Large tables (> 1 GB).** ROW_WISE. The table does not fit on
  one rank. Rows partition cleanly along the vocab axis.
- **Very wide tables (large `embedding_dim`, moderate vocab).**
  COLUMN_WISE. Partition along the embedding dim; useful when the
  vocab is small but the per-ID vector is huge.

```python
# sharding_plan.py
from torchrec.distributed.types import ShardingType, ParameterConstraints
from torchrec.distributed.planner import EmbeddingShardingPlanner, Topology

def manual_plan(ebc, world_size: int, table_sizes_mb: dict[str, float]):
    constraints = {}
    for tname, size_mb in table_sizes_mb.items():
        if size_mb < 32:
            kinds = [ShardingType.DATA_PARALLEL.value]
        elif size_mb < 1024:
            kinds = [ShardingType.TABLE_WISE.value]
        else:
            kinds = [ShardingType.ROW_WISE.value]
        constraints[tname] = ParameterConstraints(sharding_types=kinds)

    topology = Topology(world_size=world_size, compute_device="cuda")
    planner = EmbeddingShardingPlanner(topology=topology, constraints=constraints)
    return planner.plan(ebc, sharders=[...])
```

### 2.2 The experiment matrix

Run the DLRM backbone with four plans, each a single-strategy
plan over the top-5 largest Criteo tables (the ones that dominate
size), and one mixed plan (the planner's default) for contrast:

```
plan_id  | top-5 tables         | smaller tables
---------|----------------------|----------------
all_dp   | DATA_PARALLEL        | DATA_PARALLEL
all_tw   | TABLE_WISE           | TABLE_WISE
all_rw   | ROW_WISE             | ROW_WISE
all_cw   | COLUMN_WISE          | TABLE_WISE   (CW needs dim divisible by world_size)
mixed    | planner's choice     | planner's choice
```

Report per plan:

| Metric | How to measure |
|---|---|
| Memory per rank (embedding only) | `torch.cuda.max_memory_allocated()` right after model init, before data |
| Embedding-lookup latency (ms per step) | `torch.cuda.Event` around the EBC forward pass, warmup+100 steps |
| Communication time (ms per step) | NCCL kernel time from `torch.profiler`, filtered to EBC comms |
| Training throughput (examples/sec) | Steady-state over 1000 steps |
| val log-loss at fixed step budget | Correctness invariant: sharding should not change loss |

The correctness invariant (loss is the same across sharding
strategies for the same seed and optimiser) is a non-trivial check
— plans that silently differ on optimiser-state placement will
drift.

### 2.3 Collisionless dynamic embedding

Fixed-size tables use `num_embeddings = V` with a hash-into-V
scheme: `id → id % V` or `id → hash(id) % V`. When the true vocab
exceeds V, rows collide. The collision rate grows with vocab
drift.

A collisionless dynamic table allocates a fresh row the first time
an ID is seen and evicts rows on a cold-row policy. Monolith
(Bytedance) is the publicly-described production system; the
reference below implements a simplified version suitable for a
single-node exercise.

```python
# collisionless.py
import torch
import torch.nn as nn
from dataclasses import dataclass, field

@dataclass
class DynamicTable:
    """Hash-map-backed embedding with LRU eviction.

    Not a drop-in replacement for an EmbeddingBag; this is a
    reference that illustrates the mechanism. For a production
    implementation, see Monolith or TorchRec's HashedEmbeddingBag
    (community contributions) for the backing store integrations.
    """
    dim: int
    capacity: int
    init_std: float = 0.01
    # (id -> row_idx); row_idx is a free-list-managed int.
    id_to_row: dict[int, int] = field(default_factory=dict)
    # LRU timestamps (monotonic step counter at last use)
    row_to_last_used: dict[int, int] = field(default_factory=dict)
    free_rows: list[int] = field(default_factory=list)
    storage: torch.Tensor = None       # [capacity, dim], lazy-init

    def _init_storage(self, device):
        if self.storage is None:
            self.storage = torch.zeros(self.capacity, self.dim, device=device)
            self.free_rows = list(range(self.capacity))

    def lookup(self, ids: torch.Tensor, step: int) -> torch.Tensor:
        """Return [N, dim]; allocates rows for unseen ids, evicts LRU on full."""
        self._init_storage(ids.device)
        ids_cpu = ids.tolist()
        rows = []
        for i in ids_cpu:
            r = self.id_to_row.get(i)
            if r is None:
                if not self.free_rows:
                    victim_id = min(self.row_to_last_used,
                                    key=self.row_to_last_used.get)
                    victim_row = self.id_to_row.pop(victim_id)
                    self.row_to_last_used.pop(victim_row, None)
                    self.free_rows.append(victim_row)
                r = self.free_rows.pop()
                self.id_to_row[i] = r
                # Re-initialise storage for the new ID.
                self.storage[r] = torch.randn(self.dim,
                                              device=self.storage.device) * self.init_std
            self.row_to_last_used[r] = step
            rows.append(r)
        row_t = torch.tensor(rows, device=self.storage.device, dtype=torch.long)
        return self.storage[row_t]

    def apply_gradient(self, ids: torch.Tensor, grad: torch.Tensor, lr: float):
        """SGD step on the rows touched by this batch."""
        ids_cpu = ids.tolist()
        for idx, i in enumerate(ids_cpu):
            r = self.id_to_row[i]
            self.storage[r] -= lr * grad[idx]
```

This reference is deliberately **simple** so a learner can reason
about the mechanism:

- A `dict` + LRU is O(log N) per lookup; the real Monolith uses a
  hash table in native code and does the eviction policy in a
  background thread.
- Row allocation on first use is what makes it *collisionless*:
  two distinct IDs never share a row.
- Eviction is the price: cold IDs lose their embedding and have
  to be relearned if they return. This is acceptable when the
  vocab churns (users rotate, items age out); it is a bug on a
  static vocabulary.

### 2.4 Collisionless vs fixed-size + hash benchmark

Set up:

- **Dataset**: a timestamped slice of MovieLens-25M, replayed in
  chronological order, or Criteo days 0..22 (training) + day 23
  (eval), with an induced vocab shift: the fixture adds synthetic
  "new user IDs" over time at a known rate.
- **Fixed-size table**: `num_embeddings = V_train_time`, with
  `id % V` hashing for IDs outside `[0, V)`. Collisions pile up as
  the vocab grows.
- **Dynamic table**: capacity = `V_train_time`, LRU eviction.
  Same total memory as the fixed-size baseline.
- **Oracle**: fixed-size table with `V = max over train+eval` and
  dense reindexing (no hashing). This is the unattainable upper
  bound for comparison.

Report, over three seeds:

| Model | AUC @ end of train | AUC @ end of eval (vocab-shifted) | Collision rate on eval |
|---|---|---|---|
| fixed-size + hash | — | — | high (measurable; per-feature) |
| dynamic (LRU) | — | — | 0 (by construction) |
| oracle | — | — | 0 |

The expected signature: fixed-size and dynamic are close at end-
of-train, but dynamic holds ground on eval while fixed-size's AUC
decays with collision rate.

### 2.5 The three choices worth defending

1. **Which tables to shard non-trivially.** Not every table is
   worth row-wise sharding. The overhead of distributed lookups is
   real; for tables under ~32 MB, DATA_PARALLEL almost always
   wins. Base the cutoff on your profile, state it, and log the
   plan.
2. **Table capacity vs eviction policy.** A dynamic table with
   capacity = ground-truth vocab size behaves like a dense
   reindexed table and never evicts. Capacity = half that
   evicts aggressively and loses cold-item learning. Pick a target
   capacity based on "how often does the vocab fully turn over"
   and state it.
3. **Where to put the collisionless table.** The item-id table
   usually needs it most (new items arrive continuously); the
   smaller categorical tables (country, device) do not. Not every
   table is a candidate; pick one and justify.

## 3. Validation steps

1. **Sharding plan is logged for every run.** `plan.to_string()`
   (or whatever TorchRec exposes) is in the artifact directory.
   Without it the sharding experiment is not reproducible.
2. **Correctness invariant across plans.** For the same seed and
   optimiser, val log-loss should be equal across sharding
   strategies up to NCCL non-determinism (~1e-4). A larger drift
   indicates a plan is losing gradient somewhere (COLUMN_WISE on
   a dim not divisible by world_size, for instance).
3. **Memory per rank is measured post-init, pre-data.**
   `torch.cuda.max_memory_allocated()` right after
   `DistributedModelParallel.__init__`; anything measured later
   includes activations and is not a sharding comparison.
4. **Lookup latency measured with CUDA events.** Not CPU `time`.
   The latency of an embedding lookup on GPU is a GPU-side event
   and requires `cuda.Event.record() + synchronize()`.
5. **Collisionless table has zero collisions by construction.**
   Assert: `len(set(table.id_to_row.values()))
   == len(table.id_to_row)` after any training step. Log the
   count of evictions-per-epoch separately.
6. **Fixed-size baseline collision rate is logged.** For each
   feature, over the eval slice, the fraction of IDs that share a
   row with another ID in the slice. This is the number that
   predicts the AUC gap to the dynamic table.
7. **Vocab-shift fixture is explicit.** The dataset's split
   schema and the rate of new IDs over time are documented. A
   claim that "the dynamic table helps" without a measured
   vocab shift is not supported.
8. **Reproducibility.** Seed set, plan logged, LRU eviction
   policy described, capacity stated.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Sharding sweep: ≥ 3 strategies + mixed | Only default | Two strategies | ≥ 3 strategies + mixed, per-plan metrics |
| Per-plan metrics: memory, lookup latency, comm time, throughput, val loss | ≤ 2 metrics | 3 metrics | All five |
| Correctness invariant checked | Not checked | Loss noted similar | Delta vs reference loss reported; NCCL non-determinism documented |
| Collisionless table implemented | Only described | Implemented, no eviction | Implemented, eviction policy stated, zero-collision asserted |
| Fixed-size + hash baseline | Missing | Baseline run, no collision rate | Baseline run + per-feature collision rate on eval |
| Oracle (dense reindex to max-V) | Missing | Mentioned | Trained and included as upper bound |
| Vocab-shift fixture is explicit | Implicit | Mentioned | Described with rate of new IDs and split timestamps |
| Design rationale on 3 non-obvious choices | None | One obvious choice | Sharding cutoff, capacity vs eviction, which-table-dynamic all defended |
| Reproducibility | Seed unset | Seed set | Seed + sharding plan dump + table capacity + policy name |

A reference-quality submission scores **≥ 14/18** with no zero rows.

## 5. Common mistakes

- **Comparing sharding strategies without pinning the seed.** Two
  plans for the same model should converge to the same loss up to
  NCCL non-determinism. Without a seed, the loss delta you see is
  seed noise, not sharding effect.
- **Measuring memory with `nvidia-smi` instead of the PyTorch
  allocator.** `nvidia-smi` shows the caching allocator's claim,
  not actual usage. `torch.cuda.max_memory_allocated()` is the
  right number for comparing sharding strategies.
- **Using COLUMN_WISE on a table whose dim is not divisible by
  world size.** TorchRec may fall back silently or error out.
  Either make the dim divisible or skip COLUMN_WISE for that
  table.
- **Confusing collisionless with hash-based.** A "hashed
  embedding" with `num_embeddings` set to a prime-near-the-vocab-
  size is still a collision table; it just has a lower collision
  rate. The collisionless property comes from allocating a row
  per unique ID, not from a clever hash.
- **LRU eviction policy that touches the storage tensor on every
  lookup.** A naive implementation does `storage[r] = ...` on
  every eviction which allocates and copies. The reference uses a
  pre-allocated storage + free-list; measure yours.
- **Reporting eval AUC on a fixture that doesn't actually shift
  vocab.** If the eval slice has IDs that all appeared in training,
  the fixed-size + hash baseline is not under pressure, and the
  dynamic table's advantage disappears. Measure the collision
  rate on eval; if it's 0, the fixture is wrong.
- **Not evicting during the experiment.** If capacity is set so
  large that eviction never fires, the dynamic table never
  demonstrates its advantage or its cost. Either reduce capacity
  or add synthetic cold IDs.
- **Reporting "Monolith parity" based on a toy fixture.** The
  real Monolith is a distributed, PS-backed system with
  consistency semantics this exercise's reference does not
  replicate. Describe what your implementation *does* capture
  (collisionless row assignment, LRU eviction) and what it does
  not (distributed storage, async gradient aggregation).

## 6. References

- **TorchRec** — Meta's library for sharded embedding tables;
  `EmbeddingShardingPlanner`, `ShardingType`,
  `DistributedModelParallel`. <https://pytorch.org/torchrec/>
- **TorchRec sharding types documentation** —
  `TABLE_WISE`, `ROW_WISE`, `COLUMN_WISE`, `DATA_PARALLEL`
  and the planner's contract.
  <https://pytorch.org/torchrec/concepts.html>
- **Monolith** — Liu, Z. et al., "Monolith: Real Time
  Recommendation System With Collisionless Embedding Table",
  2022; the collisionless-table paper from Bytedance.
  <https://arxiv.org/abs/2209.07663>
- **DLRM paper** — Naumov, M. et al., 2019; the backbone being
  sharded here. <https://arxiv.org/abs/1906.00091>
- **MLPerf Training: recommendation** — the Criteo 1 TB
  benchmark referenced for scale.
  <https://mlcommons.org/benchmarks/training/>
- **NCCL** — the collective-communication library behind the
  sharded lookups. <https://developer.nvidia.com/nccl>
- **Zero / FSDP context** — the dense counterpart of this
  story; good to cite for readers who know dense parallelism
  but not sparse. <https://pytorch.org/docs/stable/fsdp.html>
- **OWASP Machine Learning Security Top 10** — ML06 (AI Supply
  Chain Attacks) applies because the sharded embedding table
  travels with the model artifact and its provenance has to be
  tracked end-to-end.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — "Steal ML Model" and "Steal Model Artifacts"
  techniques are relevant: a 100 GB sharded embedding is a
  non-trivial exfil target. <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework** — the Manage function
  frames the eviction-policy decision (how much past behaviour
  do we forget vs. how much storage do we pay); the Measure
  function frames the per-plan metric panel.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-105 [exercise-01 — DLRM on Criteo](../exercise-01-dlrm-training-on-criteo-with-torchrec/SOLUTION.md) — the backbone this exercise shards.
- Mod-103 [exercise-01 — Feature Hierarchy](../../mod-103-features-feature-stores-and-parity/exercise-01-feature-hierarchy-authoring-for-one-surface/SOLUTION.md) — where the vocab-shift fixture's "which features drift" question is first framed.
- Mod-111 — serving, MLOps, continuous training; the sharded
  artifact's deployment story continues there.
