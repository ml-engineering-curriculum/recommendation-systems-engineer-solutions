# exercise-02 — TorchRec Embedding Sharding and Warm-Start Reload — Reference Solution

## 1. Solution overview

Industrial recsys ranker embedding tables (users, items, cross
IDs) routinely exceed single-GPU HBM — a 100 M-row item table at
128 dim in fp32 is 50 GB before any optimizer state. The team
needs two things to operate such a model:

1. A **sharding plan** that splits each embedding table across
   GPUs and workers so the forward/backward pass fits in memory
   and the all-to-all traffic for lookup/pooling is minimised.
2. A **warm-start reload** that restores the model from
   checkpoint when the fleet topology changes (GPU count, host
   layout) without silently reshuffling rows and corrupting the
   embedding space.

TorchRec (`pytorch/torchrec`) is Meta's open-source library
for both. Its building blocks are `EmbeddingBagCollection` /
`EmbeddingCollection` (a logical set of tables),
`DistributedModelParallel` (DMP; wraps the model), the
`EmbeddingShardingPlanner` (produces a `ShardingPlan`), and
sharded state-dict APIs (`get_state_dict`, `load_state_dict`)
that let one checkpoint reload onto a different world size.

Four structural choices define the deliverable:

1. **Which sharding type per table.** `table-wise`, `row-wise`,
   `column-wise`, `table-row-wise`, and `data-parallel` each have
   a different communication/memory profile. One table rarely
   wants the same sharding as its neighbours.
2. **Which planner and which objective.** TorchRec's
   `EmbeddingShardingPlanner` can plan against latency, memory,
   or balanced; the submitter picks one and defends the choice.
3. **Which checkpoint format.** A plain `torch.save(state_dict)`
   is topology-bound and will not reload onto a different number
   of GPUs. A sharded state dict (`ShardedTensor` /
   `DTensor` / `torchsnapshot`) is the correct choice; the
   submission demonstrates reload across world sizes.
4. **Which warm-start invariants hold.** Row 42 must still be
   row 42 after reload, regardless of which shard it lives on.
   A plan that changes the row-to-id mapping silently corrupts
   the embedding space.

A reference-quality submission produces:

1. A **model definition** using `EmbeddingBagCollection` /
   `EmbeddingCollection` with 2+ tables of different sizes.
2. A **sharding plan** justified table-by-table.
3. A **training script** that uses `DistributedModelParallel`
   and checkpoints with sharded state dicts.
4. A **warm-start reload script** that loads the checkpoint onto
   a different world size and verifies row-to-id invariance.
5. A **validation protocol** (numerical parity against
   single-GPU baseline, lookup correctness after reshard).

Related solutions:

- [exercise-01 — Latency budget authoring](../exercise-01-latency-budget-authoring-for-a-50ms-recsys-surface/SOLUTION.md)
  — the ranker-inference stage's 15 ms P99 is what sharding
  must respect at serve time.
- [exercise-04 — Triton + ONNX serving](../exercise-04-triton-serving-with-batch-aware-latency-plus-onnx-export/SOLUTION.md)
  — exporting a sharded model for inference without re-training.
- [exercise-05 — Continuous training + backfill-safe deploy](../exercise-05-continuous-training-and-backfill-safe-deploy-recipe/SOLUTION.md)
  — the lifecycle around which this checkpoint is produced and
  rolled out.
- Mod-105 [exercise-01 — DLRM-style multi-task ranker](../../mod-105-deep-ranking-models-and-multitask/) —
  the model shape whose embedding tables this exercise shards.

## 2. Worked implementation

### 2.1 Model definition (two tables, intentionally asymmetric)

```python
# model/ranker.py
import torch
import torch.nn as nn
from torchrec.modules.embedding_configs import EmbeddingBagConfig
from torchrec.modules.embedding_modules import EmbeddingBagCollection
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor


EMBEDDING_CONFIGS = [
    # ~100M-row item table, 128-dim: ~50 GB in fp32. Must shard.
    EmbeddingBagConfig(
        name="item_table",
        embedding_dim=128,
        num_embeddings=100_000_000,
        feature_names=["item_id"],
        pooling=None,  # per-row lookup, not pooled
    ),
    # ~10M-row user table, 64-dim: ~2.5 GB. Fits one GPU, but we still
    # shard row-wise so the all-to-all pattern is uniform across tables.
    EmbeddingBagConfig(
        name="user_table",
        embedding_dim=64,
        num_embeddings=10_000_000,
        feature_names=["user_id"],
        pooling=None,
    ),
]


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.ebc = EmbeddingBagCollection(
            tables=EMBEDDING_CONFIGS,
            device=torch.device("meta"),  # populated by DMP
        )
        self.over = nn.Sequential(
            nn.Linear(128 + 64, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, kjt: KeyedJaggedTensor) -> torch.Tensor:
        pooled = self.ebc(kjt)  # KeyedTensor: per-feature pooled embeddings
        item_e = pooled["item_id"]
        user_e = pooled["user_id"]
        x = torch.cat([user_e, item_e], dim=1)
        return self.over(x).squeeze(-1)
```

Two deliberate choices to defend in the write-up:

- **Two tables, two sizes.** A single-table example is too easy;
  the planner has no interesting decision to make. The 50 GB /
  2.5 GB split forces the plan to pick different sharding types
  per table (table-wise for the small one is cheap; row-wise is
  mandatory for the big one).
- **`device="meta"`.** `EmbeddingBagCollection` is constructed on
  the meta device so no HBM is consumed before DMP wraps it.
  Constructing on a real device first is the #1 OOM on tables
  bigger than one GPU.

### 2.2 Sharding plan

```python
# train/plan.py
import torch.distributed as dist
from torchrec.distributed.planner import EmbeddingShardingPlanner, Topology
from torchrec.distributed.planner.types import ParameterConstraints
from torchrec.distributed.types import ShardingType
from torchrec.distributed.model_parallel import DistributedModelParallel
from torchrec.distributed.embeddingbag import EmbeddingBagCollectionSharder

from model.ranker import Ranker


def make_sharded_model(world_size: int, local_rank: int, device: torch.device):
    model = Ranker()

    topology = Topology(
        world_size=world_size,
        compute_device=device.type,
    )

    # Constrain item_table to row-wise (big, benefits from row-wise all-to-all);
    # user_table can be table-wise (small, fits one rank, cheap gather).
    constraints = {
        "item_table": ParameterConstraints(
            sharding_types=[ShardingType.ROW_WISE.value],
        ),
        "user_table": ParameterConstraints(
            sharding_types=[ShardingType.TABLE_WISE.value],
        ),
    }

    planner = EmbeddingShardingPlanner(topology=topology, constraints=constraints)
    plan = planner.collective_plan(model, [EmbeddingBagCollectionSharder()],
                                   pg=dist.group.WORLD)

    sharded = DistributedModelParallel(
        module=model,
        device=device,
        plan=plan,
    )
    return sharded, plan
```

Per-table rationale (what the submission must justify):

| Table | Rows | Dim | Memory (fp32) | Sharding | Why |
|---|---|---|---|---|---|
| `item_table` | 100 M | 128 | ~50 GB | `ROW_WISE` | Does not fit one GPU; row-wise splits rows across all ranks and uses a balanced all-to-all for lookups; load imbalance is tolerable because row ownership is uniform. |
| `user_table` | 10 M | 64 | ~2.5 GB | `TABLE_WISE` | Fits one GPU; keeping the whole table on one rank avoids the all-to-all cost for the small table entirely. |

Three other sharding types to name and discard (and *why*):

- **`DATA_PARALLEL`** — replicates the whole table on every rank.
  Correct for tables < 100 MB that every rank reads frequently;
  wrong here because `item_table` is 50 GB.
- **`COLUMN_WISE`** — splits the embedding dimension across ranks.
  Useful when `embedding_dim` is unusually large (e.g. 1024+);
  our dims are 128 and 64 so the comms overhead outweighs the
  gain.
- **`TABLE_ROW_WISE`** — row-wise within a host, table-wise across
  hosts. Appropriate when inter-host bandwidth is the bottleneck
  and tables are mid-sized; overkill for two tables.

### 2.3 Training loop with checkpointing

```python
# train/train.py
import os
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torchrec.optim.keyed import KeyedOptimizerWrapper
from torchrec.optim.rowwise_adagrad import RowWiseAdagrad

from train.plan import make_sharded_model


def setup():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank, dist.get_world_size()


def train(ckpt_dir: str, steps: int):
    local_rank, world_size = setup()
    device = torch.device(f"cuda:{local_rank}")
    model, plan = make_sharded_model(world_size, local_rank, device)

    # Row-wise Adagrad: optimizer state is sharded alongside the embedding table,
    # which is required for a 50 GB table's optimizer state to fit.
    optim = KeyedOptimizerWrapper(
        dict(model.named_parameters()),
        lambda params: RowWiseAdagrad(params, lr=0.01),
    )

    for step in range(steps):
        batch = make_batch(device)  # returns (KeyedJaggedTensor, labels)
        kjt, y = batch
        y_hat = model(kjt)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(y_hat, y.float())
        loss.backward()
        optim.step()
        optim.zero_grad()

        if (step + 1) % 1000 == 0:
            save_sharded_checkpoint(model, optim, ckpt_dir, step + 1)


def save_sharded_checkpoint(model, optim, ckpt_dir: str, step: int):
    """Sharded checkpoint using torch.distributed.checkpoint.

    The on-disk layout is topology-independent: the checkpoint can
    be reloaded onto a different world size and the planner will
    re-shard accordingly.
    """
    state = {
        "model": model.state_dict(),
        "optim": optim.state_dict(),
        "step": step,
    }
    dcp.save(state_dict=state, storage_writer=dcp.FileSystemWriter(f"{ckpt_dir}/step_{step}"))
```

Two choices to defend:

- **`RowWiseAdagrad` (or equivalent row-wise optimizer).** With a
  dense optimizer like Adam, each embedding row carries two extra
  fp32 tensors of the same size — tripling HBM. Row-wise
  Adagrad/Adam keeps one scalar per row and is the standard
  choice for TorchRec embedding tables.
- **`torch.distributed.checkpoint` (DCP), not `torch.save`.**
  `torch.save` writes the local shard of each rank into a file
  bound to that rank's role in the current plan; it will not
  replan on reload. DCP writes a plan-neutral format that
  reloads cleanly onto a different world size.

### 2.4 Warm-start reload across world sizes

```python
# train/warm_start.py
import torch
import torch.distributed.checkpoint as dcp
from train.plan import make_sharded_model


def warm_start(ckpt_path: str, world_size: int, local_rank: int, device):
    """Load a sharded checkpoint produced by an N-rank job onto an M-rank job.

    The row-to-id invariant we rely on: for any table T with
    num_embeddings = R and any row index r ∈ [0, R), the embedding
    vector at row r before save equals the vector at row r after
    reload, regardless of which rank r lives on now.
    """
    model, _plan = make_sharded_model(world_size, local_rank, device)
    optim_state = {}  # built below

    state = {
        "model": model.state_dict(),
        "optim": optim_state,
        "step": 0,
    }
    dcp.load(state_dict=state, storage_reader=dcp.FileSystemReader(ckpt_path))
    model.load_state_dict(state["model"])
    return model, state["step"]
```

The invariant worth repeating in the solution write-up: **a shard
is a view, not the identity of a row.** The sharding plan maps
row indices to ranks; it does not renumber rows. A plan change
(N → M ranks, row-wise → table-row-wise) moves the vector for
row 42 to a different GPU, but the vector itself is unchanged.
Breaking this invariant — e.g., by writing the state dict
without using DCP, or by re-hashing row indices on load —
silently corrupts every downstream recommendation.

### 2.5 Sanity-check lookups after reshard

```python
# tests/test_warm_start.py
import torch
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
from train.warm_start import warm_start


def _probe_kjt(device):
    # Deterministic: a handful of ids whose embeddings are inspected.
    return KeyedJaggedTensor.from_offsets_sync(
        keys=["item_id", "user_id"],
        values=torch.tensor([42, 100, 123456, 7, 99, 2024], device=device),
        offsets=torch.tensor([0, 3, 6], device=device),
    )


def test_row_stability(before_ckpt, after_ckpt, device):
    """Probe the same IDs before and after a reshard. Embeddings must match."""
    model_a, _ = warm_start(before_ckpt, world_size=4, local_rank=0, device=device)
    probe = _probe_kjt(device)
    pooled_a = model_a.module.ebc(probe)

    # Now reshard onto 8 ranks (requires an 8-rank job; conceptually shown).
    model_b, _ = warm_start(after_ckpt, world_size=8, local_rank=0, device=device)
    pooled_b = model_b.module.ebc(probe)

    for key in ["item_id", "user_id"]:
        torch.testing.assert_close(pooled_a[key], pooled_b[key], atol=0, rtol=0)
```

Numerical equality (atol=0, rtol=0) is the right bar here — the
reshard reads the same bytes from disk; any difference is a bug.

### 2.6 Planner trade-off summary

The planner chooses per table from the sharding types below. The
submission should include this table as its decision record.

| Sharding type | Memory per rank | Comms | When to use |
|---|---|---|---|
| `DATA_PARALLEL` | Full table on every rank | None at lookup; AllReduce on grads | Tables < ~100 MB; cold-start lookups dominate |
| `TABLE_WISE` | Full table on one rank | AlltoAll (indices + gradients) | Small tables that still shouldn't be replicated |
| `ROW_WISE` | `rows/W × dim` per rank | AlltoAll (indices + embeddings) | Tables too big for one rank; uniform access patterns |
| `COLUMN_WISE` | `rows × dim/W` per rank | AlltoAll on columns | Very wide embeddings (dim ≥ ~1024) |
| `TABLE_ROW_WISE` | Row-wise within host, table-wise across hosts | Hierarchical AlltoAll | Multi-host jobs with limited inter-host bandwidth |

## 3. Validation steps

1. **Parity with single-GPU baseline.** Train the same model with
   the same seed for 100 steps, single GPU + dense embedding
   (same shapes, same init). Sharded training with 4 GPUs must
   produce loss within ~1 % of single-GPU after 100 steps. Larger
   gaps mean the sharded optimizer is using a different update
   rule or the embedding init is non-deterministic.
2. **Reload onto a different world size.** Save the checkpoint
   from a 4-rank job; reload it onto a 2-rank and an 8-rank job
   and compare the pooled embeddings on a fixed probe KJT. Must
   match bitwise.
3. **Row-to-id invariant.** On the probe KJT, the embedding for
   `item_id = 42` before save must equal the embedding for
   `item_id = 42` after reload. Difference = silent data
   corruption.
4. **OOM-free on target topology.** Run a 1-step forward on the
   planned topology before training starts. `torch.cuda.memory_
   allocated` on each rank should be ≤ 85 % of device memory with
   the optimizer state included. OOM on step 1 means the planner
   gave you a plan the hardware cannot support.
5. **Checkpoint restore time is ≤ training-step budget × N.**
   Sharded restore runs in parallel across ranks; it should be
   faster than naive restore. Report wall-clock restore time
   versus the number of ranks; sub-linear scaling flags a storage
   bottleneck.
6. **Shardable embedding rows are contiguous in the state dict.**
   `print(model.state_dict()["ebc.embedding_bags.item_table.weight"]`
   should give a `ShardedTensor` with a single `LocalShard`
   covering `[start, end)` rows, not a scattered set of row
   indices.
7. **No silent re-shard on load.** The planner is called with the
   same `constraints` dict on load as on save. If `constraints`
   change between save and load, the plan will change silently
   and the row-to-id invariant may still hold (DCP is plan-
   neutral) but the comms pattern will be different; the
   submission must state whether re-planning on load is expected.
8. **Gradient-sync correctness.** On a two-rank job with
   deterministic sampling, the row with `item_id = 7` receives a
   gradient from rank 0 and must apply that gradient even though
   row 7 may live on rank 1 under row-wise sharding. Verify by
   stepping the optimizer and checking the embedding changed on
   the owning rank.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Model uses `EmbeddingBagCollection` / `EmbeddingCollection` on meta device | Dense `nn.Embedding` | TorchRec module on cuda | TorchRec module on meta, DMP-wrapped |
| At least two tables with different sizes | One table | Two identical tables | Two asymmetric tables with a documented reason |
| Sharding plan justified per table | Not justified | One table justified | Each table's sharding named + alternatives discussed |
| Row-wise (or table-row-wise) optimizer | Dense Adam | Row-wise mentioned | Row-wise used + memory reduction explained |
| Checkpoint via DCP / torchsnapshot | `torch.save` | DCP mentioned, not run | DCP used in a working save/load pair |
| Reload onto a different world size | Not attempted | Described | Working test, bit-equal embeddings |
| Row-to-id invariant explained and tested | Not mentioned | Mentioned | Tested with probe KJT and strict equality |
| Validation parity with single-GPU | None | Qualitative | Quantitative (< 1 % loss gap in 100 steps) |
| OOM-free plan check at startup | None | Afterthought | Explicit startup check with reported HBM utilisation |
| Plan trade-off table | None | Named types | All 5 types + per-table decision |

A reference-quality submission scores **≥ 14/20** with no zero
rows.

## 5. Common mistakes

- **Constructing embedding tables on a real device.** Build them
  on `torch.device("meta")` and let DMP place shards. Materialising
  on `cuda:0` first runs out of memory on any table larger than one
  GPU.
- **Using `torch.save`.** The resulting file is bound to the
  current topology and the current rank's shard. It will not
  reload onto a different world size. Use
  `torch.distributed.checkpoint` (DCP) or `torchsnapshot`.
- **Dense optimizer on a sparse table.** Adam/AdamW carries two
  fp32 moments per row, tripling HBM. Use `RowWiseAdagrad` or
  `RowWiseAdam` for anything bigger than one GPU per shard.
- **Picking one sharding type for every table.** `ROW_WISE` for a
  2 MB table pays all-to-all cost for no benefit; `TABLE_WISE` for
  a 50 GB table OOMs the receiving rank. Plan per table.
- **Reshuffling row indices on reshard.** The embedding space is
  defined by the row-to-id map. Any transform that renumbers rows
  (e.g., "sort by frequency during checkpoint") breaks every
  downstream consumer of the embeddings.
- **Forgetting the item-id → row-id table.** The sparse feature
  pipeline (hashing or a direct lookup table) must be versioned
  alongside the checkpoint. A model that is reloaded with a
  different hash is pointing at the wrong rows.
- **Benchmarking on a single host.** The interesting bottlenecks
  (inter-host alltoall) only appear on a multi-host topology.
  Report numbers on the production-shape topology, not a
  convenient 8-GPU single node.
- **Treating "the plan" as fixed.** Fleet topology changes (GPU
  types, node counts) change the right plan. Re-plan when
  topology changes and re-validate parity.

## 6. References

- **TorchRec (official).** `pytorch/torchrec` — the Meta library
  this exercise builds on. Covers `EmbeddingBagCollection`,
  `DistributedModelParallel`, `EmbeddingShardingPlanner`, and
  the sharded state-dict APIs.
  <https://pytorch.org/torchrec/>
- **Mudigere, D. et al.** "Software-Hardware Co-design for Fast
  and Scalable Training of Deep Learning Recommendation Models."
  ISCA 2022. The ZionEX / TorchRec paper that motivates row-wise
  sharding for very large embedding tables.
  <https://arxiv.org/abs/2104.05158>
- **Naumov, M. et al.** "Deep Learning Recommendation Model for
  Personalization and Recommendation Systems." arXiv:1906.00091,
  2019. The DLRM paper that fixed the two-table (sparse + dense)
  shape this exercise uses as a reference.
  <https://arxiv.org/abs/1906.00091>
- **PyTorch Distributed Checkpoint (DCP).** `torch.distributed.
  checkpoint` — plan-neutral sharded save/load used for the
  warm-start reload.
  <https://pytorch.org/docs/stable/distributed.checkpoint.html>
- **torchsnapshot.** Alternative sharded-checkpoint library with
  built-in resume semantics; interoperable with DMP state dicts.
  <https://pytorch.org/torchsnapshot/>
- **OWASP Machine Learning Security Top 10.** `ML05 Model Theft`
  — checkpointed embedding tables are the single largest piece
  of recoverable IP in a recsys; their checkpoint-at-rest storage
  is a documented asset.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** `AML.T0044 Full ML Model Access` — a stolen
  checkpoint recovers the embedding table. The warm-start reload
  path must respect access controls on the checkpoint bucket.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** The Govern function
  requires model-provenance records; a checkpoint whose
  training plan, data version, and code commit are not recorded
  cannot be governed.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- [exercise-01 — Latency budget authoring](../exercise-01-latency-budget-authoring-for-a-50ms-recsys-surface/SOLUTION.md)
  — the ranker-inference latency this sharding must respect at
  serve time.
- [exercise-04 — Triton + ONNX serving](../exercise-04-triton-serving-with-batch-aware-latency-plus-onnx-export/SOLUTION.md)
  — how a sharded training model is exported for inference.
- [exercise-05 — Continuous training + backfill-safe deploy](../exercise-05-continuous-training-and-backfill-safe-deploy-recipe/SOLUTION.md)
  — the lifecycle around which this checkpoint is produced.
