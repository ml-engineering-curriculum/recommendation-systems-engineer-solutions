# exercise-01 — DLRM Training on Criteo with TorchRec — Reference Solution

## 1. Solution overview

This exercise asks the learner to train **DLRM** (Deep Learning
Recommendation Model) on the Criteo 1 TB Click Logs dataset (or the
smaller Criteo Kaggle Display Advertising dataset as a fixture)
using **Meta's TorchRec**, and to report a defensible binary cross-
entropy / log-loss number on a held-out slice.

DLRM is the canonical deep ranking model: a stack of dense features
goes through a bottom MLP, categorical features go through
**embedding tables** (one per sparse feature), and all
representations are combined via **pairwise feature interactions**
(an element-wise inner product between every pair of dense + sparse
vectors) before a top MLP produces the logit. It is the model the
MLPerf recommendation benchmark uses because it stresses the two
pieces that matter at ranking scale: **sparse embedding lookups**
and **dense MLP compute**.

TorchRec is Meta's PyTorch library for exactly that shape: it
provides `EmbeddingBagCollection` / `EmbeddingCollection` for
ID lookups, **sharders** that place tables across GPUs (row-wise,
column-wise, table-wise, data-parallel), and the `DistributedModelParallel`
wrapper that ties sharded embeddings to a replicated DDP dense
tower.

A reference-quality submission produces:

1. A dataset preparation step that converts raw Criteo TSVs into
   fixed-vocab integer IDs for the 26 categorical features and
   logged floats for the 13 dense features.
2. A `DLRM` module that composes a bottom MLP, an
   `EmbeddingBagCollection`, a pairwise-dot interaction, and a top MLP.
3. A training loop using `DistributedModelParallel` with a declared
   sharding plan (even single-GPU runs declare the plan; it matters
   when you scale).
4. Reported **val log-loss** and **val AUC** on a time-based or
   positional held-out slice, with the **Criteo baseline log-loss
   of ~0.4435** as a sanity check only (the benchmark target cited
   in the TorchRec README and MLPerf; see §6). Exact numbers depend
   on the Criteo variant used.

This exercise and [exercise-06](../exercise-06-embedding-sharding-and-monolith-style-collisionless-table/SOLUTION.md)
share the same embedding backbone; the sharding plan here is the
"single-table, single-rank happy path" that exercise-06 then
stresses.

## 2. Implementation

### 2.1 Pipeline shape

```
raw Criteo TSV (13 dense I_1..I_13, 26 sparse C_1..C_26, label 0/1)
          │
          ▼
┌─────────────────────────────────────────────────────────────────┐
│ Preprocessing (one-shot, before training)                       │
│   dense    : log(1 + max(x, 0)); impute missing to 0            │
│   sparse   : frequency-threshold rare IDs to a shared OOV       │
│              then dense-reindex to [0, |V_f|)                   │
│   split    : day 0–22 train, day 23 val (time-based)            │
└───────────────────────────┬─────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│ TorchRec DLRM                                                   │
│   bottom_mlp(dense)  → d-dim vector                             │
│   ebc(sparse KJT)    → list of 26 d-dim vectors                 │
│   interaction        → upper-triangle pairwise dot products     │
│   top_mlp([dense||interactions])  → logit                       │
└───────────────────────────┬─────────────────────────────────────┘
                            ▼
                BCEWithLogitsLoss, Adagrad or row-wise Adam
                reported: val log-loss, val AUC
```

### 2.2 Dataset contract

```
label          int8   in {0,1}; 1 = click, 0 = no click
I_1..I_13      int32  dense integers; may be -1/NaN (missing). Transform: log(1 + max(x,0))
C_1..C_26      hashed int64; each column has its own vocabulary V_f
```

Reference preprocessing choices:

- **Frequency threshold.** On the Criteo Kaggle set, drop IDs that
  appear fewer than 15 times in training and map them to a single
  shared OOV id per feature. The Criteo 1 TB benchmark configuration
  uses the same thresholding approach — see the MLPerf reference
  (§6). State the threshold explicitly; different thresholds move
  log-loss by 0.001–0.003.
- **Dense log transform.** `x → log(1 + max(x, 0))` is the original
  DLRM transform (Naumov et al., 2019). Learners who normalise with
  z-score should justify it; it makes the first MLP layer easier to
  initialise but changes the comparison to published baselines.
- **Time-based split.** Criteo 1 TB has 24 days (day 0..day 23).
  Use day 23 as validation, days 0–22 as training. The Kaggle set
  is a single week; use the last 10% as validation. Random 10%
  splits leak user-level state and inflate AUC.

### 2.3 Model definition

```python
# model.py
import torch
import torch.nn as nn
from torchrec.modules.embedding_configs import EmbeddingBagConfig
from torchrec.modules.embedding_modules import EmbeddingBagCollection
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

DENSE_DIM = 13
EMB_DIM   = 128  # must match bottom_mlp output; see §2.6

def mlp(layer_sizes, activation=nn.ReLU, final_linear=True):
    layers = []
    for i in range(len(layer_sizes) - 1):
        layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
        if i < len(layer_sizes) - 2 or not final_linear:
            layers.append(activation())
    return nn.Sequential(*layers)


class DLRM(nn.Module):
    def __init__(self, ebc: EmbeddingBagCollection,
                 dense_in: int = DENSE_DIM,
                 bottom_mlp_dims=(512, 256, EMB_DIM),
                 top_mlp_dims=(512, 256, 1)):
        super().__init__()
        self.ebc = ebc
        self.bottom_mlp = mlp([dense_in, *bottom_mlp_dims])
        # interaction yields C(n+1, 2) pairwise dots where n = #sparse features
        n_sparse = len(ebc.embedding_bag_configs())
        n_feats = n_sparse + 1  # include the dense vector itself
        interaction_dim = (n_feats * (n_feats - 1)) // 2
        self.top_mlp = mlp([EMB_DIM + interaction_dim, *top_mlp_dims],
                           final_linear=True)

    def _interaction(self, dense_vec, sparse_vecs):
        # Stack [B, n_feats, d]
        T = torch.cat([dense_vec.unsqueeze(1), sparse_vecs], dim=1)
        Z = torch.bmm(T, T.transpose(1, 2))            # [B, n_feats, n_feats]
        iu = torch.triu_indices(Z.size(1), Z.size(2), offset=1, device=Z.device)
        return Z[:, iu[0], iu[1]]                      # [B, C(n,2)]

    def forward(self, dense: torch.Tensor, sparse_kjt: KeyedJaggedTensor):
        d = self.bottom_mlp(dense)                     # [B, EMB_DIM]
        pooled = self.ebc(sparse_kjt).to_dict()        # {feat_name: [B, EMB_DIM]}
        s = torch.stack([pooled[k] for k in sorted(pooled.keys())], dim=1)
        z = self._interaction(d, s)                    # [B, C(n+1,2)]
        logit = self.top_mlp(torch.cat([d, z], dim=-1))
        return logit.squeeze(-1)
```

Two properties the review will check:

- **Bottom-MLP output dim equals embedding dim.** The pairwise dot
  only works if `d` and every sparse vector live in the same ℝ^EMB_DIM.
  A silent mismatch becomes a shape error here (good), but learners
  sometimes paper over it by projecting the dense vector *after* the
  interaction — which drops the dense/sparse symmetry the paper
  relies on. Keep the projection *before* the interaction.
- **Deterministic feature order.** `pooled` is a dict; without a
  stable sort, two runs can concatenate sparse vectors in different
  orders and the top-MLP input distribution shifts. Sort the keys
  (or pass a fixed list) everywhere.

### 2.4 EmbeddingBagCollection and sharding plan

```python
# ebc.py
from torchrec.distributed.types import ShardingType
from torchrec.distributed.planner import EmbeddingShardingPlanner, Topology
from torchrec.distributed.model_parallel import DistributedModelParallel

SPARSE_FEATS = [f"C_{i}" for i in range(1, 27)]

def build_ebc(vocab_sizes: dict[str, int]) -> EmbeddingBagCollection:
    tables = [
        EmbeddingBagConfig(
            name=f"t_{f}",
            embedding_dim=EMB_DIM,
            num_embeddings=vocab_sizes[f],
            feature_names=[f],
            pooling="SUM",     # SUM is standard for DLRM; MEAN for variable-length bags
        )
        for f in SPARSE_FEATS
    ]
    return EmbeddingBagCollection(tables=tables, device=torch.device("meta"))


def wrap_model_for_train(model, device, world_size):
    topology = Topology(world_size=world_size, compute_device="cuda")
    plan = EmbeddingShardingPlanner(topology=topology).plan(
        module=model,
        sharders=[  # one sharder per module type
            # table-wise for small tables; row-wise for the biggest; the planner picks
        ],
    )
    return DistributedModelParallel(model, plan=plan, device=device)
```

Why `device="meta"` here: TorchRec allocates the actual table
storage during `DistributedModelParallel.__init__` based on the
sharding plan. Allocating a 100 M-row table on `cuda` first and then
re-sharding wastes both memory and startup time.

### 2.5 Training loop

```python
# train.py
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torchrec.optim.keyed import CombinedOptimizer, KeyedOptimizerWrapper
from torchrec.distributed.model_parallel import DistributedModelParallel
from torchrec.optim.apply_optimizer_in_backward import apply_optimizer_in_backward

def main(cfg):
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    device = torch.device(f"cuda:{rank}")

    ebc = build_ebc(cfg.vocab_sizes)
    apply_optimizer_in_backward(
        torch.optim.Adagrad, ebc.parameters(), {"lr": 0.05})
    model = DLRM(ebc)
    model = wrap_model_for_train(model, device, world_size=dist.get_world_size())

    dense_opt = KeyedOptimizerWrapper(
        dict(model.named_parameters()),
        lambda p: torch.optim.Adam(p, lr=1e-4))
    opt = CombinedOptimizer([dense_opt])   # embedding opt is attached in-backward

    loader = DataLoader(cfg.train_ds, batch_size=cfg.batch_size,
                        num_workers=4, pin_memory=True,
                        collate_fn=cfg.collate_fn)

    loss_fn = torch.nn.BCEWithLogitsLoss()
    for step, batch in enumerate(loader):
        dense, kjt, label = batch
        dense, label = dense.to(device), label.to(device)
        logit = model(dense, kjt.to(device))
        loss = loss_fn(logit, label.float())
        loss.backward()
        opt.step()
        opt.zero_grad()
        if step % cfg.log_every == 0 and rank == 0:
            print(f"step={step} loss={loss.item():.4f}")
```

Why these particular choices:

- **Row-wise Adagrad on embeddings via `apply_optimizer_in_backward`.**
  Embedding gradients are sparse; a dense optimiser step is
  catastrophically slow on tables with 10^7+ rows. Adagrad is the
  TorchRec DLRM example's default and the MLPerf reference's choice.
- **Separate dense and sparse optimisers.** A single optimiser cannot
  express "sparse Adagrad on embeddings, dense Adam on MLP" cleanly.
  `CombinedOptimizer` holds one per parameter group.
- **BCE with logits**, not BCE after sigmoid: the fused kernel is
  numerically stable at both tails of the logit distribution.

### 2.6 The three choices worth defending

A reference writeup picks these three (or substitutes equivalent
non-obvious choices) and spends 3–5 sentences on each.

1. **Embedding dim = 128.** The original DLRM and MLPerf
   configurations use 128 for Criteo 1 TB. At 128 dim × 4 bytes ×
   ~40 M total unique IDs across 26 features, the table footprint
   is ~20 GB — fits on one A100 80 GB after sharding, but not
   much slack. Smaller dims (64) lose log-loss; larger dims (256)
   gain little and double the memory.
2. **Pairwise-dot interaction, not concatenation or cross-net.**
   DLRM's point is to make the second-order interaction explicit
   and cheap. Concatenating the raw embeddings works but costs the
   top-MLP a parameter blowup; a cross-net (mod-105 exercise-02)
   is a strictly richer alternative but a different model class.
   State which you chose and why.
3. **Table-wise sharding for small tables, row-wise for the
   largest.** On Criteo, the C_1 table (hashed to ~10 M rows) is
   much larger than C_17 (~10 k). Row-wise sharding splits big
   tables across ranks; table-wise sharding keeps small tables on
   one rank to avoid all-to-all overhead for tiny lookups. Let the
   `EmbeddingShardingPlanner` pick, then **log the plan** — it is
   the only reproducibility artifact that tells future-you which
   tables lived where. See [exercise-06](../exercise-06-embedding-sharding-and-monolith-style-collisionless-table/SOLUTION.md)
   for the full sharding ablation.

### 2.7 Export and evaluation sketch

For this exercise, serving is out of scope — the deliverable stops
at **val log-loss + val AUC**. But the export path matters because
mod-111 will pick up the TorchRec `SavedModel` equivalent (a traced
`DMP` state_dict). Save:

- The sharded embedding state via `torchrec.distributed.model_parallel.DistributedModelParallel.state_dict()`,
  which handles the gather-to-rank-0 by itself.
- The dense module state separately so it can be reloaded without
  the full process group.
- The **vocabulary mapping** used at preprocessing time. Without
  it, a raw TSV cannot be scored by the trained model.

## 3. Validation steps

A reviewer / CI step can walk the deliverable with this sequence.

1. **Shapes agree.** `model(dense_batch, kjt_batch)` returns a 1-D
   tensor of length `batch_size`. The bottom MLP output and every
   embedding bag output share dimension `EMB_DIM`. Assert in a
   test — a `.view(-1, EMB_DIM)` elsewhere is an easy place for a
   silent reshape bug.
2. **Determinism check.** Seed everything (torch, numpy, CUDA
   determinism flags); two forward passes on the same batch produce
   bit-identical logits. If not, there is a dropout layer active in
   eval mode or an operator without determinism.
3. **Vocabulary coverage.** Every ID in the validation set exists
   in the training vocabulary (or maps to the shared OOV). Log the
   OOV rate per feature; a feature with > 20 % OOV at val time
   either had its threshold set wrong or the time split is leaking
   backwards.
4. **Val log-loss and AUC** on a time-based held-out slice. Record
   both numbers. On Kaggle Criteo, learners typically land
   log-loss between 0.44 and 0.46 depending on preprocessing. The
   MLPerf 1 TB reference target is ~0.4435 (log-loss); do not
   claim parity if the fixture is Kaggle, not 1 TB.
5. **Calibration spot-check.** Bin predictions into 10 equal-count
   buckets; the mean predicted probability in each bucket should
   be within a few percentage points of the empirical click rate.
   A log-loss that looks good but a calibration plot that is a
   staircase means the model is ranking well but the probabilities
   are useless — relevant when the downstream expects a
   probability (pacing, pricing).
6. **Sharding plan is logged.** `plan = planner.plan(...)` returns
   an object that can be stringified; dump it to the run directory.
   Without it, the training run is not reproducible on a different
   topology.
7. **Embedding row count matches declared vocab.** For each
   sparse feature, `ebc.embedding_bag_configs()[i].num_embeddings`
   equals the vocab size in the preprocessing artifact. A silent
   off-by-one (forgetting the OOV row) shifts every ID by one and
   corrupts training without a visible error.
8. **No label leakage.** Assert that for a time-based split, every
   validation row has a timestamp strictly after the latest
   training-row timestamp. See
   [mod-103 exercise-04](../../mod-103-features-feature-stores-and-parity/exercise-04-feast-feature-store-end-to-end-with-point-in-time-correctness/SOLUTION.md)
   for the point-in-time correctness contract.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| DLRM structure: bottom MLP + EBC + pairwise dot + top MLP | Wrong topology (e.g., only concatenation, no dot) | Topology present, interaction unclear | All four pieces explicit; bottom-MLP out-dim == EMB_DIM asserted |
| TorchRec primitives used | Rolled own embedding tables | `EmbeddingBagCollection` but no DMP | `EBC` + `DistributedModelParallel` + `apply_optimizer_in_backward` |
| Sharding plan declared and logged | Not mentioned | Default plan without logging | Planner invoked, plan serialised to run directory |
| Preprocessing: dense log transform + sparse freq threshold + OOV row | Raw features | One transform applied | All three explicit; threshold and OOV behaviour justified |
| Time-based val split | Random split | Time split implied, not asserted | Time split asserted with min/max timestamps |
| Val log-loss and AUC reported | Only training loss | One metric | Both; calibration spot-check included |
| Vocabulary artifact saved with model | Not saved | Saved but undocumented | Saved, loaded in eval, OOV rate reported |
| Design rationale on 3 non-obvious choices | None | One obvious choice | Embedding dim, interaction op, sharding choice all defended |
| Determinism / reproducibility | Seed missing | Seed set, no plan log | Seed + plan log + vocab artifact — future-you can rerun |

A reference-quality submission scores **≥ 14/18** with no zero rows.

## 5. Common mistakes

- **Dense MLP output ≠ embedding dim.** The pairwise dot interaction
  requires every term to live in the same vector space. Projecting
  the dense vector *after* the interaction (so dense skips the dot)
  is a different model; it works but is not DLRM. Make the choice
  explicit either way.
- **Hashing sparse IDs with collisions instead of maintaining a
  vocabulary.** TorchRec supports hash-based embeddings, but DLRM
  on Criteo was designed around a dense-reindexed vocabulary.
  Learners who hash with heavy collisions will see higher log-loss
  and will not be able to reconcile with the MLPerf reference.
  See [exercise-06](../exercise-06-embedding-sharding-and-monolith-style-collisionless-table/SOLUTION.md)
  for the collisionless path.
- **Using a single optimiser across embeddings and MLP.** A single
  Adam on everything will OOM on the embedding gradient tensor
  (Adam keeps m/v for every row touched). Sparse Adagrad in-backward
  for embeddings, dense Adam for MLP, is the stock combination.
- **Random 10 % split on Criteo 1 TB.** Criteo rows are time-ordered;
  a random split means the model trains on day-23 rows too and
  evaluates on a slice of day-0 rows. This inflates AUC by a wide
  margin and the result does not reproduce in production. Use a
  time-based split.
- **Not sorting sparse feature keys before stacking.** `ebc(kjt).to_dict()`
  yields a dict; two different Python/Torch versions can iterate it
  in different orders. Sort or pass a canonical list to make the
  top-MLP input deterministic.
- **Reporting only AUC.** AUC is rank-based; a miscalibrated model
  can have a great AUC and still be useless for anything
  downstream that treats the output as a probability. Report
  log-loss too (it is what Criteo competitions rank on).
- **Forgetting the shared OOV row when loading vocabularies at
  eval.** If the training vocab size is V and you forget to add 1
  for OOV in the `EmbeddingBagConfig`, all previously-unseen IDs
  index into legitimate rows and produce nonsense gradients at
  continued training.
- **Reporting the wrong baseline.** The "0.4435 log-loss"
  figure in the TorchRec README is for Criteo 1 TB with a specific
  DLRM configuration, not for the smaller Criteo Kaggle set. Match
  the baseline to the fixture or do not quote it.

## 6. References

- **TorchRec** — Meta's PyTorch library for sharded embeddings.
  <https://pytorch.org/torchrec/>
- **TorchRec DLRM example** — the reference implementation this
  solution mirrors; includes preprocessing scripts for Criteo
  Kaggle and 1 TB.
  <https://github.com/pytorch/torchrec/tree/main/torchrec/github/examples/dlrm>
- **Naumov, M. et al. "Deep Learning Recommendation Model for
  Personalization and Recommendation Systems"** — Facebook / Meta,
  2019; the original DLRM paper.
  <https://arxiv.org/abs/1906.00091>
- **MLPerf Training: recommendation benchmark** — Criteo 1 TB
  DLRM reference, training convergence target, and preprocessing
  contract.
  <https://mlcommons.org/benchmarks/training/>
- **Criteo 1 TB Click Logs** — the 24-day dataset.
  <https://ailab.criteo.com/download-criteo-1tb-click-logs-dataset/>
- **Criteo Display Advertising Challenge (Kaggle)** — the smaller
  fixture most learners should use first.
  <https://www.kaggle.com/competitions/criteo-display-ad-challenge/>
- **OWASP Machine Learning Security Top 10** — ML02 (Data
  Poisoning) and ML06 (AI Supply Chain Attacks) both apply: the
  click signal that trains the model is user-generated, and the
  preprocessing step imports pre-built vocabularies that must be
  provenance-tracked.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — the "Poison Training Data" technique is the
  one to cite when discussing adversarial clicks against a CTR
  model trained on raw logs.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework** — the Measure function
  frames the log-loss / AUC / calibration panel this exercise
  reports; drift of those metrics is what triggers retraining in
  mod-111.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-101 [exercise-02 — Multi-Stage Architecture](../../mod-101-recsys-role-and-multi-stage-architecture/exercise-02-multi-stage-recsys-architecture-diagram-for-one-surface/SOLUTION.md) — where the ranking stage sits in the funnel; DLRM is the canonical model for that stage.
- Mod-103 [exercise-04 — Feast with Point-in-Time Correctness](../../mod-103-features-feature-stores-and-parity/exercise-04-feast-feature-store-end-to-end-with-point-in-time-correctness/SOLUTION.md) — the time-based split and PITR contract referenced in §2.2.
- Mod-105 [exercise-06 — Embedding Sharding](../exercise-06-embedding-sharding-and-monolith-style-collisionless-table/SOLUTION.md) — the sharding plan decisions sketched here are stressed in that exercise.
