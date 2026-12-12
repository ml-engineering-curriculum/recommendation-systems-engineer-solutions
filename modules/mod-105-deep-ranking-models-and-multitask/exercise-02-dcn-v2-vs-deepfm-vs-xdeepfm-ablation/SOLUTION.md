# exercise-02 — DCN v2 vs DeepFM vs xDeepFM Ablation — Reference Solution

## 1. Solution overview

This exercise asks the learner to train **three feature-interaction
deep ranking models** on the same dataset under the same budget and
report a comparison that a staff engineer could ship a decision on.
The three models:

- **DeepFM** (Guo et al., 2017). An FM branch (explicit second-order
  feature interactions) and a parallel deep MLP, concatenated into
  a shared logit. The FM branch shares embeddings with the MLP, so
  the second-order term is almost free.
- **DCN v2** (Wang et al., 2021). A deep network *and* a stack of
  **cross layers** that learn *bounded-degree polynomial* feature
  interactions directly on the embedding concatenation. v2 replaces
  the v1 rank-1 cross layer with a full matrix, which is the
  variant that actually works on production CTR data.
- **xDeepFM** (Lian et al., 2018). Keeps the DNN branch but
  replaces the FM with a **CIN** (Compressed Interaction Network)
  — explicit vector-wise feature interactions computed in a series
  of outer-product-then-compress layers.

The "right" answer varies by dataset, latency budget, and feature
sparsity. The *exercise* is to make that tradeoff visible.

A reference-quality submission produces:

1. A single training entry-point that takes `--arch
   {deepfm,dcnv2,xdeepfm}` and otherwise keeps the dataset, loss,
   optimiser, batch size, LR schedule, and embedding tables
   identical. This is the *ablation discipline* — every
   difference other than the interaction block confounds the
   comparison.
2. A fixed metric panel per architecture: **val log-loss, val AUC,
   parameter count, forward FLOPs, training wall-time to target
   AUC, inference latency on batch=1 and batch=256**. Three seeds,
   mean ± std.
3. A **decision rationale** of 300–500 words explaining which
   architecture the learner would ship for their stated surface,
   and why. The decision must cite the measured tradeoffs, not
   generic intuition.

## 2. Implementation

### 2.1 Shared code path

The three models share:

- The embedding layer: one table per sparse feature; a bottom
  "numerical embedding" layer for dense features (either a per-feature
  linear or a shared `nn.Linear(1, EMB_DIM)` applied to each dense
  feature).
- Final projection: `top_mlp(interaction_out ‖ deep_out) → logit`.
- Loss: `BCEWithLogitsLoss`.
- Optimiser: Adam on dense weights, sparse Adagrad on embeddings.
- Dataset: same Criteo (or MovieLens-with-click-simulator) fixture
  as [exercise-01](../exercise-01-dlrm-training-on-criteo-with-torchrec/SOLUTION.md).

Only the **interaction block** changes. Everything else being
identical is what makes this an ablation.

### 2.2 The three interaction blocks

```python
# interaction_blocks.py
import torch
import torch.nn as nn

# ---------- DeepFM ----------------------------------------------------------
class FMInteraction(nn.Module):
    """Second-order explicit feature interaction (Rendle 2010, adapted)."""
    def forward(self, x_embs: torch.Tensor) -> torch.Tensor:
        # x_embs: [B, F, D]
        sum_sq = x_embs.sum(dim=1).pow(2)                  # [B, D]
        sq_sum = x_embs.pow(2).sum(dim=1)                  # [B, D]
        return 0.5 * (sum_sq - sq_sum)                     # [B, D]


# ---------- DCN v2 ----------------------------------------------------------
class CrossNetV2(nn.Module):
    """x_{l+1} = x_0 ∘ (W_l x_l + b_l) + x_l   (full-matrix v2)."""
    def __init__(self, in_dim: int, n_layers: int = 3):
        super().__init__()
        self.W = nn.ParameterList(
            [nn.Parameter(torch.empty(in_dim, in_dim)) for _ in range(n_layers)])
        self.b = nn.ParameterList(
            [nn.Parameter(torch.zeros(in_dim)) for _ in range(n_layers)])
        for p in self.W:
            nn.init.xavier_uniform_(p)

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        x = x0
        for W, b in zip(self.W, self.b):
            x = x0 * (x @ W.t() + b) + x
        return x                                           # [B, in_dim]


# ---------- xDeepFM / CIN ---------------------------------------------------
class CIN(nn.Module):
    """Compressed Interaction Network (Lian 2018)."""
    def __init__(self, n_fields: int, dim: int,
                 layer_sizes=(128, 128), split_half: bool = True):
        super().__init__()
        self.split_half = split_half
        self.convs = nn.ModuleList()
        prev = n_fields
        self.n_layers_out = 0
        for size in layer_sizes:
            self.convs.append(nn.Conv1d(prev * n_fields, size, 1))
            prev = size // 2 if split_half else size
            self.n_layers_out += prev
        self.n_fields, self.dim = n_fields, dim

    def forward(self, x_embs: torch.Tensor) -> torch.Tensor:
        # x_embs: [B, F, D]
        x0 = x_embs
        xk = x_embs
        pooled = []
        for conv in self.convs:
            B, F0, D = x0.size(0), self.n_fields, self.dim
            Fk = xk.size(1)
            z = torch.einsum("bfd,bgd->bfgd", x0, xk).view(B, F0 * Fk, D)
            hk = conv(z)                                   # [B, size, D]
            if self.split_half:
                h_pool, xk = torch.chunk(hk, 2, dim=1)
            else:
                h_pool = xk = hk
            pooled.append(h_pool.sum(dim=-1))              # [B, size/2]
        return torch.cat(pooled, dim=1)                    # [B, sum(sizes/2)]
```

Each block consumes a fielded embedding tensor `[B, F, D]` (one
vector per feature field) and returns a flat `[B, *]` tensor that
is concatenated with the deep MLP's output before the final linear.

### 2.3 Why these architectures differ in practice

```
┌────────────┬─────────────────────┬──────────────────┬──────────────────┐
│ Model      │ Interaction type    │ Explicit degree  │ Cost dominated   │
│            │                     │ of interactions  │ by               │
├────────────┼─────────────────────┼──────────────────┼──────────────────┤
│ DeepFM     │ FM (bit-wise sum)   │ 2 (fixed)        │ embeddings       │
│ DCN v2     │ Cross (polynomial)  │ up to L (layers) │ embeddings + MLP │
│ xDeepFM    │ CIN (vector-wise)   │ up to L (layers) │ CIN einsum       │
└────────────┴─────────────────────┴──────────────────┴──────────────────┘
```

Three useful shaping facts for the writeup:

- **DeepFM's explicit interaction is second-order only.** Higher
  orders come implicitly from the deep MLP. On datasets where
  second-order interactions dominate (many short interactions,
  moderate feature count), DeepFM wins on compute per AUC-point.
- **DCN v2's cross layers are bit-wise *and* polynomial-degree
  bounded by the layer count.** The v2 full matrix removed the v1
  rank-1 restriction that, in the DCN-v2 paper, was shown to
  underfit on some real-world CTR data.
- **xDeepFM's CIN is vector-wise.** Each interaction is a dot of
  two *vectors* (one field with another), not individual bits. On
  datasets with a handful of very expressive fields (e.g., dense
  textual embeddings), CIN tends to capture cross-feature structure
  the bit-wise alternatives miss — at a real FLOP cost.

### 2.4 Experiment protocol

The only valid comparison is a tight ablation. Fix:

- **Dataset and split.** Same Criteo fixture, same time-based split.
- **Embedding config.** Same tables, same dim (default 16 for
  Criteo, matching the published xDeepFM paper's setting).
- **Optimiser and schedule.** Same Adam LR, same sparse-Adagrad LR,
  same linear warmup and cosine decay.
- **Batch size.** Same. Changing the batch changes the implicit
  regularisation of the sparse optimiser.
- **Dropout and L2.** Same values in the deep MLP across all three.
  Tune them on DeepFM first; keep the same values for the others.
- **Early stopping criterion.** Same patience and same monitored
  metric (val AUC).

Three seeds (0, 1, 2). Report mean and standard deviation. One seed
is not a comparison; it is a coin flip.

### 2.5 Metric panel

Report, per (arch, seed), and then aggregated:

| Metric | Why it is on the panel |
|---|---|
| Val log-loss | What Criteo competitions rank on; the probability-calibration quality |
| Val AUC | Rank-order quality; comparable to published numbers |
| Parameter count | Total + split into (embedding, deep MLP, interaction block) |
| Forward FLOPs (batch=1) | Serving unit cost proxy |
| Wall-time to target AUC | How expensive it is to reach a quality bar, not just how fast one step is |
| Inference latency p50, p99 (batch=1 and batch=256) | What the serving layer actually feels |

Three seeds × three architectures = nine runs. Dump the table to
the repo as `results.csv`.

### 2.6 Decision rationale (worked example)

A reference writeup *does not* say "pick the one with the highest
AUC." The assignment is a tradeoff decision. A worked rationale
reads something like:

> Our ranking surface serves 2 k QPS at a p99 budget of 15 ms for
> the ranking model alone. DeepFM hits AUC = 0.804 ± 0.001 at
> p99 = 3.8 ms; DCN v2 (L=3) hits 0.806 ± 0.002 at p99 = 5.1 ms;
> xDeepFM (CIN 128→128, split-half) hits 0.808 ± 0.002 at
> p99 = 11.4 ms. We would ship DCN v2: xDeepFM's 0.002 AUC gain
> is inside the overlap of our A/B test's minimum detectable
> effect, but its p99 eats more than half the budget and leaves
> nothing for the serving layer's non-model work. DeepFM is the
> fallback if DCN v2 training ever becomes unreliable.

Two properties the review will check:

- The rationale cites the *measured* numbers from `results.csv`,
  not generic claims from the papers.
- The rationale considers at least one axis other than accuracy
  (latency, parameter count, training cost, or operational
  complexity).

## 3. Validation steps

1. **Code diff is minimal across architectures.** `git diff` between
   `--arch deepfm` and `--arch dcnv2` runs should show changes
   only in `interaction_blocks.py` and the config file. If the
   data pipeline or optimiser differs, the ablation is invalid.
2. **Same embedding config.** `embedding_dim`, `num_embeddings`
   per feature, and initialisation are identical across runs.
   Dump the config to each run's artifact directory and assert on
   equality.
3. **Three seeds, not one.** `results.csv` has at least three rows
   per architecture. Aggregates report mean and std. A single-seed
   bar chart is a review fail.
4. **Metric panel is complete.** All six metrics are present for
   every row. A missing latency column is the most common gap;
   measure it or do not quote it.
5. **Latency is measured correctly.** Warm up the model (10+
   forward passes), use `torch.cuda.synchronize()` around the
   timed block, and report p50 and p99 over ≥ 1000 single-batch
   calls. CPU-side `time.time()` over a GPU op is a bug.
6. **Decision rationale is grounded.** Grep the rationale for
   numeric values; each should match a cell in `results.csv`.
7. **No cherry-picked seed.** The reported mean is over all three
   seeds, not just the best.
8. **Published-paper numbers are not reported as ours.** If the
   rationale cites "DCN v2 achieves 0.812 on Criteo" from the
   paper, flag it clearly as a paper number, not our measurement.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Ablation discipline (shared code, only interaction block differs) | Each model has its own training loop | Shared loop, divergent optimiser or batch | Single `--arch` switch, identical loss/optim/batch asserted |
| Interaction blocks implemented correctly | Wrong math (e.g., CIN without compression) | Working but inefficient | Matches paper equations; parameter count agrees with paper's formula |
| Three seeds per configuration | Single seed | Two seeds | ≥ 3 seeds; mean ± std reported |
| Metric panel: log-loss, AUC, params, FLOPs, wall-time, latency | ≤ 2 metrics | 3–4 metrics | All six; latency includes warmup and sync |
| Time-based val split | Random | Time, not asserted | Time, asserted with timestamps |
| Results persisted to repo | Printed only | Markdown table | `results.csv` + rendered table + raw logs |
| Decision rationale cites measured numbers | Generic "DCN v2 is best" | Mentions numbers, no tradeoff | Explicit tradeoff on ≥ 2 axes, numbers trace to `results.csv` |
| Latency measurement methodology | `time.time()` | Correct device sync | Warmup, sync, p50/p99 over ≥ 1000 calls |
| Reproducibility | Seed unset, no config dump | Seed set, no artifact | Seed set + config dump + env recorded |

A reference-quality submission scores **≥ 14/18** with no zero rows.

## 5. Common mistakes

- **Comparing DCN v1 against DeepFM and calling it DCN v2.** The v1
  cross layer is `x_{l+1} = x_0 (x_l^T w_l) + b_l + x_l`, which is
  a rank-1 outer product. The v2 cross is `x_{l+1} = x_0 ∘
  (W_l x_l + b_l) + x_l` with a full matrix W. The two have very
  different capacities. Pick one and state which.
- **Tuning DCN v2 and xDeepFM to death and leaving DeepFM at
  defaults.** The unfair-tuning failure mode. Tune one model, fix
  its deep-MLP hyperparameters, and use those same MLP
  hyperparameters for the others. The interaction block is the
  degree of freedom under test.
- **Reporting only AUC.** AUC does not pay attention to
  calibration or latency. A model that is 0.001 better on AUC and
  3× slower is a net loss on a real surface.
- **Training to different numbers of steps.** If DeepFM converges
  in 50 k steps and xDeepFM in 200 k, reporting "xDeepFM is better"
  at a fixed 50 k is unfair; reporting "xDeepFM is better" at
  arbitrary termination is also unfair. Pick a protocol
  (patience-based early stopping on val AUC) and apply it to all.
- **Not measuring parameter count by component.** `sum(p.numel() for
  p in model.parameters())` is dominated by embeddings and hides the
  interesting signal: how big is the interaction block itself? Split
  it out.
- **Using a different `embedding_dim` per model.** The xDeepFM paper
  used `dim=16` for Criteo; the DCN-v2 paper used different values.
  Pick one dim, hold it constant across all three models, state
  what you chose and why.
- **Measuring batch=256 latency and calling it "serving latency".**
  Serving almost always batches small (1–16) at tight tail
  budgets. Measure both batch=1 and batch=256; report both.

## 6. References

- **DeepFM** — Guo, H. et al., "DeepFM: A Factorization-Machine
  based Neural Network for CTR Prediction", IJCAI 2017.
  <https://arxiv.org/abs/1703.04247>
- **DCN v2** — Wang, R. et al., "DCN V2: Improved Deep & Cross
  Network and Practical Lessons for Web-scale Learning to Rank
  Systems", WWW 2021.
  <https://arxiv.org/abs/2008.13535>
- **xDeepFM** — Lian, J. et al., "xDeepFM: Combining Explicit and
  Implicit Feature Interactions for Recommender Systems", KDD
  2018. <https://arxiv.org/abs/1803.05170>
- **Original DCN** — Wang, R. et al., "Deep & Cross Network for
  Ad Click Predictions", ADKDD 2017.
  <https://arxiv.org/abs/1708.05123>
- **Factorization Machines** — Rendle, S., "Factorization
  Machines", ICDM 2010, the basis for DeepFM's FM branch.
  <https://ieeexplore.ieee.org/document/5694074>
- **Dacrema et al., "Are We Really Making Much Progress?"**
  — RecSys 2019; the paper that motivated this exercise's
  ablation discipline. <https://arxiv.org/abs/1907.06902>
- **OWASP Machine Learning Security Top 10** — ML02 (Data
  Poisoning) applies to the CTR logs; ML08 (Model Skewing) is
  exactly what happens if feature-engineering-time code is
  different across architectures.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — "Poison Training Data" technique, referenced
  for the CTR training path. <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework** — the Measure function
  frames the metric panel this exercise produces; the Govern
  function frames the ablation-discipline checklist.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-105 [exercise-01 — DLRM on Criteo](../exercise-01-dlrm-training-on-criteo-with-torchrec/SOLUTION.md) — the baseline that DCN v2, DeepFM, and xDeepFM are compared against conceptually.
- Mod-110 — the evaluation and online experimentation module that picks up where the offline metric panel ends.
