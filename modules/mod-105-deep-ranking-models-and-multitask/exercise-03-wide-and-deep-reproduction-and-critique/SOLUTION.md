# exercise-03 — Wide & Deep Reproduction and Critique — Reference Solution

## 1. Solution overview

This exercise asks the learner to reproduce the **Wide & Deep**
architecture from Cheng et al. (DLRS 2016), evaluate it on a public
dataset, and then **critique** it — specifically, to say what the
original paper gets right that still holds in 2026 and what the field
has since moved on from.

Wide & Deep is the canonical "memorisation + generalisation"
architecture:

- The **wide** side is a *linear model on explicitly crossed
  features* (e.g., `AND(user_country, item_category)`). It
  memorises co-occurrence patterns that are frequent enough to
  observe directly.
- The **deep** side is a standard embedding + MLP stack. It
  generalises — at inference time, it produces a non-trivial
  score for feature combinations it never saw in training.
- The two sides share a sigmoid at the end: `logit = wide + deep`.

The paper's Google Play Store deployment showed that each side alone
is worse than the joint model; the wide side is *too rigid* on
unseen crosses, the deep side *drifts away* from frequent, obvious
patterns. That empirical argument is the main deliverable to
reproduce; everything else in the exercise is in support of it.

A reference-quality submission produces:

1. A `WideAndDeep` module that implements both branches explicitly
   (not just a single MLP relabelled as "deep + bias"). The wide
   side consumes explicit feature crosses.
2. A training loop that uses **two optimisers** — FTRL (L1-
   regularised) on the wide side, AdaGrad / Adam on the deep side
   — mirroring the original paper's prescription.
3. A three-way comparison: **wide-only, deep-only, wide+deep**. All
   three trained on the same dataset, same schedule, three seeds.
   Report val log-loss / AUC.
4. A 400–700-word **critique** section that places the result in the
   context of what has happened in deep ranking since 2016.

## 2. Implementation

### 2.1 Pipeline shape

```
   features (user, item, context)
         │
    ┌────┴────────────────────────────┐
    │                                 │
    ▼                                 ▼
┌────────────────┐           ┌─────────────────┐
│ Wide side      │           │ Deep side       │
│  explicit      │           │  embedding      │
│  crosses       │           │  tables         │
│  linear model  │           │  + 3-layer MLP  │
│  FTRL + L1     │           │  AdaGrad/Adam   │
└───────┬────────┘           └────────┬────────┘
        │                             │
        └────────── logit = w·x_wide + MLP_deep(x) ──────┐
                                                        │
                                                        ▼
                                                   σ → P(click)
                                                   BCE loss
```

### 2.2 The two sides

```python
# wide_and_deep.py
import torch
import torch.nn as nn

class WideSide(nn.Module):
    """Linear model on explicit feature crosses. NO embeddings."""
    def __init__(self, n_cross_features: int):
        super().__init__()
        # Store weights in a single Embedding so we can apply FTRL / sparse ops.
        self.w = nn.Embedding(n_cross_features + 1, 1)   # +1 for OOV
        nn.init.zeros_(self.w.weight)

    def forward(self, cross_ids: torch.Tensor,
                cross_lengths: torch.Tensor) -> torch.Tensor:
        # cross_ids: flat [sum_i L_i], cross_lengths: [B]
        # One row of the batch is the sum of w[id_j] across its active crosses.
        offsets = torch.cat([torch.zeros(1, dtype=torch.long,
                                        device=cross_ids.device),
                             cross_lengths.cumsum(0)[:-1]])
        return nn.functional.embedding_bag(
            cross_ids, self.w.weight, offsets, mode="sum").squeeze(-1)


class DeepSide(nn.Module):
    """Embedding tables + MLP. Standard DLRM-style bottom + top."""
    def __init__(self, embedding_specs: dict[str, tuple[int, int]],
                 dense_dim: int, hidden=(256, 128, 64)):
        super().__init__()
        self.emb = nn.ModuleDict({
            name: nn.Embedding(vocab, dim)
            for name, (vocab, dim) in embedding_specs.items()
        })
        in_dim = sum(dim for (_, dim) in embedding_specs.values()) + dense_dim
        dims = [in_dim, *hidden, 1]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.mlp = nn.Sequential(*layers)

    def forward(self, sparse: dict[str, torch.Tensor],
                dense: torch.Tensor) -> torch.Tensor:
        xs = [self.emb[k](v) for k, v in sparse.items()]
        x = torch.cat([*xs, dense], dim=-1)
        return self.mlp(x).squeeze(-1)


class WideAndDeep(nn.Module):
    def __init__(self, wide: WideSide, deep: DeepSide):
        super().__init__()
        self.wide, self.deep = wide, deep

    def forward(self, cross_ids, cross_lengths, sparse, dense) -> torch.Tensor:
        w = self.wide(cross_ids, cross_lengths)
        d = self.deep(sparse, dense)
        return w + d                                      # logits, pre-sigmoid
```

Two properties the review will check:

- The wide side **does not share embeddings with the deep side**.
  The whole point is that the wide side is explicit and sparse; an
  embedding there turns it into just another deep network. See §2.4.
- The wide side **consumes crosses that are handcrafted** (or at
  least documented). `AND(user_country, item_category)` is a cross;
  `user_country` on its own is not. The reference submission ships
  a short "crosses list" showing which pairs were chosen and why.

### 2.3 Explicit feature crosses

The wide side is only useful if the crosses it consumes represent
patterns that are too rare for the deep side to learn from
individual features, but frequent enough to observe directly. A
concrete example, using the MovieLens-with-context fixture:

```
Wide crosses (hashed to a shared ID space, size 2^22):
  C_1: HASH(user_country, item_category)        — "DE × Comedy"
  C_2: HASH(user_age_bucket, item_release_year) — "25-34 × 2020s"
  C_3: HASH(hour_of_day, item_duration_bucket)  — "evening × 90-120 min"
  C_4: HASH(device_platform, item_language)     — "iOS × German"
```

Hash collisions are acceptable because the FTRL + L1 step zeros out
cells that do not carry predictive weight. The hash space should be
≥ 4× the expected number of active crosses to keep the collision
rate manageable.

### 2.4 Training with two optimisers

```python
# train.py
import torch
import torch.nn.functional as F
from wide_and_deep import WideAndDeep

def train_step(model: WideAndDeep, batch, wide_opt, deep_opt):
    cross_ids, cross_lengths, sparse, dense, label = batch
    logit = model(cross_ids, cross_lengths, sparse, dense)
    loss = F.binary_cross_entropy_with_logits(logit, label.float())
    wide_opt.zero_grad(set_to_none=True)
    deep_opt.zero_grad(set_to_none=True)
    loss.backward()
    wide_opt.step()
    deep_opt.step()
    return loss.item()
```

The paper uses:

- **FTRL** (Follow-The-Regularised-Leader) with **L1 regularisation
  on the wide side.** L1 drives inactive cross weights to exactly
  zero — the wide side ends up sparse, which is both cheap at
  serving and robust to the many useless crosses in the hash space.
  PyTorch does not ship FTRL in `torch.optim`; a reasonable
  reference uses `torch.optim.SGD` with L1 penalty via proximal
  gradient (or imports `torch_optimizer.FTRL` if the dependency is
  acceptable). State the choice.
- **AdaGrad** on the deep side in the original paper; **Adam** is
  acceptable and more common in 2026 code. Either works; state
  which.

Running them in the same step on the same `loss.backward()` is the
joint training contract from the paper.

### 2.5 The three-way comparison

| Model | Wide branch | Deep branch | Expected behaviour |
|---|---|---|---|
| Wide-only | yes | no | Memorises; poor generalisation to unseen crosses |
| Deep-only | no | yes | Generalises; may miss high-value frequent patterns |
| Wide + Deep | yes | yes | Both effects; paper result |

Train all three on the same data, same schedule, three seeds.
Report mean ± std of val log-loss and val AUC. The paper's claim
reproduces if **Wide+Deep > max(Wide-only, Deep-only) on at least
one metric by more than the seed noise**.

### 2.6 Worked critique (the 400–700-word deliverable)

A reference-quality critique has four beats. The learner can keep
or substitute; what the review scores is **evidence per claim**.

1. **What the paper gets right.** The memorisation / generalisation
   split is a real decomposition, not a marketing frame. The
   wide-only and deep-only ablations in the paper (Table 2 in
   Cheng et al.) show that neither side alone matches the joint
   model. That generalises: "an explicit second-order path plus a
   non-linear path" is the common structure behind DeepFM, DCN,
   DLRM, and xDeepFM (mod-105 exercise-02).
2. **What has aged well.** Two optimisers for two heads — FTRL/L1
   on the sparse head, AdaGrad/Adam on the dense head — is still
   the right prescription. Modern libraries bake this in (TorchRec
   `apply_optimizer_in_backward`, TF Estimator `LinearModel +
   DNNModel`).
3. **What has not aged well.** Handcrafted crosses. The industry
   has mostly replaced them with learned interactions: FM (DeepFM),
   cross layers (DCN v2), CIN (xDeepFM), or pairwise-dot
   interactions (DLRM). The wide side still exists in many systems
   but is usually a **feature-store-provided set of crosses**
   (see [mod-103 exercise-01](../../mod-103-features-feature-stores-and-parity/exercise-01-feature-hierarchy-authoring-for-one-surface/SOLUTION.md))
   rather than crosses enumerated by an engineer in the model
   repo. The learned-interaction architectures capture high-order
   effects that no finite cross list can.
4. **What modern practitioners still take from the paper.** The
   *governance* argument: a sparse wide branch provides a human-
   auditable decomposition of the logit. For regulated surfaces
   (credit, housing, health), the ability to say "weight of the
   `age_bucket × zip_code` cross is x" is valuable even if the AUC
   is better without it. Mod-112 (fairness, diversity, responsible
   RecSys) picks this up as an explicit design decision.

The critique should cite the paper, point at the mod-105 and
mod-112 cross-references, and avoid inventing production anecdotes.

## 3. Validation steps

1. **Two distinct branches.** Grep the model: `WideSide` and
   `DeepSide` are separate `nn.Module`s and their parameters are
   disjoint (no shared embedding tables). A joint cross-feature
   embedding is a different architecture and should be discussed
   separately, not called "Wide & Deep".
2. **Crosses list is explicit.** The repo contains a crosses config
   file; the wide side's input is derived from it, not from
   `*args` in training code.
3. **Two optimisers, joint backward.** `loss.backward()` is called
   once; `wide_opt.step()` and `deep_opt.step()` both run. Assert
   with a unit test that stepping only one of them leaves the
   other branch's parameters unchanged.
4. **Three-way comparison exists.** `results.csv` has at least
   three rows per seed (wide-only, deep-only, wide+deep). The
   wide-only run genuinely trains the wide branch alone
   (`deep.requires_grad_(False)` plus zeroing the deep output),
   not a Wide+Deep run with the deep branch's parameters set to
   zero at init.
5. **FTRL / L1 on wide branch.** Either a proper FTRL implementation
   or SGD + explicit proximal L1. Assert that after training, >
   50 % of wide-branch weights are exactly zero (the sparsity
   signature of L1).
6. **Critique cites measured numbers.** Spot-check: each numeric
   claim in the critique traces back to `results.csv` or to a
   cited source. "Wide + Deep improves AUC by 0.005" without a
   number is not enough.
7. **No feature crossing done inside the model's forward.** The
   wide side consumes already-computed cross IDs. Computing
   crosses inside `forward` ties data-engineering to model code
   and is the symptom of a feature store missing.
8. **Reproducibility.** Seed set, crosses config stored with run
   artifact, optimiser hyperparameters logged.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Two distinct branches (wide and deep) | Single-branch "wide & deep" | Two branches, shared parameters | Disjoint parameters; unit-tested |
| Explicit crosses on wide side | None; wide side consumes raw features | Crosses in training code | Documented crosses config; wide input derived from it |
| Two optimisers, joint backward | One optimiser | Two optimisers, separate backwards | FTRL/L1 (or SGD+L1) + AdaGrad/Adam; single joint backward |
| Three-way comparison (wide-only, deep-only, joint) | Only joint model trained | Two of three | All three; same seeds, same schedule |
| L1 sparsity on wide side demonstrated | Not measured | Measured, not justified | > 50 % zero weights at end of training |
| Metric panel: log-loss, AUC, ≥ 3 seeds | One metric, one seed | Both metrics, one seed | Both metrics, ≥ 3 seeds, mean ± std |
| Critique is 400–700 words, grounded | Missing or < 100 words | Present, generic | Cites measured numbers, places paper in post-2016 context, references mod-105/112 |
| Wide-side input is pre-computed crosses | Crosses computed in model | Crosses computed in collate_fn | Crosses computed in preprocessing, loaded from fixture |
| Reproducibility | Seed unset, no config | Seed set, no config dump | Seed set, crosses config + optim config dumped with run |

A reference-quality submission scores **≥ 14/18** with no zero rows.

## 5. Common mistakes

- **Collapsing the wide side into an embedding lookup for individual
  features.** That is not what "wide" means in the paper. The wide
  side is a linear model on *explicit crosses*; a single-feature
  embedding is part of the deep side. Without the crosses, there is
  nothing to memorise.
- **Using Adam on the wide side.** Adam with its L2-ish decay does
  not give the same sparsity as FTRL + L1. The wide branch will
  then be dense and indistinguishable from a wide MLP. Either use
  FTRL or SGD-with-proximal-L1.
- **Running one of the three ablations by zeroing out branch outputs
  at init.** That is not a proper ablation — the branch's
  parameters still train and absorb gradient. Freeze the branch
  (`.requires_grad_(False)`), or better, instantiate the smaller
  model.
- **Hashing crosses to too small a space.** A 2^16 hash space on a
  catalogue with 10 M crosses collides at ~150 per cell; the L1
  penalty cannot distinguish genuinely predictive crosses from the
  noise their neighbours bring. Default to ≥ 2^22 and justify any
  smaller choice.
- **Reporting 2016 numbers as our result.** The paper's AUC of
  0.728 on Google Play is not a reproducibility target for
  MovieLens or Criteo; it is the headline number in the paper.
  Report your dataset's number, cite the paper's number
  separately.
- **A critique that is only the paper's summary.** The deliverable
  is a critique — what the paper got right and what has since
  moved. If the writeup never mentions what has changed since
  2016, it is a book report, not a critique.
- **Letting the wide branch's hashed IDs overlap with the deep
  branch's feature IDs.** They live in different spaces; the hash
  of `(country, category)` is not comparable to the raw
  `category_id`. Keep the two namespaces separate at preprocessing.

## 6. References

- **Wide & Deep (original paper)** — Cheng, H.-T. et al., "Wide &
  Deep Learning for Recommender Systems", DLRS 2016.
  <https://arxiv.org/abs/1606.07792>
- **FTRL** — McMahan, H. B. et al., "Ad Click Prediction: a View
  from the Trenches", KDD 2013; the FTRL + L1 regularisation
  recipe the wide side uses.
  <https://research.google/pubs/ad-click-prediction-a-view-from-the-trenches/>
- **TensorFlow Wide & Deep tutorial** — the canonical
  implementation reference.
  <https://www.tensorflow.org/tutorials/estimator/linear>
- **TorchRec** — `apply_optimizer_in_backward` for sparse-
  parameter optimisers, used here for the wide side's embedding
  storage. <https://pytorch.org/torchrec/>
- **Dacrema, M. F. et al., "Are We Really Making Much Progress?"**
  — RecSys 2019; the reproducibility discipline the critique
  draws on. <https://arxiv.org/abs/1907.06902>
- **OWASP Machine Learning Security Top 10** — ML08 (Model
  Skewing) is relevant when discussing hash collisions in the
  wide feature space.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — the "Poison Training Data" technique applies
  to the click signal; adversarial crosses are a specific risk the
  wide branch exposes (an attacker who can trigger a specific
  cross can push its weight). <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework** — the Govern function
  frames the "wide branch for human auditability" argument the
  critique makes. <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-103 [exercise-01 — Feature Hierarchy](../../mod-103-features-feature-stores-and-parity/exercise-01-feature-hierarchy-authoring-for-one-surface/SOLUTION.md) — where handcrafted crosses live in the feature store, not in the model repo.
- Mod-105 [exercise-02 — DCN v2 vs DeepFM vs xDeepFM](../exercise-02-dcn-v2-vs-deepfm-vs-xdeepfm-ablation/SOLUTION.md) — the modern replacements for the wide side's handcrafted crosses.
- Mod-112 — fairness, diversity, responsible RecSys; the auditability argument for keeping an explicit wide branch lives here.
