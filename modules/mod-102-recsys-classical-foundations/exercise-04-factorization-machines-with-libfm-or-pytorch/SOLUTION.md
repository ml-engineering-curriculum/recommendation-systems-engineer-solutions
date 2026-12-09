# exercise-04 — Factorization Machines with libFM or PyTorch — Reference Solution

## 1. Solution overview

This exercise asks the learner to implement a **Factorization Machine (FM)**
— Rendle (2010), *"Factorization Machines"* (ICDM 2010) — and train it on
a tabularized interaction dataset (MovieLens with side features is the
canonical choice).

FMs matter because:

1. They generalize matrix factorization to **arbitrary feature vectors**.
   The user-item interaction becomes a single row in a feature matrix, and
   the model learns a factor per feature *index* rather than per user/item.
   This is the closest classical cousin of today's two-tower and deep
   ranking models.
2. The **`O(kn)` model-equation trick** (Rendle 2010, Lemma 3.1) makes FMs
   scale to very large sparse feature spaces at both train and inference
   time. Understanding this trick is how a learner graduates from "MF is
   magic" to "pairwise interactions are efficient if you reshape the
   algebra".
3. They remain a *production-grade ranking baseline* at classical altitude
   (ads, search ads, early-stage ranking). The DeepFM / xDeepFM lineage
   (mod-105) sits directly on top of this architecture.

A reference-quality submission produces:

- A runnable FM trainer. Either (a) libFM / xLearn / fastFM on a tabular
  SVMLight-format file, with hyperparameters set in a reproducible config,
  or (b) a PyTorch implementation of the `O(kn)` model equation with
  logistic or BPR loss.
- A feature-encoding layer that produces one-hot user id, one-hot item id,
  and at least one side feature (movie genre, year bucket, or user
  demographic).
- Honest evaluation vs the exercise-02 ALS baseline, on the same split and
  the same top-N metric.

## 2. Implementation

### 2.1 The model equation

An FM of order 2 predicts for a feature vector `x ∈ R^n`:

```
ŷ(x) = w_0
     + Σ_{i=1..n} w_i * x_i
     + Σ_{i=1..n} Σ_{j=i+1..n} ⟨v_i, v_j⟩ * x_i * x_j
```

where each `v_i ∈ R^k` is the factor vector for feature index `i`.
Linearizing the pairwise term with Rendle's identity:

```
Σ_i Σ_{j>i} ⟨v_i, v_j⟩ x_i x_j
   = (1/2) Σ_{f=1..k} ( (Σ_i v_{i,f} x_i)² − Σ_i v_{i,f}² x_i² )
```

This reduces pairwise interactions from `O(n²)` to `O(kn)`, and on sparse
feature vectors the sums are only over nonzero entries — the running
total.

### 2.2 Feature encoding

For MovieLens 1M, a typical FM input row concatenates:

| Feature group | Encoding | Cardinality |
|---|---|---|
| user_id | one-hot | ~6000 |
| item_id | one-hot | ~3700 |
| user_demographics (age-bucket, gender, occupation) | one-hot | ~30 |
| item_genre | multi-hot | ~20 |
| item_year_bucket | one-hot | ~10 |

Stack these into a single sparse row per `(user, item)` interaction. The
label is the implicit positive (1 on observed; negatives are sampled, as in
BPR) or the rating (if doing regression / MSE loss).

Write the feature matrix out in SVMLight format if using libFM / xLearn:

```
1 0:1 6050:1 9700:1 9720:1 9750:1
```

### 2.3 Reference PyTorch implementation

```python
import torch
import torch.nn as nn

class FM(nn.Module):
    def __init__(self, num_features, k):
        super().__init__()
        self.w0 = nn.Parameter(torch.zeros(1))
        self.w  = nn.Embedding(num_features, 1)
        self.V  = nn.Embedding(num_features, k)
        nn.init.normal_(self.w.weight, std=0.01)
        nn.init.normal_(self.V.weight, std=0.01)

    def forward(self, idx, val):
        """
        idx: (B, F) long tensor of feature indices (padded with 0 if needed).
        val: (B, F) float tensor of feature values (0 for padded positions).
        """
        linear = (self.w(idx).squeeze(-1) * val).sum(dim=1) + self.w0
        v = self.V(idx) * val.unsqueeze(-1)       # (B, F, k)
        sq_of_sum = v.sum(dim=1).pow(2)           # (B, k)
        sum_of_sq = v.pow(2).sum(dim=1)           # (B, k)
        pairwise = 0.5 * (sq_of_sum - sum_of_sq).sum(dim=1)
        return linear + pairwise
```

Train with BPR triples as in exercise-03 (the `x_uij` is now the difference
of two FM scores) or with binary cross-entropy against sampled negatives.
Both are valid; pick one, document it, and keep the same choice across the
ablation.

### 2.4 Training recipe

| Hyperparameter | Typical value | Notes |
|---|---|---|
| `k` (factor dim) | 8–64 | Lower than for pure MF because features can co-fire. |
| L2 reg on `V` | 1e-4 to 1e-2 | Heavier on `V` than on `w`. libFM separates these; honor that. |
| Learning rate | 1e-3 (Adam) / 0.01 (SGD) | Adam is forgiving; SGD needs warmup. |
| Loss | BPR or BCE | Choose and justify. |
| Negative sampling | 1–5 per positive | Same caveats as exercise-03. |

Train for 10–30 epochs on MovieLens 1M; convergence is fast because the
model is small.

### 2.5 libFM / xLearn path

If using `libFM` directly, the canonical recipe is:

```
libFM -task c -train train.libfm -test test.libfm \
      -method mcmc -dim '1,1,8' -iter 100 -out out.txt
```

(`-dim '1,1,8'` enables bias, linear, and 8-dim pairwise.) MCMC
training integrates out the regularizer, which is one of the reasons
tuned libFM is a strong baseline — it does hyperparameter work for you.
Document the exact `libFM` version in the writeup for reproducibility.

### 2.6 Scoring and top-N

For top-N recommendation, score each `(u, i)` pair by constructing the
feature vector `x_{u,i}` and evaluating `ŷ(x_{u,i})`. On MovieLens scale,
scoring every user × item pair once for evaluation is affordable; in
production you would restrict to a candidate set from the retrieval stage.

## 3. Validation steps

1. **Verify the `O(kn)` identity** by implementing the naive `O(n²)` pair
   sum on a tiny toy example and asserting equality to the Rendle-form
   implementation to numerical tolerance.
2. **Toy sanity: reduce FM to MF.** With only one-hot `user_id` and
   `item_id` features, the FM pairwise interaction equals `p_u^T q_i` plus
   the biases. Train this configuration and confirm metrics match a pure
   BPR-MF implementation from exercise-03 within noise.
3. **Monitor training loss on the training split and the ranking metric
   on validation.** The two should decouple at some point — that is where
   to early-stop. If they move together to the end, the model is still
   undertrained.
4. **Side features should improve cold-start.** Report metrics on
   *users with < 5 training interactions* separately. Adding demographic
   features without improving the cold slice is a sign the model is not
   actually using them.
5. **Full-item evaluation, not sampled negatives.** Same caveat as
   previous exercises.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Model equation written and `O(kn)` identity derived | Not stated | Equation only | Equation + identity + code match |
| At least one side feature beyond user_id / item_id | Only IDs | Side feature present but unused | ≥ 1 side feature used; metric movement attributed |
| Training logic matches a documented loss (BPR or BCE) | Mix of losses | Single loss, not documented | Single loss, documented, matches gradient code |
| Hyperparameters tuned on validation | Tuned on test | One setting | Grid over `(k, reg, lr)`; validation picks |
| Full-item Recall@10 and NDCG@10 reported | Sampled negatives | Sampled + full | Full-item on both metrics |
| MF-reduction sanity check done | Not done | Mentioned only | Numeric equality verified |

A reference-quality submission scores **≥ 10/12** with no zero rows.

## 5. Common mistakes

- **Encoding categorical features as integers instead of one-hot.** FMs
  learn per-feature factors; passing `genre=3` and `genre=4` as scalar
  features is nonsensical. One-hot (or multi-hot for multi-valued) is
  required.
- **Shared factor space for linear and pairwise terms.** The `w` term is a
  per-feature *scalar* weight; `V` is a per-feature *vector*. They are
  separately regularized in libFM for good reason; do not collapse them.
- **Misreading the `O(kn)` identity.** The identity gives you a single
  scalar per example, not a per-feature contribution; you cannot read
  per-feature importance off it directly. Use attribution methods
  separately if you need interpretability.
- **Skipping the MF reduction sanity check.** It is the fastest way to
  catch a shape or indexing bug. Do it before any side-feature experiment.
- **Treating FM as "MF plus side features".** It is more than that: FMs
  learn pairwise interactions between *any* two feature indices, including
  side-feature × side-feature. That is why they outperform MF when context
  features matter.

## 6. References

- **Rendle (2010).** *Factorization Machines.* ICDM 2010 — the original
  paper. The model equation, the `O(kn)` identity (Lemma 3.1), and the
  training recipe are all from here.
- **Rendle (2012).** *Factorization Machines with libFM.* ACM TIST — the
  companion paper to the libFM software, covering MCMC vs ALS vs SGD
  training and the regularization groupings.
- **libFM** — <http://www.libfm.org/>. Reference C++ implementation by
  Rendle. Use `-method mcmc` for a strong tuned baseline.
- **xLearn** — <https://github.com/aksnzhy/xlearn>. High-performance FM /
  FFM implementation if libFM's SVMLight workflow is inconvenient.
- **DeepFM (Guo et al., 2017), xDeepFM (Lian et al., 2018).** Deep
  extensions; cite as context for mod-105 but not required to implement
  here.
