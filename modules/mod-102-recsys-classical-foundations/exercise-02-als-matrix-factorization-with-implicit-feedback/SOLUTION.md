# exercise-02 — ALS Matrix Factorization with Implicit Feedback — Reference Solution

## 1. Solution overview

This exercise asks the learner to implement **Alternating Least Squares
(ALS) matrix factorization for implicit feedback**, following the
formulation of **Hu, Koren, and Volinsky (2008)**, *"Collaborative Filtering
for Implicit Feedback Datasets"* (ICDM 2008). This is the single most
important classical model to understand because:

1. It is still a production baseline at many consumer services — the
   two-tower lineage and most industrial CF systems trace back to it.
2. Its objective makes the **confidence-weighted** treatment of implicit
   feedback (clicks, plays, views) explicit, which is where most learners
   first see the "unobserved ≠ negative" idea put into math.
3. Its closed-form per-step update is the reason ALS parallelizes cleanly
   and is the default in libraries like Spark MLlib and `implicit`.

A reference-quality submission produces:

- A working ALS implementation (from scratch is strongest; using the
  `implicit` library with a correct derivation in the writeup is
  acceptable).
- The derivation of the user-factor and item-factor updates from the
  Hu-Koren-Volinsky objective.
- An honest evaluation: Recall@10, NDCG@10, and MAP@10 on a leave-one-last
  split, with factors, regularization, and the confidence parameter `α`
  tuned on validation.
- A short writeup contrasting the implicit ALS objective with naive
  rating-prediction MF (Koren et al., 2009) and explaining why implicit is
  the right default for most industrial data.

## 2. Implementation

### 2.1 The objective

Hu-Koren-Volinsky (HKV) models each observed implicit signal `r_{u,i}`
(e.g., play count) as evidence for a **preference** `p_{u,i} ∈ {0, 1}` with
a **confidence** `c_{u,i} ≥ 1`:

```
p_{u,i} = 1 if r_{u,i} > 0 else 0
c_{u,i} = 1 + α * r_{u,i}
```

The loss, over all `(u, i)` pairs including zero-interaction pairs:

```
L = Σ_{u,i} c_{u,i} * (p_{u,i} − x_u^T y_i)^2
    + λ * (Σ_u ||x_u||² + Σ_i ||y_i||²)
```

Key property: because `c_{u,i} = 1` when `r_{u,i} = 0`, the unobserved
pairs are included in the loss but weighted lightly. This is what prevents
the trivial solution and what gives ALS its "implicit" character.

### 2.2 Closed-form updates

Fix all item factors `Y`, solve for each user `u`:

```
x_u = (Y^T C^u Y + λI)^(-1) Y^T C^u p(u)
```

where `C^u` is the diagonal matrix of confidences `c_{u,i}` for user `u`
and `p(u)` is the binary preference vector. Direct computation of
`Y^T C^u Y` is `O(f² * num_items)` per user. HKV's crucial trick is:

```
Y^T C^u Y = Y^T Y + Y^T (C^u − I) Y
```

`Y^T Y` is computed **once** per iteration (shared across all users).
`(C^u − I)` is zero on unobserved items, so `Y^T (C^u − I) Y` is only a sum
over the items user `u` interacted with — typically a few dozen, not
millions. This is the step that makes ALS scalable.

Item updates are symmetric: swap `x ↔ y`, `u ↔ i`.

### 2.3 Reference NumPy implementation

```python
import numpy as np
from scipy import sparse

def als_implicit(R, factors=64, reg=0.01, alpha=40.0, iters=15, seed=0):
    """
    R: scipy.sparse CSR of raw counts (users x items). Zeros are unobserved.
    Returns X (users x factors), Y (items x factors).
    """
    rng = np.random.default_rng(seed)
    num_users, num_items = R.shape
    X = rng.normal(0, 0.01, (num_users, factors)).astype(np.float32)
    Y = rng.normal(0, 0.01, (num_items, factors)).astype(np.float32)

    C = R.copy().astype(np.float32)
    C.data = 1.0 + alpha * C.data   # confidence − 1 on nonzeros

    I_f = reg * np.eye(factors, dtype=np.float32)

    for it in range(iters):
        X = _solve(C,   Y, I_f)      # users
        X = X.astype(np.float32)
        Y = _solve(C.T.tocsr(), X, I_f)  # items
        Y = Y.astype(np.float32)
    return X, Y

def _solve(Cm, Y, I_f):
    """
    Cm: (users x items) with data = alpha * r (confidence − 1).
    Y:  (items x factors).
    """
    YtY = Y.T @ Y                     # (f x f), precomputed per outer loop
    out = np.zeros((Cm.shape[0], Y.shape[1]), dtype=np.float32)
    Cm_csr = Cm.tocsr()
    for u in range(Cm.shape[0]):
        start, end = Cm_csr.indptr[u], Cm_csr.indptr[u + 1]
        if end == start:
            continue
        items = Cm_csr.indices[start:end]
        c_minus_1 = Cm_csr.data[start:end]   # α * r_{u,i}
        Yi = Y[items]                         # (|items_u| x f)
        # Y^T (C^u − I) Y = sum_i (c_{u,i}−1) * y_i y_i^T
        A = YtY + (Yi.T * c_minus_1) @ Yi
        # Y^T C^u p(u) = sum_i (1 + c_{u,i}−1) * y_i * p_{u,i}
        #             = sum_i c_{u,i} * y_i   (since p_{u,i}=1 iff observed)
        b = ((1.0 + c_minus_1)[:, None] * Yi).sum(axis=0)
        out[u] = np.linalg.solve(A + I_f, b)
    return out
```

Production-quality implementations (Spark MLlib, `implicit`) parallelize
the per-user solves, use Cholesky instead of a general solve, and run on
GPUs or in native C++/Cython. The algorithm is the same.

### 2.4 Hyperparameters that matter

| Parameter | Typical range | Effect |
|---|---|---|
| `factors` | 32–256 | Capacity. Diminishing returns after ~128 on MovieLens. |
| `reg` (λ) | 1e-3 to 1e-1 | Shrinkage. Too high → underfits; too low → overfits popular items. |
| `alpha` (α) | 1–100 | How confident the model is in observed interactions. Larger α → more aggressive memorization of observed items. |
| `iters` | 10–20 | Usually converges well before 20 outer iterations. |

Tune **on validation**, not on test. The `alpha` × `reg` interaction is
real: a higher `alpha` effectively pushes the model harder on observed
pairs and typically requires more regularization to compensate.

### 2.5 Scoring and top-N

For a user `u`, the predicted preference for every item is `X[u] @ Y.T`.
For top-N serving, you can treat `X[u]` as a query vector and `Y` as the
item index — this is exactly the two-tower retrieval shape and will
reappear in mod-104. For evaluation, score every unseen item and take the
top-N.

## 3. Validation steps

1. **Derive the updates on paper first.** Re-derive `x_u` and the
   `Y^T Y + Y^T (C^u − I) Y` decomposition in the writeup. If the
   implementation is correct but the derivation is missing, the reviewer
   cannot tell whether the code was copy-pasted or understood.
2. **Loss should decrease monotonically per outer iteration.** Instrument
   the full loss (or a sampled approximation of the zeros term) and plot
   it. If it goes up, the solver has a bug — most commonly: forgetting the
   `(1 + c − 1) = c` in `b`, or forgetting to regularize on the zero-user
   case.
3. **Shapes make sense at the boundary.** For a user with zero
   interactions, `x_u` must stay at (or near) its initialization — the
   solver has no data about them. For an item seen by one user, its factor
   is heavily shrunk toward zero. Spot-check this.
4. **No test leakage.** Build `R` from training only. Do **not** include
   validation or test interactions in `R` during training; a single leaked
   entry can inflate Recall@10 by several points on sparse data.
5. **Reproduce with a seeded random init** twice and confirm the final
   metrics are identical to 3–4 decimal places.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| HKV objective written out, with confidence and preference defined | Not stated | Stated without derivation | Written, derived, and connected to the code |
| Update uses the `Y^T Y + Y^T (C^u − I) Y` trick | Dense per-user solve | Partial speedup | Full HKV trick, loss remains correct |
| Hyperparameters tuned on validation, reported on test | Tuned on test | Only one setting | Grid over at least (`factors`, `reg`, `alpha`), validation picks |
| Top-N metrics over full item set (Recall@10, NDCG@10, MAP@10) | RMSE only | Sampled-negative ranking | Full-item ranking, no sampled negatives |
| Loss decreases per iteration, logged | Not measured | Measured but noisy | Measured, monotonic, included in writeup |
| Writeup contrasts implicit vs explicit MF | No contrast | Mentioned only | Explains why implicit is the industrial default |

A reference-quality submission scores **≥ 10/12** with no zero rows.

## 5. Common mistakes

- **Treating `r_{u,i}` as a rating.** HKV is for implicit counts (plays,
  dwell seconds, clicks). Feeding in 1–5 star ratings with `alpha = 40`
  produces nonsense. Use the Koren et al. (2009) biased MF objective for
  rating prediction instead.
- **Dropping the "unobserved contributes to the loss" term.** If the loss
  only ranges over observed `(u, i)`, the trivial solution `x = y = 0`
  minimises it. The entire point of HKV is that **zeros count**, just
  lightly.
- **Forgetting `Y^T Y` is shared.** Recomputing `Y^T Y` inside the
  per-user loop makes ALS `O(f² * num_users * num_items)` instead of
  `O(f³ + f² * nnz)`. On MovieLens 1M this is the difference between a
  5-second iteration and a 30-minute iteration.
- **Confidence clipping at serve time.** The model predicts a preference
  score, not a probability — you cannot threshold at 0.5. Treat the score
  as a ranking signal.
- **Comparing against untuned KNN from exercise-01.** The point of this
  module is that *tuned* ItemKNN is a serious baseline. If ALS looks
  dramatically better, re-tune the KNN.

## 6. References

- **Hu, Koren, Volinsky (2008).** *Collaborative Filtering for Implicit
  Feedback Datasets.* ICDM 2008 — the paper this exercise implements.
  The confidence-weighted objective and the `Y^T Y + Y^T (C^u − I) Y`
  decomposition are from this paper.
- **Koren, Bell, Volinsky (2009).** *Matrix Factorization Techniques for
  Recommender Systems.* IEEE Computer — the readable survey of
  rating-prediction MF; useful contrast to implicit ALS.
- **Rendle, Krichene, Zhang, Anderson (2020).** *Neural Collaborative
  Filtering vs. Matrix Factorization Revisited.* RecSys 2020 — shows that
  honestly tuned MF (dot-product scoring) beats learned similarity
  (MLP-NCF). Complementary to Dacrema et al. (2019); see exercise-05.
- **`implicit` library** (Ben Frederickson) — production-quality reference
  implementation of HKV ALS; worth reading the source for the Cholesky and
  Cython details. <https://github.com/benfred/implicit>
- **Apache Spark MLlib ALS.** Distributed implementation of the same
  algorithm. Good to read the paper
  (*Large-Scale Parallel Collaborative Filtering for the Netflix Prize*,
  Zhou, Wilkinson, Schreiber, Pan, 2008) that introduced the parallel
  structure.
