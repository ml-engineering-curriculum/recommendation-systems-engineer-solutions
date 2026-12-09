# exercise-03 — BPR Training and Pairwise Loss — Reference Solution

## 1. Solution overview

This exercise asks the learner to implement **Bayesian Personalized Ranking
(BPR)** from Rendle, Freudenthaler, Gantner, and Schmidt-Thieme (2009),
*"BPR: Bayesian Personalized Ranking from Implicit Feedback"* (UAI 2009),
and train a BPR-MF model on MovieLens.

BPR matters for three reasons that recur throughout this curriculum:

1. **It is the canonical pairwise ranking loss for implicit feedback.** The
   objective directly optimizes the probability that an observed item ranks
   above an unobserved one — which is what Recall@K and NDCG@K reward.
2. **It is the training recipe behind many strong classical baselines**,
   including BPR-MF, BPR-KNN, and the pairwise variant of LightFM
   (exercise-06).
3. **It makes negative sampling unavoidable and visible.** How you sample
   `j` (the "unobserved" item) is where most of the subtlety lives —
   popularity-weighted vs uniform vs hard-mining choices matter more than
   model capacity.

A reference-quality submission produces:

- A runnable BPR-MF training loop (NumPy, JAX, or PyTorch) with
  user/item/bias factors.
- Documented negative sampling strategy and a controlled ablation across
  at least two alternatives.
- Evaluation with Recall@10 and NDCG@10 on a leave-one-last-out split with
  **full-item** ranking (no sampled-negative evaluation — see exercise-05).

## 2. Implementation

### 2.1 The objective

For each triple `(u, i, j)` where `i` is observed for user `u` and `j` is
not, BPR maximises:

```
ln σ(x_uij)   where   x_uij = x_ui − x_uj
```

summed over all such triples, with an L2 prior on the factors:

```
L_BPR = − Σ_{(u,i,j) ∈ D_S} ln σ(x_ui − x_uj)   + λ * ||Θ||²
```

For a matrix-factorization parameterization:

```
x_ui = b_i + p_u^T q_i
x_uij = b_i − b_j + p_u^T (q_i − q_j)
```

(Item biases typically help; user biases mostly cancel in the pairwise
difference and are usually omitted.)

### 2.2 Negative sampling

BPR is trained by **SGD over triples**, so negatives must be sampled. Three
common strategies:

| Strategy | What it does | When it helps |
|---|---|---|
| Uniform (random item in `[0, num_items)`) | Rendle's original recipe. Simple, cheap. | Default. Works well on MovieLens-scale data. |
| Popularity-proportional (sample `j ~ popularity^β`) | Oversamples popular items as negatives. | Explicitly fights popularity bias on long-tail data. |
| In-batch / hard negatives | Pick `j` with highest current `x_uj` from a small pool. | Later in training, when uniform negatives are mostly uninformative. |

Whatever is chosen must be documented and ablated.

### 2.3 Reference NumPy implementation

```python
import numpy as np
from scipy import sparse

def train_bpr_mf(R, factors=64, reg=0.01, lr=0.05,
                 epochs=30, seed=0):
    """
    R: users x items CSR, binary (1 = observed). Train by sampling triples.
    """
    rng = np.random.default_rng(seed)
    num_users, num_items = R.shape
    P = rng.normal(0, 0.01, (num_users, factors)).astype(np.float32)
    Q = rng.normal(0, 0.01, (num_items, factors)).astype(np.float32)
    b = np.zeros(num_items, dtype=np.float32)

    # Precompute per-user positive item sets.
    pos_items = [set(R.indices[R.indptr[u]:R.indptr[u + 1]])
                 for u in range(num_users)]
    pos_arrays = [np.fromiter(s, dtype=np.int64) for s in pos_items]
    # Users with at least one positive are the only trainable users.
    active = np.array([len(a) > 0 for a in pos_arrays])
    active_users = np.flatnonzero(active)
    num_steps = R.nnz   # roughly one triple per interaction per epoch

    for epoch in range(epochs):
        for _ in range(num_steps):
            u = active_users[rng.integers(0, len(active_users))]
            i_arr = pos_arrays[u]
            i = int(i_arr[rng.integers(0, len(i_arr))])
            # Uniform negative with rejection against positives.
            while True:
                j = int(rng.integers(0, num_items))
                if j not in pos_items[u]:
                    break

            x_uij = b[i] - b[j] + P[u] @ (Q[i] - Q[j])
            sigmoid = 1.0 / (1.0 + np.exp(x_uij))   # = σ(−x) = 1 − σ(x)

            # Gradients (negatives of the ascent direction of ln σ(x)).
            grad_pu = sigmoid * (Q[i] - Q[j]) - reg * P[u]
            grad_qi = sigmoid *  P[u]             - reg * Q[i]
            grad_qj = sigmoid * (-P[u])           - reg * Q[j]
            grad_bi = sigmoid                     - reg * b[i]
            grad_bj = -sigmoid                    - reg * b[j]

            P[u] += lr * grad_pu
            Q[i] += lr * grad_qi
            Q[j] += lr * grad_qj
            b[i] += lr * grad_bi
            b[j] += lr * grad_bj

    return P, Q, b
```

Scaled implementations (PyTorch, JAX) batch triples, vectorize the
gradient, and use adaptive optimizers (Adagrad or Adam). The paper's
original algorithm uses plain SGD with manual learning-rate tuning.

### 2.4 Hyperparameters that matter

| Parameter | Typical range | Effect |
|---|---|---|
| `factors` | 32–128 | Capacity. BPR-MF plateaus earlier than ALS; 64 is a reasonable default. |
| `reg` | 1e-4 to 1e-1 | Large gap between the right and wrong value — *tune this*. |
| `lr` | 0.01–0.1 | Vanilla SGD needs careful tuning; Adam shifts the usable range. |
| Negatives per positive | 1 (classic BPR); 5–10 for harder mining | More negatives per positive → slower but can help on sparse data. |

### 2.5 Scoring and top-N

For top-N recommendation, score every unseen item for each user:

```python
def recommend(P, Q, b, R, u, topn=10):
    scores = b + P[u] @ Q.T
    scores[R.indices[R.indptr[u]:R.indptr[u+1]]] = -np.inf
    return np.argpartition(-scores, topn)[:topn]
```

Evaluate exactly as in exercise-01: full-item Recall@10 and NDCG@10 on the
per-user held-out positive.

## 3. Validation steps

1. **Derive the gradient on paper.** Verify by hand that the sign of each
   gradient is correct — the three most common bugs are a sign error on
   `grad_qj`, a missing `reg * P[u]` term, and training on positives only.
2. **Monitor AUC on the validation split as the training signal.** BPR
   directly optimises a per-user AUC-like quantity. On a held-out
   validation set, sample triples and compute `mean(σ(x_ui − x_uj) > 0.5)`.
   It should increase smoothly over training.
3. **Sanity: popular items should dominate when `reg` is high.** As
   `reg → ∞`, all factors shrink to zero and the model reduces to a
   popularity recommender via `b_i`. Confirm the limit matches the
   observed popularity ordering.
4. **No training-positive leakage into negative sampling.** The rejection
   loop in the reference above is mandatory. Without it, the sampler can
   generate a triple where `j` is also a training positive for `u`, and
   the gradient is noise.
5. **Full-item evaluation, not sampled negatives.** This is a repeat
   warning from exercise-01 because BPR papers of the 2016–2018 era used
   sampled-negative evaluation, which Dacrema et al. (2019) show is
   misleading. Full-item evaluation here.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| BPR objective written out and gradient derived | Not stated | Objective only | Objective + manual gradient derivation |
| Triple sampling rejects user's own positives | No rejection | Only a comment, no code | Explicit rejection loop, asserted |
| Negative-sampling strategy documented and ablated | Only one strategy | Two mentioned, not ablated | ≥ 2 strategies ablated, discussed |
| Hyperparameters tuned on validation | Tuned on test | One setting | Grid over `(factors, reg, lr)`, validation picks |
| Full-item Recall@10 and NDCG@10 reported | Sampled negatives | Only one metric | Both, full-item |
| Writeup compares BPR-MF to exercise-02 ALS fairly | No comparison | Mentioned without numbers | Same split, same eval, numbers reported |

A reference-quality submission scores **≥ 10/12** with no zero rows.

## 5. Common mistakes

- **Training on positives only.** Without the `j` in the triple, the
  model collapses — factors grow unboundedly in a direction that
  maximises all observed scores. The pairwise structure is not a
  nice-to-have.
- **Letting `j` be a user positive.** A single positive sampled as `j`
  teaches the model that an observed interaction is worse than another
  observed interaction. Over an epoch, this is noise; over many epochs,
  it quietly caps model quality. Always reject against the full set
  `R(u)` including validation/test — no, actually, including only
  training; validation/test are unknown at train time.
- **Evaluating on sampled 100-item pools.** As with exercise-01,
  sampled-negative evaluation inflates numbers and compresses comparisons.
- **Reporting AUC instead of top-N metrics.** BPR optimises pairwise AUC
  implicitly, so reporting AUC risks target leakage into the metric.
  Report top-N metrics that match the production retrieval task.
- **Comparing against an untuned baseline.** The Rendle et al. (2020)
  follow-up to NCF/BPR shows that tuning hyperparameters matters more than
  model choice at this altitude. Do the tuning work before claiming BPR-MF
  "beats" ALS or KNN.

## 6. References

- **Rendle, Freudenthaler, Gantner, Schmidt-Thieme (2009).** *BPR:
  Bayesian Personalized Ranking from Implicit Feedback.* UAI 2009 — the
  paper this exercise implements. The pairwise objective, SGD recipe, and
  negative-sampling algorithm are all from here.
- **Rendle, Krichene, Zhang, Anderson (2020).** *Neural Collaborative
  Filtering vs. Matrix Factorization Revisited.* RecSys 2020 — careful
  tuning of dot-product MF (BPR-style) outperforms MLP-based NCF; relevant
  to how aggressively BPR-MF should be tuned before comparison.
- **Dacrema, Cremonesi, Jannach (2019).** *Are We Really Making Much
  Progress? A Worrying Analysis of Recent Neural Recommendation
  Approaches.* RecSys 2019 — documents the sampled-negatives evaluation
  problem and shows tuned BPR-MF is competitive with much more complex
  models. Used extensively in exercise-05.
- **Tie-Yan Liu (2009).** *Learning to Rank for Information Retrieval.*
  Foundations and Trends in Information Retrieval 3(3):225–331 — the
  canonical survey framing pointwise vs pairwise vs listwise losses,
  which BPR extends to implicit-feedback recommendation.
