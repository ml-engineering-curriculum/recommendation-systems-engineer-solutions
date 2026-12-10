# exercise-01 — Item-KNN and User-KNN From Scratch on MovieLens — Reference Solution

## 1. Solution overview

This exercise asks the learner to implement **two neighborhood collaborative
filtering baselines from scratch** on a MovieLens dataset:

1. **User-based KNN (UserKNN)** — predict a user's rating of an item as a
   weighted aggregate of ratings given by *similar users*.
2. **Item-based KNN (ItemKNN)** — predict the same rating as a weighted
   aggregate of *that user's* ratings on items *similar to the target item*.

Both are the canonical starting points for classical recsys because (a) they
are simple enough to implement in a single file from scratch, (b) they expose
the core modeling levers (similarity metric, neighborhood size `k`,
significance weighting, centering), and (c) when **tuned honestly**, they are
a strong baseline that many deep models fail to beat — a point revisited in
exercise-05.

A reference-quality submission produces:

- A runnable Python script (or notebook) that loads MovieLens, builds a
  sparse user-item matrix, computes similarities, generates top-N
  recommendations, and reports Recall@10, Precision@10, and NDCG@10.
- A short writeup comparing UserKNN vs ItemKNN results, with the
  hyperparameters fixed on a validation split (not the test split).
- Honest ablations: at minimum `k ∈ {10, 50, 100, 500}`, cosine vs Pearson
  similarity, and with/without mean centering.

## 2. Implementation

### 2.1 Dataset and split

Use **MovieLens 100K** or **MovieLens 1M** from [GroupLens](https://grouplens.org/datasets/movielens/).
Both are explicit-rating datasets (1–5 stars). For the top-N evaluation here
we binarize to implicit: a `(user, item)` pair is "positive" if rating ≥ 4.

Split strategy — `leave-one-last-out per user`:

- For each user with ≥ 5 interactions, hold out the chronologically latest
  positive as the test item.
- Hold out the second-latest as the validation item (for hyperparameter
  tuning).
- Everything else is training.

This split is simple, well-defined, and the same protocol used by many
published baselines — including the ones Dacrema et al. (2019) re-ran in
their reproducibility study. (See exercise-05.)

### 2.2 Build the sparse matrix

```python
import numpy as np
import pandas as pd
from scipy import sparse

def build_matrix(train_df, num_users, num_items):
    rows = train_df["user_idx"].to_numpy()
    cols = train_df["item_idx"].to_numpy()
    data = train_df["rating"].to_numpy(dtype=np.float32)
    R = sparse.csr_matrix((data, (rows, cols)),
                         shape=(num_users, num_items))
    return R
```

Store `R` as **CSR** for row-wise user access and keep a **CSC** copy for
column-wise item access. Dense representations will OOM on even MovieLens 1M
once similarities are materialized.

### 2.3 Similarity functions

Reference-quality submissions implement **cosine** and (optionally) **Pearson
correlation with mean-centering**.

```python
from sklearn.preprocessing import normalize

def cosine_item_similarity(R):
    # R: users x items (CSR). We want items x items.
    Rt = R.T.tocsr()                       # items x users
    Rt_norm = normalize(Rt, norm="l2", axis=1)
    S = Rt_norm @ Rt_norm.T                # items x items
    S.setdiag(0.0)                         # no self-similarity
    S.eliminate_zeros()
    return S.tocsr()

def topk_similarity(S, k):
    # Keep only top-k entries per row; zero the rest.
    S = S.tolil()
    for i in range(S.shape[0]):
        row = S.rows[i]
        vals = S.data[i]
        if len(vals) <= k:
            continue
        idx = np.argpartition(vals, -k)[-k:]
        S.rows[i] = [row[j] for j in idx]
        S.data[i] = [vals[j] for j in idx]
    return S.tocsr()
```

For UserKNN the same code is used on `R` directly (users × users).

**Significance weighting** (Herlocker et al., *An Empirical Analysis of
Design Choices in Neighborhood-Based Collaborative Filtering Algorithms*,
2002) is worth implementing as an optional flag: downweight similarities
computed from fewer than `γ` co-rated items by `min(co_rated, γ) / γ`. This
materially helps when the data is sparse.

### 2.4 Scoring

For ItemKNN, the predicted score for `(u, i)` is:

```
score(u, i) = sum_{j ∈ R(u)} sim(i, j) * r_{u,j}
            / sum_{j ∈ R(u)} |sim(i, j)|
```

where `R(u)` is the set of items user `u` has rated. In matrix form, for
top-N recommendation over all users:

```python
def recommend_item_knn(R, S, k_items_per_user=10, exclude_seen=True):
    # R: users x items (binary or rating). S: items x items (top-k, zero diag).
    scores = R @ S                # users x items
    if exclude_seen:
        scores = scores.toarray()
        scores[R.nonzero()] = -np.inf
    top = np.argpartition(-scores, k_items_per_user, axis=1)[:, :k_items_per_user]
    # Sort the selected top-N by score for each user.
    row_idx = np.arange(top.shape[0])[:, None]
    order = np.argsort(-scores[row_idx, top], axis=1)
    return top[row_idx, order]
```

For UserKNN the scoring is symmetric: `scores = S_user @ R` where `S_user`
is users × users top-`k`.

### 2.5 Evaluation

Implement three metrics on the held-out test positive, taking the full
unseen item set as the candidate pool (do **not** sample negatives — see
Common Mistakes):

- **Recall@N** (also called HitRate@N for one held-out item): did the
  held-out item land in the top-N?
- **Precision@N**: equal to `Recall@N / N` here since there is one positive.
- **NDCG@N**: `1 / log2(rank + 1)` if the held-out item is in top-N, else 0.

```python
def evaluate(preds, ground_truth, n=10):
    hits, ndcgs = [], []
    for u, test_item in ground_truth.items():
        top_n = preds[u][:n]
        if test_item in top_n:
            rank = int(np.where(top_n == test_item)[0][0]) + 1
            hits.append(1.0)
            ndcgs.append(1.0 / np.log2(rank + 1))
        else:
            hits.append(0.0); ndcgs.append(0.0)
    return {"recall@n": np.mean(hits),
            "ndcg@n":   np.mean(ndcgs),
            "n":        n}
```

### 2.6 Expected qualitative results

On MovieLens 1M with the leave-one-last-out protocol and tuned `k`:

- **ItemKNN usually beats UserKNN** on top-N ranking. Item similarity is
  computed from many more co-rating signals per pair than user similarity
  and is more stable under new users.
- **`k` has a broad plateau**, typically `k ∈ [50, 500]` for ItemKNN on
  MovieLens — the exact optimum is dataset-dependent and should be reported
  from the *validation* split, not tuned on test.
- **Cosine + significance weighting** typically ≥ raw Pearson on top-N
  ranking metrics; Pearson is more useful when the task is rating
  prediction (RMSE) rather than top-N.

Do not claim specific numeric baselines without re-running — see Common
Mistakes.

## 3. Validation steps

A learner can self-check their implementation against this sequence:

1. **Sanity: a user's own history cannot leak.** After computing
   recommendations for user `u`, assert that no item in `R(u)` appears in
   the top-N list. This catches the single most common bug.
2. **Sanity: symmetric similarity.** For cosine, assert `S[i, j] == S[j, i]`
   to numerical tolerance before top-k truncation. For top-k matrices the
   matrix is **not** symmetric; document that explicitly in the writeup.
3. **Sanity: popular items dominate when `k` is huge.** As `k → num_items`,
   ItemKNN degrades toward a popularity recommender. Plot top-N popularity
   bias vs `k` and confirm the curve goes the right way.
4. **Reproducibility: fixed seed, fixed split, fixed `k`.** Running the
   script twice must produce identical metrics. If not, there is hidden
   nondeterminism (likely in `argpartition` tie-breaking or in the random
   split).
5. **Honest tuning:** confirm that the `k` and similarity choice reported in
   the writeup were selected on the **validation** split, and that the
   number in the writeup is the **test** metric at that fixed setting.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Both UserKNN and ItemKNN implemented | Only one | Both but one is broken | Both, from scratch, same evaluation harness |
| Sparse representation throughout | Dense matrices | Dense in hot path | CSR/CSC, no OOM on MovieLens 1M |
| Split is leave-one-last-out per user and explicit | Random split or unspecified | Chronological but global | Per-user chronological hold-out, validation + test |
| Hyperparameters tuned on validation, reported on test | Tuned on test | Only one `k` tried | Grid over `k` and similarity, validation picks, test reported |
| Metrics include Recall@N and NDCG@N over the full item set | Only RMSE | Recall@N with sampled negatives | Recall + NDCG, full-item ranking, no negative sampling |
| Writeup includes an honest ablation | No comparison | One axis varied | At least two axes (`k`, similarity, with/without centering) |
| Excludes seen items from recommendations | Not excluded | Excluded in some code paths | Excluded everywhere, asserted in a test |

A reference-quality submission scores **≥ 12/14** with no zero rows.

## 5. Common mistakes

- **Sampled-negative evaluation.** Ranking the held-out positive against
  only 99 sampled negatives (the "HR@10 on 100 candidates" protocol popular
  in older papers) is misleading — it inflates metrics and compresses the
  gap between methods. Rank against the **full** unseen item set. This
  critique is central to Dacrema et al. (2019); see exercise-05 for the
  deep dive.
- **Leaky splits.** Using a random 80/20 split across all interactions
  means a user's future rating informs their training history. Always split
  *within user* and *by time* for top-N evaluation.
- **Not excluding seen items.** Without `scores[R.nonzero()] = -inf`,
  ItemKNN will often recommend items the user has already consumed; the
  held-out positive trivially appears near the top for the wrong reason.
- **Materializing dense similarity matrices.** On MovieLens 1M, a dense
  items-by-items `float32` similarity matrix is ~1.6 GB; on MovieLens 25M,
  dense is not feasible. Use sparse arithmetic and truncate to top-`k`
  before persisting.
- **Reporting numbers tuned on test.** Pick `k` and similarity on
  validation, then run test **once**. Reporting the best test number across
  many `k` values is a well-known source of inflated baselines.
- **Treating ratings as interactions without thought.** Binarizing at `≥4`
  is one defensible choice; treating all ratings including 1-star as
  positives is not. Decide, write it down, and justify it.

## 6. References

- **GroupLens — MovieLens datasets.** Canonical source for the MovieLens
  100K / 1M / 25M datasets used throughout this module.
  <https://grouplens.org/datasets/movielens/>
- **Herlocker, Konstan, Borchers, Riedl (1999).** *An Algorithmic Framework
  for Performing Collaborative Filtering.* SIGIR 1999 — the canonical
  UserKNN formulation with significance weighting.
- **Sarwar, Karypis, Konstan, Riedl (2001).** *Item-Based Collaborative
  Filtering Recommendation Algorithms.* WWW 2001 — the canonical ItemKNN
  paper.
- **Herlocker, Konstan, Riedl (2002).** *An Empirical Analysis of Design
  Choices in Neighborhood-Based Collaborative Filtering Algorithms.*
  Information Retrieval — the paper that introduces and quantifies
  significance weighting and neighborhood size effects.
- **Dacrema, Cremonesi, Jannach (2019).** *Are We Really Making Much
  Progress? A Worrying Analysis of Recent Neural Recommendation
  Approaches.* RecSys 2019 — explains why honestly tuned ItemKNN is a
  strong baseline and documents the full-item vs sampled-negatives
  evaluation issue. Used extensively in exercise-05.
