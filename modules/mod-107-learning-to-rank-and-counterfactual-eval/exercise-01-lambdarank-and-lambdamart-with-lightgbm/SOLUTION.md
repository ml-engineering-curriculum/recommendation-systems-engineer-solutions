# exercise-01 — LambdaRank and LambdaMART with LightGBM — Reference Solution

## 1. Solution overview

This exercise asks the learner to train a **LambdaMART** ranker with
LightGBM's `lambdarank` objective on a labelled LTR dataset
(MSLR-WEB10K / MSLR-WEB30K, LETOR, or an equivalent `(qid, features,
graded_label)` corpus) and to report a defensible **NDCG@10** on a
held-out query set.

LambdaMART is the production workhorse of learning-to-rank: it is a
gradient-boosted tree ensemble whose per-example gradient is not the
derivative of a simple pointwise loss, but the **LambdaRank
pseudo-gradient** — a pairwise force between documents of the same
query weighted by the **ΔNDCG** that would result from swapping them.
Burges's "From RankNet to LambdaRank to LambdaMART: An Overview"
(2010) is the canonical write-up: start from a pairwise RankNet
cross-entropy, replace the weight of each pair by |ΔNDCG|, and you
get a gradient that *directly* optimises NDCG even though NDCG itself
is non-differentiable.

LightGBM implements this as the `objective=lambdarank` training
objective. The learner's deliverable has three parts:

1. A loader that produces **LightGBM `Dataset` objects with a
   `group` array** — the critical, easy-to-get-wrong artifact that
   tells the tree learner which rows belong to the same query.
2. A training run with `objective=lambdarank`,
   `metric=ndcg`, `eval_at=[1,3,5,10]`, `lambdarank_truncation_level`
   set, and early stopping on val NDCG@10.
3. A reported **test NDCG@k**, a **per-query NDCG distribution**
   (not just the mean), and a short discussion of **feature
   importance** vs. the published MSLR baselines.

This exercise is the GBDT baseline that [exercise-02](../exercise-02-tf-ranking-neural-vs-gbdt-ablation/SOLUTION.md)
ablates against a TF-Ranking neural ranker. If the GBDT numbers here
are wrong, the ablation there is meaningless — so the validation
contract in §3 matters.

## 2. Implementation

### 2.1 Pipeline shape

```
MSLR / LETOR SVMlight files (train.txt, vali.txt, test.txt)
    rows: label qid:q 1:f1 2:f2 ... 136:f136 # docid=...
          │
          ▼
┌─────────────────────────────────────────────────────────┐
│ Loader                                                  │
│   parse SVMlight → X ∈ ℝ^{N×F}, y ∈ ℤ^N, qid ∈ ℤ^N      │
│   group = run-length encoding of qid                    │
│   assert sum(group) == len(y)                           │
└──────────────────────┬──────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────┐
│ LightGBM Dataset                                        │
│   lgb.Dataset(X_train, y_train, group=g_train)          │
│   lgb.Dataset(X_vali,  y_vali,  group=g_vali, reference=train)│
└──────────────────────┬──────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────┐
│ lgb.train(params, train_ds, valid_sets=[train, vali],   │
│           callbacks=[early_stopping(100), log_eval()])  │
│   objective=lambdarank                                  │
│   metric=ndcg,  eval_at=[1,3,5,10]                      │
│   lambdarank_truncation_level=10                        │
└──────────────────────┬──────────────────────────────────┘
                       ▼
     predict on test → group-aware NDCG@k + per-query distribution
```

### 2.2 Dataset contract

```
label          int    graded relevance in {0,1,2,3,4} (MSLR) or {0,1,2} (LETOR)
qid            int    query id; contiguous rows with the same qid = one query
feature_i      float  1-indexed in SVMlight; convert to 0-indexed
group          int[]  run-length encoding of qid: sum(group) == len(y)
```

The `group` array is the single most common source of silent errors
in LambdaMART training. It is **not** the vector of qids — it is the
number of rows per query, in the order the rows appear. If the rows
are not pre-sorted by qid, `group` is wrong and LightGBM will
average pairs across unrelated queries, which lifts training loss
but destroys NDCG.

### 2.3 Loader

```python
# loader.py
import numpy as np
from sklearn.datasets import load_svmlight_file

def load_ltr_svmlight(path: str):
    """Load an MSLR/LETOR-style SVMlight file and return (X, y, group).

    group[i] = number of rows belonging to the i-th distinct qid, in
    the order the file lists them. Requires that rows of the same qid
    are contiguous — MSLR and LETOR files satisfy this; a shuffled
    file will not.
    """
    X, y, qid = load_svmlight_file(path, query_id=True)
    # Assert contiguity: if a qid repeats non-contiguously, abort.
    changes = np.diff(qid) != 0
    seen_qids = set()
    cur = qid[0]
    seen_qids.add(cur)
    for q in qid[1:]:
        if q != cur:
            if q in seen_qids:
                raise ValueError(
                    f"qid {q} appears non-contiguously; sort the file by qid first")
            seen_qids.add(q)
            cur = q
    # Group sizes = run-length encoding of qid. np.diff drops one element,
    # so prepend 0 for the first row (which is always the start of group 0).
    group_idx = np.concatenate([[0], np.cumsum(changes).astype(int)])
    group = np.bincount(group_idx)
    assert group.sum() == len(y), (group.sum(), len(y))
    return X.toarray().astype(np.float32), y.astype(np.int32), group
```

Two properties the review will check:

- **`group.sum() == len(y)`.** If this assertion fails, training will
  either crash or (worse) run with a truncated last group and produce
  NDCG numbers that quietly miss the tail of the dataset.
- **Contiguity check.** A silently reshuffled file (e.g., a learner
  who did `df.sample(frac=1)` to get a "better" split) is the single
  most common cause of NDCG that looks ~0.05 lower than published
  baselines with no visible bug.

### 2.4 Training

```python
# train.py
import lightgbm as lgb
from loader import load_ltr_svmlight

X_tr, y_tr, g_tr = load_ltr_svmlight("MSLR-WEB10K/Fold1/train.txt")
X_va, y_va, g_va = load_ltr_svmlight("MSLR-WEB10K/Fold1/vali.txt")
X_te, y_te, g_te = load_ltr_svmlight("MSLR-WEB10K/Fold1/test.txt")

train_ds = lgb.Dataset(X_tr, label=y_tr, group=g_tr)
vali_ds  = lgb.Dataset(X_va, label=y_va, group=g_va, reference=train_ds)

params = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "eval_at": [1, 3, 5, 10],
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 5,
    "lambdarank_truncation_level": 10,  # match the headline metric k
    "label_gain": [0, 1, 3, 7, 15],     # 2^rel - 1 for rel in {0..4}
    "verbosity": -1,
}

model = lgb.train(
    params,
    train_ds,
    num_boost_round=2000,
    valid_sets=[train_ds, vali_ds],
    valid_names=["train", "vali"],
    callbacks=[
        lgb.early_stopping(stopping_rounds=100),
        lgb.log_evaluation(period=50),
    ],
)
```

Three choices the writeup must defend:

1. **`lambdarank_truncation_level` matches the headline metric.**
   LightGBM only computes |ΔNDCG| for pairs whose contribution falls
   within the top-K; set K to the k you are going to report (10 for
   this exercise). Default is 30; using the default while reporting
   NDCG@10 means the gradient is optimising a different objective
   than the one you report.
2. **`label_gain` matches the grading scale.** The default is
   `[0, 1, 3, 7, 15]` which equals `2^rel - 1` for `rel ∈ {0..4}` —
   exactly MSLR's scale. A LETOR corpus with 3 grades needs
   `[0, 1, 3]`. Mismatched gains silently weight documents wrong and
   are invisible in metric curves.
3. **Early stopping on vali NDCG@10.** Trees are cheap to overfit on
   large LTR corpora. Hundreds of rounds past the vali peak often
   gives a better train NDCG and a worse test NDCG. Use early
   stopping; record the best iteration.

### 2.5 Evaluation

```python
# eval.py
import numpy as np
import pandas as pd

def ndcg_at_k(y_true, y_score, k=10, gains="exponential"):
    order = np.argsort(-y_score)[:k]
    rels = np.asarray(y_true)[order]
    if gains == "exponential":
        gains_arr = (2.0 ** rels) - 1.0
    else:
        gains_arr = rels
    discounts = 1.0 / np.log2(np.arange(len(rels)) + 2)
    dcg = (gains_arr * discounts).sum()
    # Ideal DCG
    ideal = np.sort(y_true)[::-1][:k]
    if gains == "exponential":
        ideal_gains = (2.0 ** ideal) - 1.0
    else:
        ideal_gains = ideal
    ideal_discounts = 1.0 / np.log2(np.arange(len(ideal)) + 2)
    idcg = (ideal_gains * ideal_discounts).sum()
    return dcg / idcg if idcg > 0 else 0.0


def per_query_ndcg(model, X, y, group, k=10):
    scores = model.predict(X)
    out = []
    i = 0
    for g in group:
        ys = y[i:i+g]
        ss = scores[i:i+g]
        out.append(ndcg_at_k(ys, ss, k))
        i += g
    return np.array(out)

per_q = per_query_ndcg(model, X_te, y_te, g_te, k=10)
print(f"test NDCG@10 mean = {per_q.mean():.4f}")
print(f"test NDCG@10 median = {np.median(per_q):.4f}")
print(f"test NDCG@10 p10 = {np.quantile(per_q, 0.10):.4f}")
```

Report the **mean, median, p10, and p90** — not only the mean.
LambdaMART tends to look fine on average while being very bad on the
tail of hard queries; the p10 is what a product team cares about.

### 2.6 Feature importance

```python
import pandas as pd

imp = pd.DataFrame({
    "feature": [f"f{i}" for i in range(X_tr.shape[1])],
    "gain": model.feature_importance(importance_type="gain"),
    "split": model.feature_importance(importance_type="split"),
}).sort_values("gain", ascending=False)
print(imp.head(20))
```

MSLR's top features are consistently **BM25**, **PageRank**, and the
**covered query term ratio in anchor text / body** — if a learner's
top-10 is dominated by low-level dense features (feature numbers in
the 90s–130s), the preprocessing or feature-index mapping is wrong.
Cross-reference against the MSLR feature list published by Microsoft
Research (see §6).

## 3. Validation steps

1. **Group sum invariant.** `group_train.sum() == len(y_train)` for
   every split. The loader asserts this; CI should re-assert on the
   serialised `Dataset` by iterating and counting.
2. **Monotonicity on `label_gain`.** `label_gain` is non-decreasing
   and starts at 0. A gain list that is not monotone makes
   `ndcg_gain(rel=k) < ndcg_gain(rel=k-1)` possible, which is a bug
   LightGBM won't warn about.
3. **Train/val NDCG@10 both reported during training.** The train
   curve should climb to ~0.60+ on MSLR-WEB10K and the val curve
   should plateau around 0.45–0.50 for a competent run. Train NDCG
   near 1.0 with val NDCG at 0.45 means the trees are memorising
   per-query — reduce `num_leaves` or increase `min_data_in_leaf`.
4. **Early stopping engaged.** `best_iteration` is strictly less
   than `num_boost_round`. If it equals `num_boost_round`, the model
   never plateaued — train longer or early stopping did not trigger
   because the window was too narrow.
5. **Deterministic replay.** Two training runs with the same seed
   and the same `Dataset.save_binary()` serialised data produce
   identical `best_score` numbers. If not, there is non-determinism
   in the data loader (SVMlight parser line order, dict iteration,
   etc.).
6. **Per-query distribution.** Reported alongside the mean: median,
   p10, p90, and the count of queries with NDCG@10 == 0 (the
   "impossible" queries). An NDCG@10 == 0 query usually means every
   relevant document has grade 0 in the top-10 predictions — a
   feature mapping bug if it happens often.
7. **Top-feature-importance sanity check.** The top 5 features by
   gain match the published MSLR baseline list (BM25 variants,
   PageRank, covered query term ratio) within a few positions. A
   completely different top-5 means feature indices were shifted by
   one somewhere.
8. **No label leakage across folds.** For MSLR's 5-fold layout,
   assert that `set(qids_train) ∩ set(qids_test) == ∅`. The MSLR
   release ships this way; a learner who joined all folds and
   re-split by row will leak qids and inflate NDCG by a wide margin.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| `group` array constructed correctly and asserted | Hard-coded or absent | Built but not asserted | Built, asserted sum, asserted contiguity |
| `objective=lambdarank` with correct `metric=ndcg` and `eval_at` | Different objective | Right objective, default metric | Correct objective; `eval_at=[1,3,5,10]`; `lambdarank_truncation_level` matches reported k |
| `label_gain` matches the grading scale of the dataset | Wrong gains | Defaults used without justification | Gains justified, match 2^rel − 1 for the relevance set |
| Early stopping engaged on val NDCG@10 | None | Set but never triggers | `best_iteration` recorded; plateau visible in logs |
| Per-query NDCG distribution reported | Only mean | Mean + one quantile | Mean, median, p10, p90, zero-count |
| Feature importance cross-checked against known MSLR top features | None | Reported without comparison | Top-5 compared to published baseline features |
| Deterministic / reproducible | Seed missing | Seed set, no binary snapshot | Seed + `Dataset.save_binary` snapshot + logged params |
| Discussion: why LambdaRank gradient and not pointwise | Missing | One sentence | Explicit derivation sketch: RankNet pairwise CE weighted by \|ΔNDCG\| |
| Qid leakage check | Not checked | Mentioned | `set(qids_train) ∩ set(qids_test) == ∅` asserted |

A reference-quality submission scores **≥ 14/18** with no zero rows.

## 5. Common mistakes

- **Shuffled rows, broken `group`.** The number-one cause of
  silently bad NDCG. `df.sample(frac=1)` before building the group
  array is the classic footgun. Keep the SVMlight row order, sort
  by qid *only if* it is already grouped, and assert contiguity.
- **Reporting NDCG@10 while training optimised NDCG@30 (the
  default).** `lambdarank_truncation_level=30` is the LightGBM
  default; it means the gradient weights pairs by |ΔNDCG@30|. If
  your headline metric is NDCG@10, set the truncation level to 10
  so the gradient optimises what you measure.
- **Default `label_gain` on a 3-grade LETOR corpus.** The default
  gains `[0, 1, 3, 7, 15]` assume 5 grades. On LETOR 3.0 (grades 0,
  1, 2), the un-used entries make grade 2 look 15× as valuable as
  grade 0 instead of 3×, and the model over-fits the few grade-2
  documents.
- **Using a single-example `fit()` instead of `lgb.train` with a
  `Dataset`.** The sklearn-style `LGBMRanker.fit()` wrapper accepts
  a `group` kwarg but silently drops it if passed as `List[int]`
  instead of `np.ndarray`. Prefer the native `lgb.train` interface
  and assert `group.dtype == np.int32`.
- **Averaging NDCG across queries of wildly different sizes without
  noting it.** NDCG is a per-query quantity; the mean is an unweighted
  average. A corpus with a few huge queries (a thousand candidates)
  and many small ones (five candidates) will produce a mean NDCG
  that is dominated by the easy small queries. Report the quantiles.
- **Cross-fold leakage.** MSLR is released as 5 folds specifically
  so no qid appears in both train and test of the same fold. Joining
  folds and re-splitting on rows breaks this and makes NDCG@10
  jump by several points for no legitimate reason.
- **Claiming LambdaMART "optimises NDCG" without the pairwise
  derivation.** The LambdaRank/LambdaMART gradient is the
  *pairwise RankNet gradient scaled by |ΔNDCG|*, not a direct
  derivative of NDCG (NDCG is not differentiable). The distinction
  matters when a learner tries to extend the objective; the
  Burges (2010) overview is the reference.

## 6. References

- **Burges, C. "From RankNet to LambdaRank to LambdaMART: An
  Overview."** Microsoft Research Technical Report MSR-TR-2010-82.
  The canonical derivation.
  <https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/>
- **Ke, G. et al. "LightGBM: A Highly Efficient Gradient Boosting
  Decision Tree."** NeurIPS 2017.
  <https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html>
- **LightGBM `lambdarank` documentation** — objective, parameter
  reference, and the authoritative definition of
  `lambdarank_truncation_level` and `label_gain`.
  <https://lightgbm.readthedocs.io/en/latest/Parameters.html>
- **Microsoft Learning to Rank Datasets (MSLR-WEB10K / WEB30K)** —
  includes the feature list cross-referenced in §2.6.
  <https://www.microsoft.com/en-us/research/project/mslr/>
- **LETOR: Learning to Rank for Information Retrieval** — the
  original LETOR 3.0 / 4.0 corpora.
  <https://www.microsoft.com/en-us/research/project/letor-learning-rank-information-retrieval/>
- **OWASP Machine Learning Security Top 10** — ML02 Data Poisoning
  applies to LTR corpora assembled from click logs, and ML06 AI
  Supply Chain Attacks applies to downloaded feature artifacts.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — "Poison Training Data" is the technique to cite
  when discussing adversarial grading / click fraud against an LTR
  training corpus.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework** — the Measure function
  frames NDCG + per-query distribution as the measurement panel;
  the Manage function covers the retraining trigger when NDCG
  degrades, which mod-111 picks up.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-105 [exercise-01 — DLRM on Criteo](../../mod-105-deep-ranking-models-and-multitask/exercise-01-dlrm-training-on-criteo-with-torchrec/SOLUTION.md) — pointwise CTR baseline that LambdaMART's pairwise ranking is the LTR counterpart to.
- Mod-107 [exercise-02 — TF-Ranking vs GBDT](../exercise-02-tf-ranking-neural-vs-gbdt-ablation/SOLUTION.md) — the ablation this exercise is the GBDT side of.
- Mod-107 [exercise-03 — Position-Bias Estimation](../exercise-03-position-bias-estimation-with-randomised-swap-intervention/SOLUTION.md) — graded relevance labels assumed here are biased in log-derived corpora; that exercise estimates the bias.
