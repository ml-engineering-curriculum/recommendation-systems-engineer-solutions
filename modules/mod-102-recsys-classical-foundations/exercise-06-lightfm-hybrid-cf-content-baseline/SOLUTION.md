# exercise-06 — LightFM Hybrid CF + Content Baseline — Reference Solution

## 1. Solution overview

This exercise asks the learner to train a **hybrid collaborative + content
recommender** using LightFM (Kula, 2015, *"Metadata Embeddings for User and
Item Cold-start Recommendations,"* CBRecSys workshop at RecSys 2015), on
MovieLens or an equivalent dataset with side features.

LightFM is the final classical model of the module because:

1. It unifies collaborative filtering and content-based features under a
   single factor model: user / item representations are *sums of their
   feature embeddings*, so the model degrades gracefully to content-based
   when a user or item has no interactions.
2. It supports both the **WARP** (Weston et al., 2011) and **BPR**
   (exercise-03) losses in the same codebase, which lets the learner
   compare pairwise ranking losses on a controlled setup.
3. It is the standard starting point for **cold-start evaluation** in
   classical recsys courses: hold out all interactions of a subset of
   users (or items), and measure how well content features let the model
   recommend without any collaborative signal.

A reference-quality submission produces:

- A runnable LightFM training script using both user and item features.
- A **warm-start** evaluation (standard leave-one-last-out, same as
  previous exercises in the module).
- A **cold-start** evaluation that honestly measures performance on
  held-out users and/or items. This is the whole point.
- A short writeup explaining how the hybrid representation falls back to
  content features when CF signal is absent.

## 2. Implementation

### 2.1 The model

LightFM represents a user `u` as:

```
q_u = Σ_{f ∈ F_u} e_f^(user)         (and a bias b_u^(user) = Σ b_f^(user))
```

and similarly for an item `i`:

```
p_i = Σ_{f ∈ F_i} e_f^(item)         (and a bias b_i^(item) = Σ b_f^(item))
```

Features may include the "indicator" feature (equivalent to the raw
user/item id) and any number of side features. The score is a standard
dot product plus biases:

```
score(u, i) = q_u^T p_i + b_u^(user) + b_i^(item)
```

The loss is BPR or WARP; both are pairwise losses over triples
`(u, i, j)`.

Key consequence: if a new user has **no** interactions but known side
features (demographics), their representation is the sum of those
feature embeddings. Unseen users are not represented as zero.

### 2.2 Feature construction

Build feature matrices:

- `user_features`: sparse matrix of shape `(num_users, num_user_features)`.
  A row for user `u` has:
  - A `1` in the "user indicator" column `u` (or no indicator if you want
    a purely content-based model).
  - Multi-hot entries for demographic features (age bucket, gender,
    occupation on MovieLens 1M).
- `item_features`: sparse matrix of shape `(num_items, num_item_features)`.
  A row for item `i` has:
  - A `1` in the "item indicator" column `i`.
  - Multi-hot entries for genre, decade bucket, etc.

Include the indicator feature by default. Without it, LightFM is a pure
content model and will underperform on warm users.

### 2.3 Reference training script

```python
from lightfm import LightFM
from lightfm.data import Dataset
from lightfm.evaluation import recall_at_k, precision_at_k

dataset = Dataset()
dataset.fit(users=df.user_id.unique(),
            items=df.item_id.unique(),
            user_features=unique_user_feature_tags,
            item_features=unique_item_feature_tags)

(train_interactions, train_weights) = dataset.build_interactions(
    ((r.user_id, r.item_id, 1.0) for r in train_df.itertuples()))
user_features = dataset.build_user_features(
    ((u, feats) for u, feats in user_feat_iter), normalize=False)
item_features = dataset.build_item_features(
    ((i, feats) for i, feats in item_feat_iter), normalize=False)

model = LightFM(no_components=64,
                loss="warp",            # or "bpr"
                learning_rate=0.05,
                item_alpha=1e-6,
                user_alpha=1e-6,
                random_state=0)

model.fit(train_interactions,
          user_features=user_features,
          item_features=item_features,
          epochs=30, num_threads=4)
```

Record the exact LightFM version and random state in the writeup —
LightFM's compiled C core has produced slightly different numbers across
versions; reproducibility requires pinning.

### 2.4 Warm-start evaluation

Use the same **leave-one-last-out per user** protocol as exercises 01–03.
Score every unseen item for each user and report Recall@10 and NDCG@10
on the full item set.

```python
# LightFM's built-in recall_at_k samples from the test set, not from
# the full unseen pool. For an honest full-item evaluation, implement
# scoring directly:
scores = model.predict(
    user_ids=np.repeat(user_batch, num_items),
    item_ids=np.tile(np.arange(num_items), len(user_batch)),
    user_features=user_features,
    item_features=item_features,
).reshape(len(user_batch), num_items)
```

Mask out seen items and compute top-N metrics exactly as in exercise-01.

### 2.5 Cold-start evaluation (the point of the exercise)

Design at least one of the following, and run it.

**User cold-start.** Randomly select ~10% of users and *remove all their
training interactions*. Keep their one held-out positive for evaluation.
At score time, the model only has their side features to represent them.

```python
# Users partitioned into cold_users and warm_users.
# train_interactions contains no entries for cold_users.
# evaluate Recall@10 separately on cold_users and warm_users.
```

**Item cold-start.** Symmetric: remove all training interactions for a
held-out set of items; see whether genre/year embeddings alone let them
be recalled. This is the harder of the two tests.

The expected finding, which should be reported with numbers:

- A **pure CF** model (LightFM with only indicator features) gets ~0 on
  user cold-start — it has no representation for the cold user.
- A **hybrid** model (indicators + demographics) is strictly better than
  pure CF on cold users and roughly equal on warm users.
- A **content-only** model (no indicator features) underperforms the
  hybrid on warm users and is the best model purely-cold users can
  expect; depending on the dataset, it may approach the hybrid for the
  cold slice.

Do not invent numbers — report what your run produces and discuss what
it implies.

### 2.6 WARP vs BPR

Train the same model with `loss="warp"` and `loss="bpr"`; report both on
warm and cold evaluations. WARP's online hard-negative mining typically
helps on top-N ranking; BPR is the simpler, better-studied baseline
matching exercise-03.

## 3. Validation steps

1. **Pin the LightFM version.** Record `lightfm.__version__` in the
   writeup. Across major versions, defaults and internal weightings have
   shifted enough to change metrics.
2. **Confirm feature matrices include the indicator.** `print(
   user_features.shape[1])` should equal `num_users + num_side_features`,
   not `num_side_features`. The single most common bug is omitting the
   indicator by mistake and getting warm-start numbers that look like
   cold-start numbers.
3. **Cold-start partition is strict.** Assert that no interaction in
   `train_interactions` involves a cold user. If any slip in, the "cold"
   evaluation is actually warm.
4. **Reuse the evaluation harness from previous exercises.** The model
   under test is different; the evaluation is not. Reusing the harness
   is what makes the cross-model comparison honest.
5. **Report warm and cold slices separately.** A single aggregate number
   hides the point of the exercise.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Hybrid model: both indicators and side features present | Only indicators | Only side features | Both; verified with a shape assertion |
| Warm-start Recall@10 / NDCG@10 on full item set | Sampled negatives | One metric | Both, full-item |
| Cold-start evaluation run (user or item) | Not done | Mentioned only | Executed, numbers reported |
| LightFM version and random state recorded | Neither | One | Both; experiment is reproducible |
| WARP vs BPR comparison | Only one loss | Both without discussion | Both, with discussion of expected differences |
| Compared to ALS / BPR-MF on same split | No comparison | Mentioned only | Numbers on the same protocol |

A reference-quality submission scores **≥ 10/12** with no zero rows.

## 5. Common mistakes

- **Omitting the indicator feature.** Without it, the model has no
  per-user and per-item identity and collapses toward a popularity-ish
  content model. Warm-start metrics drop sharply; the learner may
  misdiagnose this as "hybrid doesn't help".
- **Aggregating warm and cold metrics.** One average number tells you
  nothing about the main thing LightFM is for. Always report the
  cold-user and cold-item slices separately.
- **Using `lightfm.evaluation.recall_at_k` without understanding it.**
  By default, it ranks against a subset of items, which is a sampled-
  negatives protocol (see exercise-05). For the final result, use a
  full-item evaluation written by hand.
- **Not pinning versions.** LightFM compiles to Cython and the numerical
  behavior has drifted across major versions. Pin it or the learner's
  numbers will not reproduce for the reviewer.
- **Treating WARP as strictly better than BPR.** WARP's hard-negative
  loop can make training unstable on very sparse data; sometimes BPR is
  the better choice. Evaluate, do not assume.

## 6. References

- **Kula (2015).** *Metadata Embeddings for User and Item Cold-start
  Recommendations.* CBRecSys workshop at RecSys 2015 — the paper that
  defines the LightFM representation and training recipe.
- **LightFM project.** <https://github.com/lyst/lightfm>. Reference
  implementation; pin the version you train with.
- **Weston, Bengio, Usunier (2011).** *WSABIE: Scaling Up to Large
  Vocabulary Image Annotation.* IJCAI 2011 — the paper introducing WARP,
  the loss used by LightFM's default option.
- **Rendle et al. (2009).** *BPR: Bayesian Personalized Ranking from
  Implicit Feedback.* UAI 2009 — the alternative loss; reused from
  exercise-03.
- **Dacrema, Cremonesi, Jannach (2019).** *Are We Really Making Much
  Progress?...* RecSys 2019 — reminder from exercise-05 that any claim
  about "hybrid beats pure CF" must come from the same split, same
  metric, same tuning budget. Apply that discipline here.
