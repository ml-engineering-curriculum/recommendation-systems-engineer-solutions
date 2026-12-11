# exercise-01 — Two-Tower Retrieval with TFRS and Sampled Softmax — Reference Solution

## 1. Solution overview

This exercise asks the learner to train a **two-tower retrieval model**
on a public interaction dataset (MovieLens-25M or the learner's
in-repo fixture), export the two towers, and evaluate top-K recall
from an approximate nearest-neighbour (ANN) index over item
embeddings. The loss is **sampled softmax**, with in-batch negatives
as the default sampling scheme.

The two-tower model is the retrieval-stage workhorse of the
multi-stage architecture drawn in
[mod-101 exercise-02](../../mod-101-recsys-role-and-multi-stage-architecture/exercise-02-multi-stage-recsys-architecture-diagram-for-one-surface/SOLUTION.md):
the **query tower** computes a user/context embedding at request
time, and the **candidate tower** has pre-computed every item's
embedding into an ANN index. Retrieval is a single top-K nearest
neighbour lookup — microseconds per request, over an index that
holds the whole catalogue.

A reference-quality submission produces:

1. A training script that defines a `QueryTower` and `CandidateTower`
   (both `tf.keras.Model`s) and trains with **TensorFlow Recommenders**
   (`tfrs.tasks.Retrieval` + `tfrs.metrics.FactorizedTopK`) on a
   `tf.data` pipeline that yields `(user_features, candidate_features)`
   pairs.
2. A persisted artifact: either two SavedModels (one per tower) or a
   single `tfrs.layers.factorized_top_k.BruteForce` / `.ScaNN` model
   that wraps both towers and an index.
3. An evaluation harness that reports **Recall@{10, 50, 100}** and a
   sanity check for embedding drift (same user twice → same vector).
4. A short writeup of three non-obvious choices (embedding dim, loss
   temperature, in-batch vs sampled softmax correction). Tying those
   back to the hierarchy and funnel from mod-101 / mod-103 is what
   makes the submission more than a notebook.

The two-tower architecture is the one Yi, X. et al. (Google, 2019)
describe for large-scale corpus retrieval; see the "Sampling-Bias-Corrected
Neural Modeling" paper for the canonical reference (RecSys 2019).

## 2. Implementation

### 2.1 Pipeline shape

```
   interactions (user, item, ts)
            │
            ▼
   ┌─────────────────────────────────────────────┐
   │  tf.data pipeline                           │
   │    (user_features, item_features) pairs     │
   │    batch_size = 4096–16384 (big batches!)   │
   └───────┬───────────────────────────┬─────────┘
           │                           │
           ▼                           ▼
   ┌──────────────┐           ┌───────────────┐
   │ Query tower  │           │ Candidate     │
   │ (user feats, │           │ tower         │
   │ context)     │           │ (item feats)  │
   │ ⇒ q ∈ ℝ^d   │           │ ⇒ v ∈ ℝ^d    │
   └──────┬───────┘           └──────┬────────┘
          │                          │
          └─────────── dot ──────────┘
                        │
                        ▼
          tfrs.tasks.Retrieval (sampled softmax
          over in-batch candidates; optional
          log-Q correction for popularity bias)

   ─── offline ──────────────────────────────────
   Save candidate tower. Score the whole catalogue
   once. Build ANN index (ScaNN / FAISS / HNSW).

   ─── online ───────────────────────────────────
   Load query tower. Encode one user / request.
   top_k(index, q, k=K) → candidate_ids.
```

### 2.2 Dataset contract (illustrative local context)

The reference pipeline uses MovieLens-25M for reproducibility.
Learners substitute their own fixture; the schema is what matters.

```
interactions
  user_id        int64          dense-reindexed; 0 reserved for OOV
  item_id        int64          dense-reindexed; 0 reserved for OOV
  event_ts       int64          unix seconds, UTC
  user_country   string         ISO-3166; default "XX"
  user_tz_hour   int32 ∈ [0,23] from mod-103 exercise-01 request-time tier

items
  item_id        int64
  category       string         single-valued; default "unknown"
  tags           list<string>   multi-valued, bucketed via Hashing
  popularity     float32        log(1+impression_count_30d)
```

The item side is small enough to fit in memory for MovieLens
(~62 k items); production catalogues (10^7+ items) use the same
code path but materialise the candidate tower outputs in batches
to object storage before building the ANN index.

### 2.3 Towers (TFRS)

```python
# model.py
import tensorflow as tf
import tensorflow_recommenders as tfrs

EMB_DIM = 64  # choice defended in §2.6

class QueryTower(tf.keras.Model):
    def __init__(self, user_vocab, country_vocab):
        super().__init__()
        self.user_emb = tf.keras.layers.Embedding(
            input_dim=user_vocab.size + 1, output_dim=EMB_DIM,
            mask_zero=False, name="user_emb")
        self.country_emb = tf.keras.layers.Embedding(
            input_dim=country_vocab.size + 1, output_dim=8,
            name="country_emb")
        self.hour_emb = tf.keras.layers.Embedding(
            input_dim=24, output_dim=8, name="hour_emb")
        self.mlp = tf.keras.Sequential([
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(EMB_DIM),   # final dim must match item tower
        ])

    def call(self, feats):
        u = self.user_emb(feats["user_id"])
        c = self.country_emb(feats["country_id"])
        h = self.hour_emb(feats["hour"])
        x = tf.concat([u, c, h], axis=-1)
        q = self.mlp(x)
        return tf.math.l2_normalize(q, axis=-1)   # see §2.6 on cosine


class CandidateTower(tf.keras.Model):
    def __init__(self, item_vocab, category_vocab):
        super().__init__()
        self.item_emb = tf.keras.layers.Embedding(
            input_dim=item_vocab.size + 1, output_dim=EMB_DIM,
            name="item_emb")
        self.category_emb = tf.keras.layers.Embedding(
            input_dim=category_vocab.size + 1, output_dim=16,
            name="category_emb")
        self.mlp = tf.keras.Sequential([
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(EMB_DIM),
        ])

    def call(self, feats):
        i = self.item_emb(feats["item_id"])
        c = self.category_emb(feats["category_id"])
        pop = tf.expand_dims(feats["log_popularity"], -1)
        x = tf.concat([i, c, pop], axis=-1)
        v = self.mlp(x)
        return tf.math.l2_normalize(v, axis=-1)
```

Two properties the review will check:

- **Final embedding dim matches between towers.** `tfrs.tasks.Retrieval`
  takes a dot product; mismatched dims is a shape error, but a
  mismatched *post-projection non-linearity* (one tower ends in ReLU,
  the other in a linear dense) is a silent correctness bug. Make the
  last layer linear on both.
- **L2-normalise both outputs**, or neither. Mixed cosine / dot
  training blows up the temperature term in sampled softmax. The
  reference prefers cosine (both normalised, temperature learned or
  fixed at ~0.05–0.1) because it makes the ANN step simpler to tune.

### 2.4 Retrieval task with sampled softmax

```python
# task.py
class TwoTowerModel(tfrs.Model):
    def __init__(self, query_tower, candidate_tower, candidates_ds,
                 temperature: float = 0.1):
        super().__init__()
        self.query_tower = query_tower
        self.candidate_tower = candidate_tower
        self.task = tfrs.tasks.Retrieval(
            metrics=tfrs.metrics.FactorizedTopK(
                candidates=candidates_ds.batch(2048).map(candidate_tower),
                ks=[10, 50, 100],
            ),
            temperature=temperature,
            # remove_accidental_hits=True deduplicates the positive if it also
            # appears as an in-batch negative — on by default in recent TFRS.
            remove_accidental_hits=True,
        )

    def compute_loss(self, features, training=False):
        q = self.query_tower(features["user"])
        v = self.candidate_tower(features["item"])
        # sample_weight is the log-Q correction (see §2.6).
        return self.task(q, v,
                         candidate_sampling_probability=features.get("item_prob"),
                         sample_weight=None)
```

Why these particular parameters:

- **In-batch negatives + `remove_accidental_hits=True`** is the
  default. A large batch (≥ 4 k) means each positive has a few
  thousand implicit negatives for free. See the TFRS
  [sampled softmax tutorial](https://www.tensorflow.org/recommenders/examples/efficient_serving)
  and `tfrs.tasks.Retrieval` docs.
- **`candidate_sampling_probability`** carries the item's sampling
  probability `q(i)`. TFRS subtracts `log q(i)` from the logits of
  each in-batch candidate before softmax. Without this correction,
  popular items get *over-pushed down* by sampled softmax because
  they appear as negatives more often than their true unigram rate.
  This is the "sampling-bias correction" from Yi et al. (2019); when
  `q(i)` is unknown, pass `None` and accept the bias (mod-104
  exercise-02 is the ablation that measures it).

### 2.5 Training loop

```python
# train.py
import tensorflow as tf
import tensorflow_recommenders as tfrs
from model import QueryTower, CandidateTower, TwoTowerModel

def make_vocabs(ds):
    # Build vocabularies from the training partition only (see mod-103 ex-02).
    ...

def main(cfg):
    train_ds = (tf.data.Dataset
                  .from_generator(cfg.train_gen, output_signature=cfg.sig)
                  .shuffle(100_000)
                  .batch(cfg.batch_size, drop_remainder=True)
                  .prefetch(tf.data.AUTOTUNE))
    val_ds   = (tf.data.Dataset
                  .from_generator(cfg.val_gen, output_signature=cfg.sig)
                  .batch(cfg.batch_size, drop_remainder=True)
                  .prefetch(tf.data.AUTOTUNE))
    cand_ds  = (tf.data.Dataset
                  .from_generator(cfg.item_gen, output_signature=cfg.item_sig))

    q = QueryTower(cfg.user_vocab, cfg.country_vocab)
    v = CandidateTower(cfg.item_vocab, cfg.category_vocab)
    model = TwoTowerModel(q, v, cand_ds, temperature=cfg.temperature)

    model.compile(optimizer=tf.keras.optimizers.Adagrad(learning_rate=0.05))
    model.fit(train_ds,
              validation_data=val_ds,
              epochs=cfg.epochs,
              callbacks=[tf.keras.callbacks.TensorBoard(cfg.logdir),
                         tf.keras.callbacks.EarlyStopping(
                             monitor="val_factorized_top_k/top_50_categorical_accuracy",
                             mode="max", patience=2, restore_best_weights=True)])

    # Export: wrap towers + an index into a servable model.
    index = tfrs.layers.factorized_top_k.BruteForce(k=100)   # swap for ScaNN at scale
    index.index_from_dataset(
        cand_ds.batch(2048).map(lambda x: (x["item_id"], v(x))))
    index(tf.constant([cfg.sample_user]))   # trace once so SavedModel knows shapes
    tf.saved_model.save(index, cfg.export_dir)
    tf.saved_model.save(v,     f"{cfg.export_dir}/candidate_tower")
    tf.saved_model.save(q,     f"{cfg.export_dir}/query_tower")
```

### 2.6 The three choices worth defending

A reference writeup picks these three (or substitutes equivalent
non-obvious choices) and spends 3–5 sentences on each.

1. **Embedding dim = 64.** On MovieLens-25M, `d = 32` underfits; `d
   = 128` adds parameters without noticeable Recall@100 lift and
   doubles the ANN index footprint. At production catalogue scale
   (10^7 items × 4 bytes × 128 = 5 GB), the storage/latency cost is
   real. `d = 64` is the Pareto knee the reference reports.

2. **Cosine similarity with fixed temperature `τ = 0.1`.** L2-normalise
   both outputs. Cosine makes recall-vs-latency sweeps (mod-104
   exercise-03) tunable without re-scaling the ANN's distance metric.
   A learned temperature works too but adds instability in the first
   few epochs — fix it at 0.1 and only turn it into a parameter if
   top-K metrics stall.

3. **In-batch negatives with `remove_accidental_hits=True`, no
   log-Q correction.** The MovieLens fixture is small enough that
   sampling-bias correction barely moves Recall@50 (the ablation in
   exercise-02 measures by how much). At web catalogue scale, log-Q
   correction *does* matter — but the training pipeline then owns a
   popularity estimator with its own freshness SLO. Defer that work
   until the baseline is live.

### 2.7 Online serving sketch

Serving uses the **query tower only** plus the ANN index. The
candidate tower never runs online — it ran once at index-build time
and produced the vectors in the index.

```python
# serve.py (sketch)
query_tower = tf.saved_model.load("exports/v1/query_tower")
index       = ann_client.load("exports/v1/index")   # see exercise-03

def retrieve(user_features, k=100) -> list[int]:
    q = query_tower(user_features).numpy()          # [d]
    return index.search(q, k=k)                     # [k] item_ids
```

Two implications:

- **Freshness decomposes.** The query tower can be reloaded per model
  version; the ANN index is rebuilt on the item cadence (daily or
  hourly) with new item embeddings. The two cadences are independent
  as long as the embedding dim and distance metric agree.
- **New items need embeddings before they are retrievable.** The
  cold-item path is the item tower's content features (category,
  tags, popularity) — item-id embedding alone cannot generalise to
  unseen IDs. This is why the candidate tower has content features
  at all.

## 3. Validation steps

A reviewer / CI step can walk the deliverable with this sequence.

1. **Shapes agree.** `query_tower(sample_user_batch).shape[-1] ==
   candidate_tower(sample_item_batch).shape[-1] == EMB_DIM`. Assert
   this in a test; a silent dim mismatch is caught by the dot but a
   mismatched post-projection non-linearity is not.
2. **Normalisation sanity.** If the model uses cosine, assert
   `tf.norm(q, axis=-1) ≈ 1.0` on a batch. If it uses dot, assert the
   norms are *not* clamped to 1.
3. **Determinism.** Same user features in, same embedding out across
   two forward passes. Dropout layers must be in `training=False`
   mode at eval; this is a frequent silent bug.
4. **Recall@K on held-out interactions.** Build `FactorizedTopK` over
   the whole catalogue, score a held-out slice, and report
   Recall@{10, 50, 100}. On MovieLens-25M with the defaults above,
   the reference reaches Recall@100 around 0.25–0.35 — that range is
   dataset-specific, not a universal target.
5. **Popular-item sanity.** Query the top-100 for a fresh user with
   no history and the default profile. The returned items should be
   dominated by high-popularity items, not uniformly random IDs. If
   they look random, the item tower's popularity feature is not
   wired to the query tower's "cold" default and the model will
   have no cold-user behaviour at all.
6. **Export round-trip.** `tf.saved_model.load(export_dir)` and call
   the index on a batch of sample users; the returned IDs must match
   the ones the Python model returns to 1e-4 cosine.
7. **No training data in evaluation.** Assert that the evaluation
   user slice does not share positive (user, item) pairs with the
   training slice *for the same timestamp bucket*. This is the
   point-in-time invariant from mod-103.
8. **Index covers the full catalogue.** `len(index.identifiers) ==
   num_items`. A silently truncated candidate dataset (e.g., a
   `.take(10_000)` left in from a debug run) is the kind of bug the
   model will *not* refuse to train through.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Two towers defined with matching output dim | Single-tower or silent mismatch | Towers defined, final dim via side-effect | Both towers end on a linear dense of `EMB_DIM`; test asserts |
| `tfrs.tasks.Retrieval` with `FactorizedTopK` metric | Custom loss, no metric | Task used, metric evaluated post-hoc | Task used with metric wired at compile time; Recall@{10, 50, 100} logged |
| Sampled softmax with accidental-hits removed | Full softmax on catalogue | In-batch negatives, no de-dup | In-batch + `remove_accidental_hits=True`; log-Q correction discussed |
| Vocabularies fit on training partition only | Fit on full data | Scope unclear | Explicit split; mod-103 reference |
| Normalisation is consistent across towers | Mixed cosine/dot | One-sided | Both L2-normalised (or both not), temperature stated |
| Export: query tower + candidate tower + index | Only in-memory model | Saved weights, no servable | SavedModel for query, candidate, and `BruteForce`/`ScaNN` index |
| Eval: Recall@K on held-out slice with no leakage | None | Recall reported, leakage unknown | Recall@{10, 50, 100} with explicit split; PITR-safe |
| Design rationale on 3 non-obvious choices | None | One obvious choice | Embedding dim, temperature, negatives strategy defended |
| Cold-user / cold-item behaviour addressed | Not mentioned | Noted as TODO | Query & candidate towers both have content features; cold path tested |

A reference-quality submission scores **≥ 14/18** with no zero rows.

## 5. Common mistakes

- **Final non-linearity on one tower only.** A ReLU on the item side
  and a Dense on the user side will still train; losses go down.
  Recall is just quietly worse than the cosine-with-linear-head
  version. Keep the last layer linear on both.
- **Different embedding tables sharing the same vocab index 0.**
  If `user_id = 0` in one table and `item_id = 0` in the other both
  mean "padding", training is fine, but `index=0` is a real user
  somewhere else in the pipeline. Reserve a padding index explicitly.
- **Training on the full catalogue as "negatives" per step.** TFRS
  can do this via `tfrs.layers.factorized_top_k.BruteForce` as the
  loss, but on anything larger than MovieLens the per-step cost is
  enormous. The whole point of sampled softmax is to pay per-batch,
  not per-catalogue. The full softmax belongs in evaluation, not
  training.
- **Fit vocabularies on train+val+test.** The user and item
  vocabularies must be fit on the training partition only. Including
  val/test vocab leaks future information into the embedding table
  initialisation.
- **No cold-item path.** A pure `item_id` embedding cannot produce a
  vector for an item never seen in training. A new item will land at
  initialisation (effectively noise). The content features are what
  keep cold items in the index.
- **Mixing cosine and dot across training and serving.** If the model
  trains with L2-normalised vectors and the ANN index uses raw inner
  product with un-normalised queries, the top-K is wrong but not
  obviously so. State the metric in one place, use it in both.
- **Overfitting evaluation to the exact candidate set in
  `FactorizedTopK`.** `FactorizedTopK` must be built over the full
  catalogue — if the candidate dataset is accidentally restricted
  (e.g., only items seen in training), Recall@K is inflated and the
  model will not reproduce those numbers at serving.
- **Logging only the loss.** Loss trending down does not mean recall
  trending up (especially with sampled softmax, where the loss scale
  depends on batch size). Log `top_k_categorical_accuracy` every
  epoch.

## 6. References

- **TensorFlow Recommenders** — `tfrs.tasks.Retrieval`,
  `tfrs.metrics.FactorizedTopK`,
  `tfrs.layers.factorized_top_k.BruteForce` / `.ScaNN`.
  <https://www.tensorflow.org/recommenders>
- **TFRS retrieval tutorial** — end-to-end two-tower example on
  MovieLens.
  <https://www.tensorflow.org/recommenders/examples/basic_retrieval>
- **TFRS efficient serving tutorial** — the ScaNN layer and how to
  wrap towers into a SavedModel.
  <https://www.tensorflow.org/recommenders/examples/efficient_serving>
- **Yi, X. et al. "Sampling-Bias-Corrected Neural Modeling for Large
  Corpus Item Recommendations"** — RecSys 2019; the canonical
  reference for in-batch sampled softmax with log-Q correction.
  <https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/>
- **MovieLens-25M** — reproducible fixture for retrieval exercises.
  <https://grouplens.org/datasets/movielens/25m/>
- **OWASP Machine Learning Security Top 10** — threat vocabulary;
  ML02 (Data Poisoning) applies to the interaction log this model
  trains on. <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — the "ML Attack Staging — Poison Training Data"
  technique is the one to cite when discussing how adversarial
  clicks could corrupt the retrieval model. <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework** — Govern / Map / Measure /
  Manage; retrieval-stage drift monitoring belongs under *Measure*.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-101 [exercise-02 — Multi-Stage Architecture](../../mod-101-recsys-role-and-multi-stage-architecture/exercise-02-multi-stage-recsys-architecture-diagram-for-one-surface/SOLUTION.md) — where the retrieval stage sits in the funnel.
- Mod-103 [exercise-01 — Feature Hierarchy](../../mod-103-features-feature-stores-and-parity/exercise-01-feature-hierarchy-authoring-for-one-surface/SOLUTION.md) — the
  user / item / context features the towers consume.
- Mod-104 [exercise-02 — Negatives Strategy Ablation](../exercise-02-negatives-strategy-ablation-in-batch-vs-mixed-vs-popularity-corrected/SOLUTION.md) — measures the "no log-Q correction" assumption made here.
- Mod-104 [exercise-03 — ANN Recall-vs-Latency Sweep](../exercise-03-faiss-scann-hnsw-annoy-recall-latency-sweep/SOLUTION.md) — benchmarks the `BruteForce` baseline from this exercise against production ANN libraries.
