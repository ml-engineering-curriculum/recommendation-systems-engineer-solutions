# exercise-02 — TF-Ranking Neural vs GBDT Ablation — Reference Solution

## 1. Solution overview

The question this exercise answers is one the field has argued over
for a decade: **does a neural listwise ranker beat LambdaMART on
publicly available LTR corpora?** The honest answer, published and
reproduced across Qin et al. (2021) "Are Neural Rankers Still
Outperformed by Gradient Boosted Decision Trees?" and the TF-Ranking
authors' earlier work (Pasumarthi et al., CIKM 2019) is:
**on MSLR / Yahoo! LTR with only handcrafted dense features, GBDT is
still competitive or ahead** — but the gap narrows (and sometimes
flips) once you give the neural model richer architectures,
listwise losses (ApproxNDCG, softmax), or additional raw features
GBDT cannot consume cleanly.

The deliverable is a **head-to-head ablation** on a single dataset
with three runs:

1. **LambdaMART baseline** — reusing the LightGBM solution from
   [exercise-01](../exercise-01-lambdarank-and-lambdamart-with-lightgbm/SOLUTION.md).
2. **TF-Ranking neural** with a listwise loss — at minimum
   softmax cross-entropy (ListNet-style) or ApproxNDCG.
3. **Ablation table** varying one lever at a time: loss function
   (pointwise vs pairwise vs listwise), model capacity (shallow vs
   deep), feature preprocessing (raw vs log-transformed dense).

The writeup must include a **conclusion with a stated condition**:
"GBDT wins by ΔNDCG@10 of 0.0X on this fixture **because**…" or
"the neural ranker closes the gap when X and Y hold." A conclusion
with no condition is not a conclusion — it is just a number.

## 2. Implementation

### 2.1 Pipeline shape

```
         Same MSLR Fold1 train/vali/test splits for both models
                                 │
                 ┌───────────────┴───────────────┐
                 ▼                               ▼
┌──────────────────────────┐        ┌────────────────────────────────┐
│ LambdaMART (LightGBM)    │        │ TF-Ranking                     │
│  obj=lambdarank          │        │   loss ∈ {softmax, approxNDCG, │
│  truncation=10           │        │           pairwise_hinge,      │
│  (exercise-01 defaults)  │        │           pointwise_mse}       │
│                          │        │   DNN tower: [256,128,64,1]    │
│                          │        │   batch_size=128 queries       │
└─────────────┬────────────┘        └──────────────┬─────────────────┘
              ▼                                    ▼
      per-query NDCG@{1,3,5,10}            per-query NDCG@{1,3,5,10}
              │                                    │
              └──────────────────┬─────────────────┘
                                 ▼
                     Paired statistical test per query
                     (Wilcoxon signed-rank on per-query NDCG@10)
                     Ablation sweep over one axis at a time
```

### 2.2 Shared evaluation harness

The ablation is only meaningful if both models evaluate on the
**same queries** with the **same metric implementation**. Use the
`ndcg_at_k` helper from exercise-01 §2.5 for both — do not rely on
TF-Ranking's internal metric for the GBDT side and vice versa; the
implementations differ in how they treat ties, missing documents,
and padding.

```python
# eval_shared.py
import numpy as np
from scipy.stats import wilcoxon

def per_query_ndcg(scores, labels, group, k=10):
    """scores[i], labels[i] are flat; group tells how to split them."""
    out = []
    i = 0
    for g in group:
        s = scores[i:i+g]; y = labels[i:i+g]; i += g
        order = np.argsort(-s)[:k]
        rels = np.asarray(y)[order]
        gains = (2.0 ** rels) - 1.0
        disc = 1.0 / np.log2(np.arange(len(rels)) + 2)
        dcg = (gains * disc).sum()
        ideal = np.sort(y)[::-1][:k]
        idcg = (((2.0 ** ideal) - 1.0) *
                (1.0 / np.log2(np.arange(len(ideal)) + 2))).sum()
        out.append(dcg / idcg if idcg > 0 else 0.0)
    return np.array(out)

def paired_ndcg_test(a, b):
    """a, b: per-query NDCG arrays aligned by query index."""
    stat, p = wilcoxon(a - b)
    return {"mean_delta": float((a - b).mean()),
            "median_delta": float(np.median(a - b)),
            "wilcoxon_stat": float(stat),
            "wilcoxon_p": float(p),
            "n_queries": int(len(a))}
```

### 2.3 TF-Ranking neural model

```python
# tfr_model.py
import tensorflow as tf
import tensorflow_ranking as tfr

def make_tfr_model(feature_dim: int, hidden=(256, 128, 64), dropout=0.1):
    """Scoring function: per-document MLP that emits a scalar score.

    TF-Ranking wraps this into a listwise setup — the loss sees all
    documents of a query together, but the scorer is independent per
    doc. The listwise information is in the loss, not the model.
    """
    inp = tf.keras.Input(shape=(feature_dim,), dtype=tf.float32, name="x")
    h = inp
    for d in hidden:
        h = tf.keras.layers.Dense(d, activation="relu")(h)
        h = tf.keras.layers.Dropout(dropout)(h)
    out = tf.keras.layers.Dense(1)(h)
    return tf.keras.Model(inputs=inp, outputs=out)


def listwise_dataset_from_mslr(X, y, group, list_size=200,
                               truncate_by_relevance=False):
    """Pack rows into fixed-size lists per query, padding with sentinel.

    For queries longer than ``list_size``, truncate. The default
    ``truncate_by_relevance=False`` uses a label-independent truncation (keep
    the first ``list_size`` docs in served order) so this helper is **safe to
    reuse on validation and test** — label-sorted truncation on eval leaks
    ground-truth into the pool of competitors, inflates the neural model's
    reported NDCG, and misdirects early stopping (which tracks that same
    metric). Only set ``truncate_by_relevance=True`` on the **training**
    split, where labels are legitimately in-scope for building the training
    signal. Even on train, the recommended way to avoid any truncation is to
    size ``list_size >= max(group)``. For shorter queries, pad with zero
    features and a 0 mask so the loss ignores them.
    """
    import numpy as np
    xs, ys, masks = [], [], []
    i = 0
    for g in group:
        X_q = X[i:i+g]; y_q = y[i:i+g]; i += g
        if g > list_size:
            if truncate_by_relevance:
                order = np.argsort(-y_q)[:list_size]
            else:
                # Deterministic, label-independent truncation for eval.
                order = np.arange(list_size)
            X_q, y_q = X_q[order], y_q[order]
            m = np.ones(list_size, dtype=np.float32)
        else:
            pad = list_size - g
            X_q = np.vstack([X_q, np.zeros((pad, X.shape[1]), dtype=X.dtype)])
            y_q = np.concatenate([y_q, np.zeros(pad, dtype=y.dtype)])
            m = np.concatenate([np.ones(g, dtype=np.float32),
                                np.zeros(pad, dtype=np.float32)])
        xs.append(X_q); ys.append(y_q); masks.append(m)
    xs = np.stack(xs);     # [Q, L, F]
    ys = np.stack(ys);     # [Q, L]
    masks = np.stack(masks)  # [Q, L]
    return xs, ys, masks
```

```python
# train_tfr.py
import tensorflow as tf
import tensorflow_ranking as tfr
from tfr_model import make_tfr_model, listwise_dataset_from_mslr

# Training can opt into label-sorted truncation for queries longer than
# `list_size`: labels are in-scope for building the training signal, and
# keeping high-rel docs concentrates learning on positives.
X_tr, y_tr, m_tr = listwise_dataset_from_mslr(X_train, y_train, g_train,
                                              truncate_by_relevance=True)
# Validation: size the list to the longest validation query so no query is
# truncated at all. The GBDT baseline scores every validation document, so the
# neural ranker must do the same for the comparison — and for early stopping
# to track the same metric the final ablation reports. We also leave
# `truncate_by_relevance` at its default (False) as a safety net: if a user
# shrinks `eval_list_size`, the fallback is served-order truncation rather
# than label-leaking relevance-sorted truncation.
eval_list_size = int(max(g_vali))
X_va, y_va, m_va = listwise_dataset_from_mslr(X_vali, y_vali, g_vali,
                                              list_size=eval_list_size)

_, _, F = X_tr.shape
scorer = make_tfr_model(F)

def score_list(x):  # x: [B, L, F] — L is dynamic so train (L=list_size) and
                    # validation (L=eval_list_size) can share the same model.
    flat = tf.reshape(x, [-1, F])
    s = scorer(flat)
    return tf.reshape(s, [tf.shape(x)[0], tf.shape(x)[1]])

inputs = tf.keras.Input(shape=(None, F))
model = tf.keras.Model(inputs=inputs, outputs=score_list(inputs))

loss = tfr.keras.losses.SoftmaxLoss(name="listwise_softmax")
# alternatives to swap in for the ablation:
#   tfr.keras.losses.ApproxNDCGLoss()
#   tfr.keras.losses.PairwiseLogisticLoss()
#   tfr.keras.losses.MeanSquaredLoss()

metric_ndcg10 = tfr.keras.metrics.NDCGMetric(topn=10, name="ndcg@10")

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss=loss, metrics=[metric_ndcg10])
model.fit(x=X_tr, y=y_tr, sample_weight=m_tr,
          validation_data=(X_va, y_va, m_va),
          batch_size=128, epochs=50,
          callbacks=[tf.keras.callbacks.EarlyStopping(
              monitor="val_ndcg@10", mode="max", patience=5,
              restore_best_weights=True)])
```

### 2.4 The ablation grid

Run at least these **four** cells; one lever changes between each
adjacent pair.

| Row | Model            | Loss               | Dense preprocess | Hidden      |
|-----|------------------|--------------------|------------------|-------------|
| A   | LambdaMART GBDT  | lambdarank (NDCG@10) | log(1+x)       | n/a (trees) |
| B   | TF-Ranking DNN   | pointwise MSE      | log(1+x)         | 256-128-64  |
| C   | TF-Ranking DNN   | pairwise logistic  | log(1+x)         | 256-128-64  |
| D   | TF-Ranking DNN   | listwise softmax   | log(1+x)         | 256-128-64  |
| E   | TF-Ranking DNN   | ApproxNDCG         | log(1+x)         | 256-128-64  |

Optional extensions once the above are in the table:

| F | TF-Ranking DNN | listwise softmax | raw (no log) | 256-128-64 |
| G | TF-Ranking DNN | listwise softmax | log(1+x)     | 128-64     |
| H | TF-Ranking DNN | listwise softmax | log(1+x)     | 512-256-128-64 |

The point is not to test every cell; the point is to **change one
knob at a time** so that each row isolates one effect.

### 2.5 Expected shape of the result

The published Qin et al. (2021) finding — reproduced multiple times
on MSLR / Yahoo! — is that with handcrafted features only, GBDT
(LambdaMART) beats a plain DNN and matches or slightly exceeds
TF-Ranking's best listwise setup; neural rankers pull ahead on
MS MARCO-style corpora where features come from raw text and
embeddings. A reference run on MSLR-WEB10K Fold1 usually produces:

- **A (LambdaMART)** NDCG@10 in the ~0.48–0.50 band.
- **B (pointwise MSE)** well below A, often 0.42–0.44.
- **D (listwise softmax)** closes most of the gap: 0.46–0.48.
- **E (ApproxNDCG)** is competitive with D within noise.

*Report what you got, not what the above says.* Numbers vary with
feature preprocessing, early-stopping patience, and random seed.
The important deliverable is the **ablation table** and the
Wilcoxon paired test between the best DNN row and the GBDT row.

## 3. Validation steps

1. **Same splits for both models.** Hash the sorted qids of each
   split for both pipelines and assert equality. A silent shuffle
   under TF's `tf.data` can reorder queries without changing the
   count, which invalidates the paired test.
2. **Same NDCG implementation.** Compute NDCG@10 for the GBDT
   output with the shared helper in §2.2 and compare against
   LightGBM's `best_score["vali"]["ndcg@10"]`; the two should match
   to ≤ 1e-4. If not, there is a tie-breaking or gain-formula
   difference you should pin down before reporting.
3. **Mask correctness.** For the padded TF-Ranking lists, assert
   that `sum(mask) == group_size` for every query, and that
   padded positions have score ≠ NaN and do not appear in
   per-query NDCG (they are masked out before sorting).
4. **No empty gradients.** A loss that returns 0 for every query
   (e.g., ApproxNDCG with all-zero labels in a batch) silently
   stalls training. Log the fraction of batches with zero loss.
5. **Paired statistical test is actually paired.** Per-query NDCG
   arrays for A and D must have the same length and be aligned by
   qid in the same order. Keep a `qids_eval` array alongside and
   assert equality before running the Wilcoxon.
6. **Early stopping engaged.** `restore_best_weights=True` so the
   reported test number is from the best vali checkpoint, not the
   last epoch.
7. **Report variance across seeds.** At minimum, run each neural
   row at 3 seeds; the ~0.005 per-row seed variance on MSLR is
   large enough that a single-seed comparison is not trustworthy.
8. **Stated conclusion includes a condition.** "D beats A on this
   fixture by Δ ≥ ε because…" or "A beats D on this fixture; the
   gap closes when…". A bare delta without a condition fails the
   rubric.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Both pipelines evaluate on identical splits and queries | Different splits | Same count, qid order not verified | qid-hash equality asserted |
| Shared NDCG implementation | Each model uses its own | Only one metric cross-checked | Shared helper used for both; LightGBM/TFR internal metrics cross-check to ≤1e-4 |
| Ablation changes one lever at a time | Multiple levers change per row | Mostly isolated, one violation | Rows A–E each isolate one knob |
| Listwise loss included | Only pointwise or pairwise | Listwise softmax only | Both softmax and ApproxNDCG; or justified choice between them |
| Padding/mask handling | Broken (pad influences loss) | Correct, not asserted | Mask correctness asserted; padded positions never in NDCG |
| Variance quantified | Single seed | Two seeds | ≥3 seeds per row; std reported |
| Paired statistical test on per-query NDCG | Only mean compared | Mean + unpaired t-test | Wilcoxon signed-rank on aligned per-query NDCG with explicit qid alignment |
| Stated conclusion with condition | "X wins" with no why | Condition hinted | Explicit "X wins because Y" or "gap closes when Z" |
| Reproducibility | Seeds missing | Seeds set, config scattered | Config file + seeds + both run scripts logged |

A reference-quality submission scores **≥ 14/18** with no zero rows.

## 5. Common mistakes

- **Different splits between GBDT and DNN.** The single most common
  invalidator of this ablation. `tf.data.Dataset.shuffle(buffer)`
  reorders before training; if the eval set is derived separately
  per pipeline, the "paired" NDCG comparison is actually unpaired.
  Hash the qids and assert.
- **Mixing NDCG implementations.** TF-Ranking's `NDCGMetric` and
  the per-query helper in §2.2 differ on tie handling (TF-Ranking
  uses stable sort; a naïve argsort may not) and gain formula.
  Use one implementation for both or document the delta.
- **Padding contaminating the loss.** If you pad a list to length
  `L` with zero features and zero labels and the loss sums over
  all `L` positions, the padded zeros act as low-relevance
  negatives and depress training. Multiply by `mask` or use
  `sample_weight`.
- **Reporting a single-seed delta.** Neural rankers on MSLR have
  seed-to-seed NDCG@10 variance of ~0.005. A reported "neural beats
  GBDT by 0.003" with one seed is noise. Run 3+ seeds and report
  mean ± std, or do not claim the winner.
- **Comparing a shallow DNN to a tuned GBDT.** LambdaMART in
  LightGBM has defaults that work well out-of-the-box; a 2-layer
  DNN with default Adam does not. A fair ablation gives both the
  same tuning budget and labels the comparison "default-configs"
  explicitly otherwise.
- **Claiming "neural beats GBDT on LTR" without saying on which
  dataset.** The GBDT advantage shrinks on MS MARCO-style text
  features and vanishes on tasks with embedding features. Pin the
  claim to the fixture.
- **Using a listwise loss on a pointwise-labelled corpus and not
  telling the reader.** MSLR grades are per-document; listwise
  softmax collapses the list into a distribution. This is fine but
  worth stating — some readers will assume listwise means ranked
  lists of relative preferences.
- **Not reporting the GBDT run's details in the ablation.** The
  LambdaMART row depends on `lambdarank_truncation_level`,
  `label_gain`, and `num_leaves`. Reusing the exercise-01 config
  verbatim is fine, but say so explicitly; a reader cannot
  reproduce the comparison otherwise.

## 6. References

- **Qin, Z. et al. "Are Neural Rankers Still Outperformed by
  Gradient Boosted Decision Trees?"** ICLR 2021. The study this
  exercise is framed around.
  <https://openreview.net/forum?id=Ut1vF_q_vC>
- **Pasumarthi, R. K. et al. "TF-Ranking: Scalable TensorFlow
  Library for Learning-to-Rank."** CIKM 2019.
  <https://dl.acm.org/doi/10.1145/3292500.3330830>
- **TF-Ranking official documentation and tutorials.**
  <https://www.tensorflow.org/ranking>
- **Cao, Z. et al. "Learning to Rank: From Pairwise Approach to
  Listwise Approach" (ListNet).** ICML 2007. Softmax listwise
  loss.
  <https://dl.acm.org/doi/10.1145/1273496.1273513>
- **Qin, T., Liu, T.-Y., Li, H. "A General Approximation Framework
  for Direct Optimization of Information Retrieval Measures"
  (ApproxNDCG).** Information Retrieval Journal, 2010.
  <https://link.springer.com/article/10.1007/s10791-009-9124-x>
- **Microsoft Learning to Rank Datasets (MSLR-WEB10K / WEB30K).**
  <https://www.microsoft.com/en-us/research/project/mslr/>
- **OWASP Machine Learning Security Top 10** — ML02 Data
  Poisoning and ML05 Model Theft both apply: the ablation
  comparison can be gamed if attacker-crafted queries poison one
  split only.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — "Evade ML Model" is the relevant technique
  when discussing adversarial query construction against a
  deployed ranker.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework** — the Measure function
  frames the ablation: per-query distribution and paired
  statistical tests are the "measurement adequacy" the framework
  asks for before concluding a model is better.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-107 [exercise-01 — LambdaMART with LightGBM](../exercise-01-lambdarank-and-lambdamart-with-lightgbm/SOLUTION.md) — the GBDT baseline this exercise ablates against.
- Mod-110 [evaluation module](../../mod-110-evaluation-and-online-experimentation/README.md) — the offline vs online evaluation gap that an offline NDCG ablation like this does **not** close.
