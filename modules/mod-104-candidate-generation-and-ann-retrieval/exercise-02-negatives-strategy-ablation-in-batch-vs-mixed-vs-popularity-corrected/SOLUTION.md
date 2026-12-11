# exercise-02 — Negatives Strategy Ablation (In-Batch vs Mixed vs Popularity-Corrected vs Hard) — Reference Solution

## 1. Solution overview

Retrieval models learn from positives and negatives. In two-tower
retrieval the positives are known (observed interactions); the
**negatives are a modelling choice**, and that choice moves Recall@K,
tail coverage, and popularity bias more than most people expect.

This exercise asks the learner to train the same two-tower model
from [exercise-01](../exercise-01-two-tower-retrieval-with-tfrs-and-sampled-softmax/SOLUTION.md)
under **four interchangeable negatives strategies** and compare
them on a held-out slice:

1. **In-batch** (baseline). Every other positive in the mini-batch
   is a negative for the current (user, item) pair.
2. **Mixed** (in-batch + uniform random). A fixed number of
   catalogue IDs are sampled uniformly and added as extra negatives.
3. **Popularity-corrected** (in-batch + log-Q correction). In-batch
   negatives are kept, but logits are shifted by `-log q(i)` where
   `q(i)` is the item's unigram sampling probability — the
   correction from Yi et al. (RecSys 2019).
4. **Hard negatives** (in-batch + mined). A small number of negatives
   per positive are drawn from the *current model's* top-K retrieved
   non-positives — items the model is most confused about.

A reference-quality submission produces:

1. A single training entry-point that takes `--negatives
   {inbatch,mixed,popcorr,hard}` and otherwise keeps all
   hyperparameters identical.
2. An evaluation harness that reports a fixed metric panel per
   configuration (Recall@10/50/100, NDCG@10, mean item popularity
   at rank-1, tail Recall@100).
3. A results table with 3-seed averages and standard deviations.
4. A **decision rationale** explaining which strategy the learner
   would ship for their stated surface, and why.

The experiment is not "which number is biggest" — it is an **ablation
that forces an explicit tradeoff decision** across metric axes.

## 2. Implementation

### 2.1 Strategy taxonomy

```
┌─────────────┬────────────────────┬────────────────────┬──────────────────┐
│ Strategy    │ Where negatives    │ Cost per step      │ Popularity bias  │
│             │ come from          │                    │ direction        │
├─────────────┼────────────────────┼────────────────────┼──────────────────┤
│ in-batch    │ other positives in │ ~0 (free)          │ over-penalises   │
│             │ the mini-batch     │                    │ popular items    │
│ mixed       │ in-batch + K       │ K extra            │ reduced vs pure  │
│             │ uniform catalogue  │ embedding lookups  │ in-batch         │
│ popcorr     │ in-batch, logits   │ ~0 (one subtract)  │ corrected toward │
│             │ shifted by -log Q  │                    │ unigram          │
│ hard        │ in-batch + top-K   │ ANN lookup per     │ model-dependent, │
│             │ from current model │ batch              │ sharpens tail    │
└─────────────┴────────────────────┴────────────────────┴──────────────────┘
```

The four strategies form a spectrum between **cheap and uniform**
(in-batch) and **expensive and sharp** (hard). Mixed and popcorr sit
in the middle; they are the production defaults at most of the
teams that have written about this publicly.

### 2.2 Shared code path

Keep the two towers, optimiser, batch size, and schedule identical.
Only the loss function changes.

```python
# negatives.py
import tensorflow as tf
import tensorflow_recommenders as tfrs

def make_task(strategy: str,
              candidate_tower,
              candidates_ds,
              item_prob_fn=None,       # callable item_id -> q(i), for popcorr
              hard_sampler=None,       # callable (q_vec) -> item_ids, for hard
              num_random: int = 0,     # extra uniform for 'mixed'
              temperature: float = 0.1):
    base = tfrs.tasks.Retrieval(
        metrics=tfrs.metrics.FactorizedTopK(
            candidates=candidates_ds.batch(2048).map(candidate_tower),
            ks=[10, 50, 100]),
        temperature=temperature,
        remove_accidental_hits=True)

    def compute(q, v_pos, features):
        if strategy == "inbatch":
            return base(q, v_pos)
        if strategy == "mixed":
            rand_ids = tf.random.uniform(
                [tf.shape(q)[0], num_random],
                minval=1, maxval=cfg.item_vocab.size,
                dtype=tf.int64)
            v_rand = candidate_tower({"item_id": rand_ids, ...})
            return base(q, v_pos, candidate_ids=None,
                        candidate_embeddings=v_rand)   # extra negatives arg
        if strategy == "popcorr":
            return base(q, v_pos,
                        candidate_sampling_probability=item_prob_fn(features["item_id"]))
        if strategy == "hard":
            hard_ids = hard_sampler(q)
            v_hard = candidate_tower({"item_id": hard_ids, ...})
            # Concatenate v_pos with v_hard along the batch axis so hard
            # negatives are treated as "other positives" in the softmax.
            return base(q, tf.concat([v_pos, v_hard], axis=0))
    return compute
```

A real implementation adapts the TFRS API — `tfrs.tasks.Retrieval`
accepts optional `candidate_sampling_probability` and additional
negative embeddings via the `tfrs` task's protected members; a
subclass is cleaner than monkey-patching. The important point is
the **four strategies share a single training script**, so Recall
differences are attributable to the strategy and not to a
hyperparameter drift between runs.

### 2.3 Strategy details

#### In-batch (baseline)

Nothing to configure. Every other positive in the batch is a
negative. Loss gets cheaper as batch size grows (more "free"
negatives per step). The known failure mode is that in-batch
negatives are drawn from the empirical click distribution, so
popular items appear as negatives more than their true unigram
rate — the softmax pushes them down disproportionately.

#### Mixed: in-batch + K uniform catalogue samples

Simple to add; roughly `K / batch_size` extra per-step cost
(embedding lookups dominate). Uniform negatives counteract the
"popular items appear everywhere" bias by giving the softmax more
tail items to discriminate against. `K = batch_size / 4` is a
defensible starting point; the ablation measures whether more
helps.

#### Popularity-corrected: in-batch + log-Q correction

Compute `q(i) = count(i) / Σ_j count(j)` on the training partition.
TFRS's `candidate_sampling_probability` argument expects `q(i)`
and subtracts `log q(i)` from the logits of each in-batch candidate
before softmax. This is the correction from Yi et al. 2019.

Two things to watch:

- `q(i)` must be computed **on the training partition only**. Using
  the full dataset leaks popularity signal from the eval set.
- `q(i)` must be updated when the item catalogue grows — a stale
  `q(i)` undercorrects for the newest items. The reference uses a
  nightly rebuild on the same cadence as the training-data roll.

#### Hard negatives

Three mining strategies, in increasing cost:

1. **Precomputed hard negatives.** Once per epoch, run the current
   candidate tower over the whole catalogue, and for each training
   user compute the top-K non-positive items. Store these alongside
   the training data. Per-step cost at training time is `~0`; the
   per-epoch mining is a full pass over the catalogue.
2. **In-batch hard negatives.** Within a batch, score the user
   against all items in the batch and pick the top-K highest-scoring
   non-positives. Nearly free, but limited to the batch's item set.
3. **ANN-mined hard negatives.** Keep a periodically-rebuilt ANN
   index over candidate embeddings. For each training user, query
   the index for top-K and filter out the positive. Per-step cost
   is one ANN lookup per example; index rebuild cadence trades off
   negative freshness against GPU idle time.

The reference recommends (1) as the starting point: the cost
discipline is similar to a second epoch, the quality improvement
over in-batch is measurable, and it keeps the training loop simple.

### 2.4 Experiment protocol

```
for strategy in [inbatch, mixed, popcorr, hard]:
    for seed in [1, 2, 3]:
        train(strategy=strategy, seed=seed, epochs=cfg.epochs,
              batch_size=cfg.batch_size, learning_rate=cfg.lr)
        eval_metrics = evaluate(model, holdout_ds, k_values=[10, 50, 100])
        log_to(results, strategy, seed, eval_metrics)
report = aggregate(results)   # mean ± std per (strategy, metric)
```

Three invariants the harness enforces:

- **Same batch size.** Recall differences across strategies are
  conflated with "effective number of negatives" if batch size is
  tuned per strategy. Fix batch size; report hard negatives as
  additive, not substitutional.
- **Same compute budget per epoch.** Hard negatives with ANN mining
  can double step time; either run the same wall-clock budget and
  report "best Recall@K in budget", or run the same number of
  epochs and report both wall-clock and Recall@K.
- **Same eval split.** The held-out slice is partitioned once at
  the start of the ablation and reused for every configuration.

### 2.5 Metric panel

The learner is explicitly graded on **not reporting a single
number**. The panel is:

| Metric | Why it's in the panel |
|---|---|
| Recall@10 | Head of the retrieval funnel; close to the top-K the ranker consumes. |
| Recall@50 | Mid-funnel; typical retrieval cutoff before the ranker reranks. |
| Recall@100 | Tail-ish recall; where popularity bias usually shows up. |
| NDCG@10 | Position-sensitive; penalises putting the right item at rank 9. |
| Mean item popularity at rank 1 | Popularity bias indicator; higher = more head-item-biased. |
| Tail Recall@100 (items in bottom 80 % popularity) | Where cold-corpus coverage shows up. |

The ablation's job is to make the **tradeoff** explicit: pure
in-batch usually wins Recall@10 with the most popularity bias;
popcorr usually wins tail Recall@100 with slightly lower Recall@10;
hard usually wins NDCG@10 with the highest per-step cost.

### 2.6 Expected qualitative picture

A reference-quality writeup does not claim a specific Recall@K
number — those are dataset-, split-, and seed-dependent. It does
state the **expected direction** of the effects and then checks
them against the measured table:

- **In-batch vs popcorr:** popcorr reduces mean item popularity at
  rank 1 and increases tail Recall@100; Recall@10 is within noise.
  If popcorr looks much worse than in-batch on Recall@10, suspect a
  stale or wrong `q(i)` (see §2.3).
- **In-batch vs mixed:** mixed has similar Recall@10 and modestly
  better tail Recall@100 at ~`K/batch_size` × higher per-step cost.
  Diminishing returns past `K ≈ batch_size / 4` in most reports.
- **In-batch vs hard:** hard sharpens NDCG@10 (the model stops
  confusing close non-positives with positives) at ~2× per-epoch
  cost for precomputed, and more for ANN-mined. On small datasets,
  hard can *overfit* — watch for NDCG@10 up and Recall@50 flat or
  down.

The learner's job is to report the actual numbers from their own
run and *then* name which direction the data goes.

## 3. Validation steps

A reviewer / CI step can walk the ablation with this sequence.

1. **Hyperparameter drift check.** Diff the four training configs
   against each other. The only field that differs should be
   `negatives`. Batch size, learning rate, optimiser, schedule, and
   seed set must be shared.
2. **`q(i)` fit scope.** For popcorr, assert the training-partition
   derivation of `q(i)` (file timestamp / git hash) is not mixed with
   the eval partition. A `q(i)` computed on the union is a leak.
3. **Hard-negative freshness.** If using precomputed hard negatives,
   log the mining epoch and assert it is `≤ current_epoch - 1`. Hard
   negatives from the *same* epoch as the current step are the
   degenerate case (the model is both student and teacher).
4. **Metric panel is reported for all four strategies.** No cherry
   picking a single metric; the reviewer should see Recall@{10, 50,
   100}, NDCG@10, popularity@1, and tail Recall@100 per strategy.
5. **Seed variance is reported.** Mean and standard deviation across
   `≥ 3` seeds. A single-seed win is not a win.
6. **Wall-clock and samples-per-second logged per strategy.** Mixed
   and hard are *not free*; the writeup names their cost.
7. **Decision statement at the bottom.** The author picks one
   strategy for their stated surface and defends the choice in
   3–5 sentences citing the panel above. "Depends" without a
   decision rule is not a submission.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Four strategies share a single training script | Separate scripts, drift | Shared but with per-strategy overrides | Single script, one flag, no drift |
| `q(i)` fit on training partition only | Full-data fit | Partition stated, not asserted | Partition asserted in tests; refresh cadence documented |
| Hard-negative mining cadence stated | Unstated | Cadence stated | Cadence stated with freshness invariant tested |
| Metric panel spans head and tail | Only Recall@10 | Recall@K | Recall@{10,50,100}, NDCG@10, popularity@1, tail Recall@100 |
| Seed variance reported | 1 seed | 2 seeds | ≥ 3 seeds; mean ± std |
| Per-strategy wall-clock logged | None | Per-run only | Per-strategy with samples-per-second |
| Design rationale and ship decision | Unstated | Picked, no defence | Picked with defence citing the panel |
| Cold-corpus / tail behaviour acknowledged | Not addressed | Mentioned | Tail Recall@100 reported; discussion of popularity bias |

A reference-quality submission scores **≥ 12/16** with no zero rows.

## 5. Common mistakes

- **Comparing strategies with different batch sizes.** "In-batch
  won" because its batch was 2 k; "hard won" because its batch was
  32 k. Fix batch size.
- **Fitting `q(i)` on the full dataset.** Leaks popularity signal
  from the eval slice into the correction; popcorr then *looks*
  better than it would in production.
- **Using the current step's model to mine hard negatives.** The
  model becomes its own teacher and training collapses to a
  degenerate local optimum. Mine from a *previous* checkpoint —
  one epoch old is enough.
- **Reporting Recall@10 only.** Masks the popularity-bias tradeoff
  that is the whole point of the ablation. Tail Recall@100 and
  popularity@1 are what distinguish the strategies.
- **No seed variance.** Any Recall@K gap under ~0.5 pp is noise on
  a single seed. Report ≥ 3 seeds and the std.
- **Infinite hard-negative mining without a cost column.** If hard
  negatives need an ANN rebuild per epoch, the pipeline is not free
  and the writeup must name it. The ablation is about *tradeoffs*,
  not about "which is strictly best".
- **Treating "mixed" as magic.** `K` extra uniform negatives per
  example matters less as batch size grows (the in-batch set already
  looks uniform-ish). On small batches `K ≈ batch_size / 4` helps;
  on 32 k batches it is near noise.
- **No ship decision.** The whole exercise is to force the author to
  pick one for *their* surface and defend it. "Further work" is the
  wrong closing line.

## 6. References

- **Yi, X. et al. "Sampling-Bias-Corrected Neural Modeling for Large
  Corpus Item Recommendations"** — RecSys 2019; the paper that
  defines the log-Q correction used by the popcorr arm.
  <https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/>
- **TFRS retrieval docs** — `tfrs.tasks.Retrieval`'s
  `candidate_sampling_probability` and
  `remove_accidental_hits` arguments.
  <https://www.tensorflow.org/recommenders/api_docs/python/tfrs/tasks/Retrieval>
- **OWASP Machine Learning Security Top 10 — ML02 Data Poisoning
  Attack** — the item popularity signal `q(i)` is derived from an
  event log; adversarial impressions can bias the correction. The
  threat vocabulary belongs in the writeup's security section.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS — ML Attack Staging** — the analogous tactic for
  training-data manipulation against two-tower retrieval.
  <https://atlas.mitre.org/>
- **NIST AI RMF — Measure function** — the per-strategy metric
  panel operationalises *Measure*: coverage, bias, and uncertainty
  reported together rather than one optimised number.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-104 [exercise-01 — Two-Tower Retrieval](../exercise-01-two-tower-retrieval-with-tfrs-and-sampled-softmax/SOLUTION.md) — the baseline this ablation varies.
- Mod-104 [exercise-03 — ANN Sweep](../exercise-03-faiss-scann-hnsw-annoy-recall-latency-sweep/SOLUTION.md) — if the chosen ablation involves ANN-mined hard negatives, the index parameters there are the same ones mined-negative pipelines pay for.
