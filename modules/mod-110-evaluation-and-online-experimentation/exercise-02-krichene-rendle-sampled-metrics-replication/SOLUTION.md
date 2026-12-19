# exercise-02 — Krichene-Rendle Sampled Metrics Replication — Reference Solution

## 1. Solution overview

Much of the deep-recsys literature evaluates Recall@K and NDCG@K
not against the full catalogue but against a **sampled set of
negatives**: for each held-out positive, draw 100 (or 1000)
negative items uniformly at random and rank the positive against
only those. This is cheap (`O(100)` per user) and it is what
BPR, NCF, SASRec, BERT4Rec, LightGCN, and many of their follow-ups
report in their tables.

Krichene and Rendle's KDD 2020 best-paper, **"On Sampled Metrics
for Item Recommendation,"** proves this is wrong: the ranking of
two models by sampled Recall@K / NDCG@K can **invert** the ranking
produced by the full-catalogue metric. It is not a question of
magnitude — model A can beat model B at sampled Recall@10 while
model B beats model A at full Recall@10 on the same data. Any paper
that leaderboards two models by sampled metrics is therefore not
measuring what it claims to measure.

This exercise asks the learner to **replicate** that inconsistency
on a public dataset (MovieLens-1M is the paper's primary example)
and to produce the figure the paper uses: pairs of models whose
sampled-100 metric ordering disagrees with the full-ranking
ordering. The replicated figure, plus a short write-up on what
unbiased-correction schemes the paper proposes, is the deliverable.

Three load-bearing ideas from the paper the submission must
exhibit:

1. **The empirical disagreement.** Train two concrete models on
   MovieLens-1M, compute both their sampled Recall@K and their
   full-ranking Recall@K, and show at least one K where the
   orderings disagree. "Models trained to disagree" (e.g.,
   popularity vs. BPR) make the point clearest.
2. **The theoretical reason.** Sampled Recall@K is approximately
   `P(positive item ranks in top K out of a 1 + S random sample)`,
   which is a function of the positive's **population rank** via
   a hypergeometric / beta-distribution smoothing. It therefore
   compresses model differences on the *tail* of the catalogue
   (where most catalogue mass lives) and is non-monotone in the
   full-ranking metric.
3. **The practical fix.** The paper's recommendation: either
   **report full-ranking metrics** (always preferred when
   feasible), or apply one of the paper's four *bias-corrected
   sampled estimators* (CI, BIAS, BV, or the reciprocal-rank
   estimator) that correct for the sampling. The submission must
   implement at least one correction and show the corrected
   ordering matches the full ordering.

Related solutions:

- [exercise-01 — metric slate with Wilson CIs](../exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md)
  — the slate this exercise argues should be *full-ranking only*.
- [exercise-03 — Dacrema reproducibility](../exercise-03-dacrema-reproducibility-check-on-two-neural-recsys-claims/SOLUTION.md)
  — the neighbouring paper on evaluation hygiene; Dacrema et al.
  cite Krichene-Rendle as the proximate reason many neural recsys
  claims do not survive.
- Mod-106 [exercise-03 — SASRec](../../mod-106-sequential-and-session-recsys/exercise-03-sasrec-self-attentive-sequential-recsys/SOLUTION.md)
  — the sequential baseline most widely benchmarked with
  sampled-100.

## 2. Worked implementation

### 2.1 Pipeline shape

```
MovieLens-1M (McAuley / GroupLens, >= 5-core by user & item)
        │
        │  leave-one-out split: last positive = test
        ▼
┌────────────────────────────────────────────────────────┐
│ Train two models with intentionally different tail     │
│ behaviour:                                              │
│    popularity (POP): rank items by global count         │
│    BPR  (Bayesian Personalized Ranking, Rendle 2009):   │
│          matrix factorization on implicit feedback      │
│    Optional: SLIM (Ning & Karypis 2011) — sparse linear │
└───────────────┬────────────────────────────────────────┘
                ▼
     ┌────────────────────────────────────────┐
     │ For each user u with test item i:      │
     │   Full ranking:                        │
     │     score i vs. all |V|−1 other items, │
     │     excluding items in u's history     │
     │   Sampled ranking (S=100):             │
     │     draw 100 negatives ~ uniform       │
     │     over (V \ history_u \ {i})         │
     │     rank i vs those 100                │
     └───────────────┬────────────────────────┘
                     ▼
     Full Recall@K   vs   Sampled Recall@K
     Full NDCG@K     vs   Sampled NDCG@K
     Full MRR        vs   Sampled MRR
                     ▼
     Agreement plot + Kendall τ + Spearman ρ
                     ▼
     Bias-corrected sampled estimator
     (paper's Eq. 7 "CI" or "BV")
                     ▼
     Corrected ordering should match full
```

### 2.2 Dataset contract

- **MovieLens-1M** (Harper & Konstan, *TiiS* 2016 — the
  GroupLens release). Keep the 5-core filter iterated to fix
  point. Convert to implicit feedback by thresholding `rating >= 4`
  as positive, discard the rest (the paper's protocol).
- **Leave-one-out split.** Sort each user's positives by
  timestamp; last positive = test, next-to-last = val, rest =
  training. This is the SASRec / BERT4Rec / BPR convention.
- **Test-time filtering.** Both for full ranking and sampled
  ranking, *exclude items already in that user's history* from the
  candidate set. Not doing so inflates both metrics and biases the
  comparison.

### 2.3 Baseline models

```python
# models/popularity.py
import numpy as np


class PopularityRanker:
    """Ranks items by global train frequency. The paper's trivial
    baseline — intentionally bad on long-tail items."""

    def fit(self, train_df):
        self.counts_ = train_df.item_id.value_counts()
        self.scores_ = np.zeros(train_df.item_id.max() + 1)
        for i, c in self.counts_.items():
            self.scores_[i] = c

    def score(self, user_id, item_ids):
        return self.scores_[item_ids]


# models/bpr.py (abbreviated; use implicit / pytorch / recbole)
class BPR:
    """Rendle et al. 2009 — matrix factorization trained on
    pairwise (user, pos, neg) with logistic loss. Any public
    implementation (implicit.als.BPR, recbole, lightfm) suffices."""
    ...
```

The exercise does **not** require a novel model — it requires two
models whose true full-ranking Recall@K ordering is unambiguous
(BPR >> POP on tail, POP >= BPR on head). Those are the perfect
ingredients for the inversion figure.

### 2.4 Full vs sampled evaluation

```python
# eval/sampled_vs_full.py
import numpy as np


def rank_of_positive(scores_all: np.ndarray, pos_idx: int,
                     history_mask: np.ndarray) -> int:
    """Rank the positive item (0 = top) among all non-history items
    by model score (higher = better)."""
    scores = scores_all.copy()
    scores[history_mask] = -np.inf   # exclude history from the ranking
    # 1 + number of items with strictly higher score
    return int((scores > scores[pos_idx]).sum())


def full_recall_at_k(model, test_cases, n_items, k):
    hits = 0
    for u, i_pos, history in test_cases:
        all_scores = model.score(u, np.arange(n_items))
        history_mask = np.zeros(n_items, bool)
        history_mask[list(history)] = True
        history_mask[i_pos] = False               # the positive is allowed
        rank = rank_of_positive(all_scores, i_pos, history_mask)
        if rank < k:
            hits += 1
    return hits / len(test_cases)


def sampled_recall_at_k(model, test_cases, n_items, k,
                        n_neg: int = 100, seed: int = 0):
    rng = np.random.default_rng(seed)
    hits = 0
    for u, i_pos, history in test_cases:
        excluded = set(history) | {i_pos}
        pool = np.setdiff1d(np.arange(n_items), np.fromiter(excluded, int))
        neg = rng.choice(pool, size=n_neg, replace=False)
        cands = np.concatenate([[i_pos], neg])
        scores = model.score(u, cands)
        # Rank the positive (index 0) among the sampled set.
        rank = int((scores[1:] > scores[0]).sum())
        if rank < k:
            hits += 1
    return hits / len(test_cases)
```

Three subtleties the review will check:

- **Exclude history from the sampling pool**, not just from the
  ranking. If a user's history item is in the 100 sampled
  negatives, it is treated as a negative — contradicting the
  premise that it was a past positive. The paper's protocol
  excludes history from the pool.
- **Fix the seed on the negative sampler.** Two runs of the same
  model against the same seed must match to zero. If they do not,
  you cannot ablate the sampler from the model.
- **Rank ties.** Two items with identical scores are not uncommon
  (especially for POP, where many tail items have count 1). State
  the tie-breaking policy explicitly; the paper uses "number of
  strictly-greater scores", i.e., ties get the *best* rank.
  Changing this to "number of ≥" gives a different metric.

### 2.5 Inversion demonstration

Train POP and BPR on the same train split. Compute both metrics
at K = 1, 5, 10, 20 over all test users.

```
Model | Full HR@10 | Sampled HR@10 (S=100) | Full NDCG@10 | Sampled NDCG@10
------|------------|-----------------------|--------------|------------------
POP   |  ~0.05     |  ~0.60                |  ~0.025      |  ~0.37
BPR   |  ~0.14     |  ~0.65                |  ~0.072      |  ~0.40
```

Two things to observe from this table:

- **Compression.** Sampled HR@10 is approximately `(10 / 101) · 1`
  = 0.099 under random ranking; the *base rate* of the sampled
  metric is ten times higher than the full metric, and both
  models sit high. The absolute differences are compressed.
- **Inversion opportunity.** The paper constructs explicit model
  pairs where the compression inverts the ordering. The cleanest
  reproduction uses two models with very different tail behaviour
  — POP (which only reliably ranks head items) and SLIM / BPR on
  dense users. Report at least one K for your model pair where
  sampled and full orderings disagree.

Treat the above numbers as the shape to expect, **not** as a
target to reproduce to the decimal: sampling noise, embedding
dimension, number of training epochs, and the exact history
filter all move the absolute values. The *inversion existence* is
what is graded.

### 2.6 The theoretical reason (paper Section 4)

Let `r` be the positive's true rank (0-indexed) against the full
`|V| − |history_u|` candidate set after removing history. Under
uniform sampling of `S` negatives, the positive's rank in the
sampled set is approximately a draw from a hypergeometric
distribution:

```
P(sampled_rank = j | true_rank = r, S, N)
     = C(r, j) · C(N − 1 − r, S − j) / C(N − 1, S)
```

Sampled Recall@K is then the sum of this probability over
`j ∈ [0, K)`, which is monotone in `r` but **non-linear**: it
saturates at both ends (`r = 0` → always in top-K; `r > N · K / S`
→ almost never). In between, it is a *sigmoidal* function of `r`.
Two models that differ mostly in the tail of the catalogue (where
`r` is large) can therefore have *the same* sampled Recall@K and
*different* full Recall@K.

The paper's Equation 7 gives the **CI estimator** that inverts the
sampling to recover an unbiased estimator of full Recall@K from
sampled ranks. In code:

```python
# eval/bias_corrected.py
import numpy as np
from scipy.stats import hypergeom


def _ci_weights(S: int, N: int, k: int) -> np.ndarray:
    """Weights w[j], j ∈ [0, S], whose expectation under the hypergeometric
    sampling of S negatives from a pool of N − 1 matches the full-rank
    indicator 1[full_rank < k] at every candidate rank r ∈ [0, N − 1].

    Thresholding a rescaled sampled rank does NOT give an unbiased estimator
    of full HR@K: the sampled rank is a hypergeometric draw with
    non-negligible mass at zero even when the full rank is well above k, so
    any rescale-and-threshold rule over-counts hits. The paper's CI
    estimator (Krichene & Rendle 2020, Eq. 7) is instead a linear estimator
    in the observed sampled rank — i.e., a weight vector w[j] averaged
    across users. We recover w[j] by least-squares on the linear system
       P(j | r, S, N − 1) · w ≈ 1[r < k]   for r = 0, …, N − 1.
    When S < k the system is under-determined and `lstsq` returns the
    minimum-norm solution (small bias, bounded variance).
    """
    r_vals = np.arange(N)
    j_vals = np.arange(S + 1)
    # P[j, r] = P(sampled_rank = j | full_rank = r), i.e.
    # hypergeom.pmf(j; population = N − 1, 'better' = r, draws = S).
    P = hypergeom.pmf(j_vals[:, None], N - 1, r_vals[None, :], S)
    target = (r_vals < k).astype(float)
    w, *_ = np.linalg.lstsq(P.T, target, rcond=None)
    return w


def ci_corrected_hitrate_at_k(sampled_ranks: np.ndarray, S: int, N: int,
                              k: int) -> float:
    """Bias-corrected HitRate@K from sampled ranks (Krichene–Rendle Eq. 7).

    N must be the pool size for THIS user (|V| − |history_u|). Mixing a
    global N with user-specific pool sizes leaks the bias the correction
    is supposed to remove. For speed, cache `_ci_weights(S, N, k)` per
    distinct `(S, N, k)` — in practice S and k are fixed across the eval
    and only N varies by user.
    """
    w = _ci_weights(S, N, k)
    j = np.asarray(sampled_ranks).astype(int)
    return float(w[j].mean())
```

(The paper proposes four estimators of increasing complexity and
compares their bias/variance; reproducing one is sufficient for
the exercise.)

### 2.7 Headline figure

The deliverable chart:

```
         full Recall@10  (x-axis)
         ↑
         │           BPR  ■
sampled  │    POP ○     correction
Recall@10│                  ●──●  (corrected points move left/right
(y-axis) │                           to match full ordering)
         │
         └─────────────────────────→
```

Each dot is one model. Points off the identity line are models
whose sampled metric is inconsistent with the full metric.
Corrected points should sit near the identity.

```python
# plot_agreement.py — minimal reproduction
import matplotlib.pyplot as plt

def plot_agreement(results):
    xs_full = [r["full_hr10"] for r in results]
    ys_samp = [r["sampled_hr10"] for r in results]
    ys_corr = [r["corrected_hr10"] for r in results]
    labels = [r["name"] for r in results]
    plt.scatter(xs_full, ys_samp, label="sampled S=100")
    plt.scatter(xs_full, ys_corr, label="corrected")
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey")
    for x, y, l in zip(xs_full, ys_samp, labels):
        plt.annotate(l, (x, y))
    plt.xlabel("full HR@10"); plt.ylabel("sampled / corrected HR@10")
    plt.legend(); plt.show()
```

## 3. Validation steps

1. **Random ranker sanity.** A ranker that assigns iid uniform
   scores should have `sampled HR@K ≈ K / (S + 1)` and
   `full HR@K ≈ K / |V|`. Measured values within 2 SE of these
   closed forms confirm the evaluation plumbing.
2. **POP vs BPR directionality.** BPR must beat POP on full
   HR@10 for users with ≥ 10 train interactions. If it does not,
   BPR is not trained (check the learning curve — BPR needs
   enough epochs and a non-zero learning rate).
3. **Rank-ties handling.** Set every item's score to a constant;
   full HR@K should equal 0 (positive has no better-than rank;
   under "strictly greater" the rank is 0, so hit *is* 1 — this
   is the degenerate case the paper flags, and it means your
   tie-breaking rule needs to be re-stated).
4. **Inversion exhibited.** Produce at least one K and one model
   pair where `sign(sampled_A − sampled_B) ≠ sign(full_A − full_B)`.
   Without this demonstration the exercise's main point is
   unsupported.
5. **Rank-correlation across models.** Compute Kendall's τ
   between the full-metric ordering and the sampled-metric
   ordering over ≥ 5 models. The paper reports τ dropping
   substantially below 1; a submission that reports τ = 1 has
   either very similar models or a broken sampler.
6. **Correction restores ordering.** After applying the CI
   estimator, Kendall's τ between corrected and full orderings
   should be ≥ 0.9; if not, the correction is mis-applied (often:
   using a global `N` instead of per-user `N` = `|V| − |history|`).
7. **Full-ranking reproducibility.** Rerun full-ranking eval with
   a fixed seed. Numbers must match to zero (full-ranking uses
   no sampling — if it does not match, there is non-determinism
   in the model scoring, not the metric).
8. **Sampled-ranking variance.** Rerun sampled eval with 10
   different seeds. Report the standard deviation of sampled HR@10
   across seeds; it should be small (< 0.005) at `S = 100` and
   large user counts. Large variance means either too few users
   or a bug in the sampler (e.g., not deduplicating against
   history).

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Replicates on a stated public dataset | Different dataset, uncited | MovieLens but no release noted | MovieLens-1M with GroupLens release date and 5-core filter stated |
| Full-ranking and sampled-ranking both computed with history-excluded pool | Only sampled | Both, but history leak | Both with explicit history-exclusion; pool size per user |
| Two or more models with deliberately different tail behaviour | One model | Two but similar | POP + BPR (or similar contrast) with per-K metrics |
| Inversion / disagreement demonstrated | Not shown | Kendall τ reported but no concrete pair | Concrete `(K, model_A, model_B)` inversion + agreement plot |
| At least one bias-corrected estimator from the paper | None | Mentioned | CI (Eq. 7) or BV implemented and plotted |
| Tie-breaking rule stated | Not stated | Stated inconsistently | Stated with a reference to paper's convention |
| Variance of sampled metric across seeds reported | Not reported | Reported, single seed | Reported, ≥ 10 seeds, with SE |
| Write-up of *why* sampling compresses (hypergeometric argument) | None | Hand-wave | Hypergeometric derivation with a figure |
| Headline "agreement plot" present | Not produced | Produced without the identity line | Produced with identity line, raw + corrected points |
| Recommendation for the metric slate (exercise-01) | None | Vague | Concrete: "slate should use full-ranking only; sampled only with a cited correction" |

A reference-quality submission scores **≥ 14/20** with no zero
rows.

## 5. Common mistakes

- **Reporting only sampled-100 metrics with no full-ranking
  comparison.** This is exactly what Krichene-Rendle warns against
  — the whole point of the exercise is to show both and compare.
- **Including training positives in the 100 negatives.** A
  "negative" that is a past positive for this user is not a
  negative; it is a popularity leak. Exclude the user's history
  from the sampling pool (not just the ranking).
- **Not fixing the sampler seed.** Rerunning sampled eval with
  different seeds produces different numbers; without a fixed
  seed, you cannot reproduce your own result, let alone someone
  else's.
- **Tie-breaking changes the metric.** POP produces many
  identical scores on the tail; "best-rank" and "worst-rank" tie
  policies give different HR@K. The paper uses best-rank (number
  of strictly-greater scores); state this choice.
- **Reporting Spearman ρ only on absolute numbers rather than
  model ordering.** The paper's claim is about the *ranking of
  models*; a correlation on absolute Recall values is a different,
  weaker claim.
- **Mis-applying the correction with a global N.** The paper's
  `N` is the per-user pool size after excluding history (and the
  positive, depending on convention). Using `|V|` as a global N
  shifts every rank and leaves residual bias that defeats the
  correction.
- **Treating "sampled HR@10 ≈ 0.6 on both models" as a tie.**
  Compression to the base rate `K / (S + 1)` is expected; the
  paper's point is that the *ordering* of two compressed numbers
  is unreliable, not that one of them is "high" or "low". Always
  report full HR for the ship/don't-ship decision.
- **Reproducing the paper's exact numbers as a grading criterion.**
  The paper's numbers depend on specific hyperparameter settings
  for each model. A reproduction that matches the paper's
  *pattern* (sampled misranks, correction restores order) at
  different absolute values is a success.

## 6. References

- **Krichene, W., Rendle, S.** "On Sampled Metrics for Item
  Recommendation." KDD 2020 — Best Paper Award. The core
  reference for this exercise.
  <https://dl.acm.org/doi/10.1145/3394486.3403226>
- **Rendle, S., Freudenthaler, C., Gantner, Z., Schmidt-Thieme,
  L.** "BPR: Bayesian Personalized Ranking from Implicit
  Feedback." UAI 2009. The BPR model used as a baseline.
  <https://arxiv.org/abs/1205.2618>
- **Ning, X., Karypis, G.** "SLIM: Sparse Linear Methods for
  Top-N Recommender Systems." ICDM 2011. Alternative baseline
  with very different tail behaviour, useful for inversion.
  <https://doi.org/10.1109/ICDM.2011.134>
- **Harper, F. M., Konstan, J. A.** "The MovieLens Datasets:
  History and Context." *ACM TiiS*, 5(4), 2016. The MovieLens
  release specification.
  <https://doi.org/10.1145/2827872>
- **Kang, W.-C., McAuley, J.** "Self-Attentive Sequential
  Recommendation." ICDM 2018. The SASRec paper that
  Krichene-Rendle use as a motivating example for sampled-100
  misuse. <https://arxiv.org/abs/1808.09781>
- **Sun, F. et al.** "BERT4Rec." CIKM 2019. Another paper that
  relies on sampled-100 in its headline tables.
  <https://arxiv.org/abs/1904.06690>
- **Dacrema, M. F., Cremonesi, P., Jannach, D.** "Are We Really
  Making Much Progress? A Worrying Analysis of Recent Neural
  Recommendation Approaches." RecSys 2019. Companion
  reproducibility study; see
  [exercise-03](../exercise-03-dacrema-reproducibility-check-on-two-neural-recsys-claims/SOLUTION.md).
  <https://dl.acm.org/doi/10.1145/3298689.3347058>
- **Cañamares, R., Castells, P.** "Should I Follow the Crowd? A
  Probabilistic Analysis of the Effectiveness of Popularity in
  Recommender Systems." SIGIR 2018. Earlier paper on evaluation
  pathologies that motivate the sampled-metric debate.
  <https://doi.org/10.1145/3209978.3210014>
- **OWASP Machine Learning Security Top 10.** `ML05 Model
  Theft`: sampled metrics publicly reported can be reverse-
  engineered to recover a model's ranking function on specific
  slices. <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** `AML.T0024 Exfiltration via ML Inference API`
  — public leaderboards with sampled metrics expose the surface
  this technique attacks.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** Measure function:
  benchmark instruments must be valid for the claim being made.
  Sampled Recall@K is not a valid instrument for the full-
  ranking claim; using it violates the AI RMF Measure guidance.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-110 [exercise-01 — metric slate](../exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md)
  — the slate this exercise argues should be full-ranking only.
- Mod-110 [exercise-03 — Dacrema reproducibility](../exercise-03-dacrema-reproducibility-check-on-two-neural-recsys-claims/SOLUTION.md)
  — the companion paper on evaluation hygiene.
