# exercise-01 — Offline Metric Slate Authoring with Wilson CIs — Reference Solution

## 1. Solution overview

The deliverable is a **metric slate**: the fixed set of offline
numbers a recsys team reports on every model change, each attached
to a confidence interval and a stated interpretation rule. A single
headline number (Recall@10, NDCG@10) has no uncertainty attached
and reads the same whether it came from 100 users or a million. A
slate frames each run as a *measurement*, not a score — a
comparison between models is a comparison of intervals, not of
means.

Three structural choices define the slate:

1. **Which metrics.** Retrieval-stage, ranking-stage, and
   consumption/business-adjacent metrics (coverage, novelty, ILD)
   each tell a different story; a model that improves Recall@K
   while collapsing catalogue coverage is usually not shipping.
2. **Which denominators.** Recall@K and HitRate@K look identical
   on leave-one-out; they diverge when a user has multiple held-
   out items or when the test set is sparser than the training
   set. The exercise asks for both, with the choice explicit.
3. **Which confidence interval.** Reporting a plain
   `mean ± 1.96 · sd/√n` normal CI on a {0,1}-valued metric at low
   positive rate is wrong — it can emit intervals that cross zero
   or one. The **Wilson score interval** (Wilson, *JASA* 1927) is
   the standard replacement and is the default in epidemiology
   and clinical-trials packages; it holds at small `n` and at
   extreme `p`.

A reference-quality submission produces:

1. A **metric definition table** that specifies, for each metric,
   its formula, its denominator, its binary/continuous status,
   and its CI method.
2. A **working script** that computes each metric with a
   per-user bootstrap CI *and* a Wilson CI (on the binary
   metrics) on a worked example (MovieLens-1M leave-one-out or an
   equivalent public dataset).
3. A **comparison template**: given two models' slates, the
   decision rule for "ship / do not ship / inconclusive" written
   in terms of CI overlap, not point-estimate deltas.

Related solutions:

- [exercise-02 — Krichene-Rendle sampled metrics](../exercise-02-krichene-rendle-sampled-metrics-replication/SOLUTION.md)
  — why sampled-100 Recall@K that this exercise forbids is
  inconsistent with full-ranking evaluation.
- [exercise-04 — A/B Power / MDE / SRM](../exercise-04-a-b-power-mde-and-srm-exercise/SOLUTION.md)
  — the online analogue: CIs and power on business metrics.
- Mod-107 [exercise-01 — LambdaRank/LambdaMART](../../mod-107-learning-to-rank-and-counterfactual-eval/exercise-01-lambdarank-and-lambdamart-with-lightgbm/SOLUTION.md)
  — the ranking-stage model whose NDCG numbers this slate scores.

## 2. Worked implementation

### 2.1 Metric definition table

The slate is split into **retrieval**, **ranking**, and
**catalogue/consumption** sections. Every metric lists its support
set (per-user vs per-impression), its binary/continuous status,
and its CI method.

| Metric | Formula (per user u) | Agg. | Binary? | CI |
|---|---|---|---|---|
| HitRate@K | 1 if any held-out item is in top-K, else 0 | mean over users | yes | Wilson |
| Recall@K | `\|held_out_u ∩ top_K_u\| / \|held_out_u\|` | mean over users | no (fractional) | bootstrap over users |
| Precision@K | `\|held_out_u ∩ top_K_u\| / K` | mean over users | no | bootstrap |
| MRR@K | `1/rank_first_hit` if hit in top-K else 0 | mean over users | no (continuous on [0,1]) | bootstrap |
| NDCG@K | `DCG@K / IDCG@K` with binary or graded relevance | mean over users | no | bootstrap |
| MAP@K | mean of precision at each hit position | mean over users | no | bootstrap |
| Catalogue coverage @ K | distinct items ever shown / \|V\| | corpus-level | no | binomial CI on distinct count |
| Intra-list diversity (ILD) | `1 − mean cos(e_i, e_j)` over slate pairs | mean over slates | no | bootstrap |
| Serendipity@K | hits on items outside user's historical categories / K | mean over users | no | bootstrap |
| Gini on item-impression share | `Gini({impr_count_i})` | corpus-level | no | jackknife |

Two choices this table makes that the write-up must defend:

- **HitRate@K is the binary metric; Recall@K is not.** On
  leave-one-out with exactly one held-out item per user, Recall@K
  ∈ {0, 1} and the two coincide — Wilson applies to both. On
  leave-last-N (multi-item held-out), Recall@K is a ratio in [0, 1]
  and a Wilson interval on the per-user mean is **misapplied**
  because the per-user value is not a Bernoulli trial. Use a
  bootstrap over users instead.
- **Catalogue coverage and Gini are corpus-level**, not per-user.
  Bootstrapping users is not the right resampling unit for them;
  either report a point estimate with no CI or jackknife by
  leaving out one item at a time (Efron 1982).

### 2.2 Wilson score interval

For a binary metric with `k` successes in `n` trials, the Wilson
score interval at level `1 − α` is:

```
                 1              z²         z          k(n − k)      z²
p̂_wilson =  ─────────── ·  ( p̂ + ── ± ─────── · √ ─────────  +  ─── )
            1 + z²/n            2n     √(n)            n           4n

where p̂ = k / n and z = Φ⁻¹(1 − α/2)  (≈ 1.96 for 95 %)
```

Unlike the normal approximation `p̂ ± z · √(p̂(1 − p̂)/n)`:

- Wilson never emits intervals that cross 0 or 1.
- Wilson is exact-ish at small `n` (Agresti & Coull, 1998 show
  coverage ≥ nominal across `p ∈ (0, 1)` for `n ≥ 10`).
- Wilson is the recommended default in the Agresti & Coull
  "Approximate is Better than 'Exact' for Interval Estimation of
  Binomial Proportions" paper, which the American Statistician
  cites as the definitive CI treatment for this problem.

```python
# metrics/ci.py
import numpy as np
from scipy.stats import norm


def wilson_interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials.

    Returns (lo, hi). Degenerate n=0 returns (0, 1) — undefined;
    callers should guard against reporting that as a confidence
    interval (it isn't one).
    """
    if n == 0:
        return (0.0, 1.0)
    z = norm.ppf(1 - alpha / 2)
    p_hat = k / n
    denom = 1 + z**2 / n
    center = (p_hat + z**2 / (2 * n)) / denom
    half = (z / denom) * np.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2))
    return (max(0.0, center - half), min(1.0, center + half))


def bootstrap_mean_ci(x: np.ndarray, alpha: float = 0.05,
                      n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Per-user bootstrap CI on the mean of a non-binary metric.
    The resampling unit is one entry of x; x should be one value per user.
    """
    rng = np.random.default_rng(seed)
    n = len(x)
    if n == 0:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, n, size=(n_boot, n))
    means = x[idx].mean(axis=1)
    return (
        float(np.quantile(means, alpha / 2)),
        float(np.quantile(means, 1 - alpha / 2)),
    )
```

### 2.3 Ranking metrics

```python
# metrics/ranking.py
import numpy as np


def dcg(rels: np.ndarray, k: int) -> float:
    rels = rels[:k]
    discounts = 1.0 / np.log2(np.arange(2, 2 + len(rels)))
    return float(np.sum(rels * discounts))


def ndcg_at_k(predicted: list[int], relevant: set[int], k: int,
              graded: dict[int, float] | None = None) -> float:
    """NDCG@K.

    predicted : ranked list of item ids, length >= k.
    relevant  : set of held-out item ids for this user.
    graded    : optional item -> graded relevance (defaults to binary).
    """
    rel = np.array([
        (graded.get(i, 0.0) if graded else (1.0 if i in relevant else 0.0))
        for i in predicted[:k]
    ])
    ideal_rels = sorted(
        [(graded.get(i, 1.0) if graded else 1.0) for i in relevant],
        reverse=True,
    )[:k]
    idcg = dcg(np.array(ideal_rels), k)
    return 0.0 if idcg == 0 else dcg(rel, k) / idcg


def recall_at_k(predicted: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for i in predicted[:k] if i in relevant)
    return hits / len(relevant)


def hit_rate_at_k(predicted: list[int], relevant: set[int], k: int) -> int:
    return int(any(i in relevant for i in predicted[:k]))


def mrr_at_k(predicted: list[int], relevant: set[int], k: int) -> float:
    for rank, i in enumerate(predicted[:k], start=1):
        if i in relevant:
            return 1.0 / rank
    return 0.0
```

Two bookkeeping choices to call out in the write-up:

- **NDCG log base.** `log2` is the standard choice; `log_e` and
  `log10` both exist in published work and change the point value.
  State it. (Järvelin & Kekäläinen 2002 use `log2`.)
- **IDCG of zero.** When a user has no relevant items in the
  catalogue (should not happen on leave-one-out, can happen on
  leave-last-N if all held-out items were filtered out), NDCG is
  undefined — return 0 and *exclude that user from the mean*, do
  not silently count it as a 0 (that biases NDCG downward).

### 2.4 Catalogue and consumption metrics

```python
# metrics/catalogue.py
import numpy as np


def catalogue_coverage(topk_by_user: list[list[int]], n_items: int) -> float:
    """Distinct items ever shown across users / |V|."""
    distinct = {i for topk in topk_by_user for i in topk}
    return len(distinct) / n_items


def intra_list_diversity(topk_by_user: list[list[int]],
                         item_emb: np.ndarray) -> float:
    """1 − mean pairwise cosine within each user's slate, averaged over users.
    Higher = more diverse slates.
    """
    out = []
    for topk in topk_by_user:
        if len(topk) < 2:
            continue
        E = item_emb[topk]
        E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
        sim = E @ E.T
        iu = np.triu_indices_from(sim, k=1)
        out.append(1.0 - float(sim[iu].mean()))
    return float(np.mean(out)) if out else float("nan")


def gini_coefficient(counts: np.ndarray) -> float:
    """Gini on item-impression counts; 0 = uniform, 1 = one item dominates."""
    if counts.sum() == 0:
        return 0.0
    c = np.sort(counts)
    n = len(c)
    cum = np.cumsum(c)
    return float((n + 1 - 2 * (cum.sum() / c.sum())) / n)
```

### 2.5 Driver and worked example (MovieLens-1M leave-one-out)

```python
# score_slate.py
import numpy as np
import pandas as pd
from metrics.ranking import ndcg_at_k, recall_at_k, hit_rate_at_k, mrr_at_k
from metrics.catalogue import catalogue_coverage, intra_list_diversity
from metrics.ci import wilson_interval, bootstrap_mean_ci


def score_model(user_preds: dict[int, list[int]],
                user_relevant: dict[int, set[int]],
                k: int, item_emb: np.ndarray, n_items: int) -> dict:
    users = sorted(user_preds.keys())
    hits  = np.array([hit_rate_at_k(user_preds[u], user_relevant[u], k) for u in users])
    recs  = np.array([recall_at_k(user_preds[u], user_relevant[u], k)   for u in users])
    ndcgs = np.array([ndcg_at_k(user_preds[u], user_relevant[u], k)     for u in users])
    mrrs  = np.array([mrr_at_k(user_preds[u], user_relevant[u], k)      for u in users])

    # Truncate each user's prediction list to the first k before computing
    # catalogue/diversity metrics so every row of the slate is evaluated at
    # the same cutoff. Without this, a long prediction list hides top-K
    # coverage or ILD regressions behind items that are never displayed.
    topk_by_user = [user_preds[u][:k] for u in users]

    out = {
        "n_users": len(users),
        "k": k,
        "hit_rate@k": {
            "mean": float(hits.mean()),
            "wilson": wilson_interval(int(hits.sum()), len(hits)),
            "bootstrap": bootstrap_mean_ci(hits),
        },
        "recall@k": {
            "mean": float(recs.mean()),
            "bootstrap": bootstrap_mean_ci(recs),
        },
        "ndcg@k": {
            "mean": float(ndcgs.mean()),
            "bootstrap": bootstrap_mean_ci(ndcgs),
        },
        "mrr@k": {
            "mean": float(mrrs.mean()),
            "bootstrap": bootstrap_mean_ci(mrrs),
        },
        "catalogue_coverage": catalogue_coverage(topk_by_user, n_items),
        "ild": intra_list_diversity(topk_by_user, item_emb),
    }
    return out
```

A representative output for a MovieLens-1M model (numbers here are
illustrative placeholders — the exercise produces real numbers at
submission time):

```
                 point      95% CI (wilson / bootstrap)
HitRate@10       0.5812     [0.5736, 0.5887]   (Wilson, n=6040)
Recall@10        0.5812     [0.5736, 0.5888]   (bootstrap over users)
NDCG@10          0.3129     [0.3071, 0.3188]   (bootstrap over users)
MRR@10           0.2544     [0.2491, 0.2597]   (bootstrap over users)
Catalogue cov    0.4213                       (corpus-level)
ILD              0.4687     [0.4638, 0.4737]   (bootstrap over users)
```

Note that on **leave-one-out** HitRate@10 and Recall@10 coincide
numerically — a user has exactly one held-out item, so both are
Bernoulli. The Wilson and bootstrap CIs should also agree closely
on that row. Divergence of more than ~5 % on the half-width in
that case usually indicates a bug (e.g., double-counting a user).

### 2.6 Decision rule from the slate

The slate is scored two ways on every release: a **ship / do not
ship / inconclusive** verdict per metric and an overall "did the
combination improve the product?" verdict.

Per-metric rule (two independent models, same test set):

```
              B's CI            Verdict for B vs A
       ────────────────────     ────────────────────
       lies entirely above A    B wins this metric
       lies entirely below A    B loses this metric
       overlaps A's CI          inconclusive — not ship-stop, not ship
```

The "overlapping CIs" rule is *not* a frequentist test — it is a
conservative heuristic (Schenker & Gentleman 2001 show it rejects
less often than a proper two-sample test). It is deliberately
conservative for a reason: in recsys slates, dozens of metrics
are computed from the same data, and the multiple-comparisons
burden is otherwise unmanageable. For a formal test, use a paired
bootstrap over users where available, with a Bonferroni or
Benjamini-Hochberg adjustment over the slate size.

Overall rule:

- **Ship** if a majority of ranking metrics win AND no coverage/
  Gini metric regresses by more than a pre-registered threshold
  AND the "business-adjacent" metric (click-through proxy or
  subscription proxy, if present) does not lose.
- **Do not ship** if any single ranking metric regresses with a
  non-overlapping CI AND the pre-registered coverage threshold
  is violated.
- **Inconclusive** otherwise — re-run with more data or move to a
  direct interleaving/online test (see
  [exercise-05](../exercise-05-cuped-variance-reduction-and-interleaving/SOLUTION.md)).

## 3. Validation steps

1. **Wilson CI matches a known reference.** Compute Wilson for
   `k = 83, n = 100` (p̂ = 0.83) at α = 0.05. Expected CI is
   approximately `(0.744, 0.892)`. Verify against `statsmodels`
   `proportion_confint(..., method='wilson')` to within 1e-4.
2. **CI shrinks at `sqrt(n)`.** Doubling `n` while keeping the
   observed `p̂` fixed should roughly shrink the half-width by
   `√2`. If your CI does not scale this way, the resampling unit
   is wrong (e.g., bootstrapping impressions when there are
   many impressions per user).
3. **Leave-one-out invariant: HitRate = Recall.** On a strict
   leave-one-out protocol, HitRate@K and Recall@K must be
   numerically identical per user. If they differ, either the
   held-out set has more than one item (you are on leave-last-N)
   or the top-K list contains duplicates (recall counts hits in
   the ratio numerator, hit-rate ORs across them).
4. **NDCG ≤ Recall ≤ HitRate.** Under binary relevance and
   leave-one-out, `NDCG@K ≤ Recall@K ≤ HitRate@K` at each K. A
   slate that reports NDCG > Recall has a bug (usually: graded
   relevance values > 1 are being used but the ideal DCG is
   being computed with binary relevance).
5. **Bootstrap CI vs Wilson CI on binary metrics.** On a Bernoulli
   metric, a per-user bootstrap CI and Wilson CI should agree to
   about `0.5 %` on half-width for `n ≥ 1000`. A large disagreement
   signals that the per-user values are *not* Bernoulli (e.g.,
   you accidentally averaged clicks per user before plugging into
   the "binary" slot).
6. **Coverage of the simulated CI is nominal.** Simulate 10,000
   datasets with a known true `p = 0.3`, `n = 100`; the fraction
   of Wilson intervals that contain 0.3 should be ≥ 94 % for a
   95 % interval (Wilson is slightly conservative). A fraction
   below ~92 % means the CI code has an off-by-one or z-score
   bug.
7. **Slate reproducibility.** Rerunning `score_slate.py` with the
   same seed must produce identical bootstrap intervals. The seed
   is an input, not a hidden global — if changing the OS random
   state changes the slate, the bootstrap is non-reproducible.
8. **Multiple-comparison note stated.** A slate of 10 metrics at
   α = 0.05 each has a per-slate false-positive rate of ~40 % under
   independence. The write-up must either (a) state the slate is
   reported but not individually tested, (b) apply a Bonferroni
   correction and show the adjusted intervals, or (c) use a
   single family-wise bootstrap.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Metric definition table with per-metric formula and denominator | Metrics listed without formulas | Formulas but no denominator discussion | Full table incl. per-user vs corpus units |
| Wilson CI implemented and justified | Normal CI only | Wilson implemented, no justification over normal | Wilson for binary + justification citing Agresti/Coull |
| Bootstrap CI for non-binary metrics with correct resampling unit | Bootstrap at wrong unit (clicks/impressions) | Per-user, but no seed | Per-user, seeded, documented |
| Ranking metrics (NDCG, MRR, Recall, HitRate, MAP) implemented and sanity-checked | Only Recall | Three metrics | All five, with NDCG log base stated |
| Catalogue / diversity metrics present | None | Coverage only | Coverage, ILD, Gini, serendipity |
| Decision rule for ship / don't ship | Only "whichever point estimate wins" | Overlap rule, no multiple-comparison note | Overlap rule with pre-registered coverage thresholds + multiple-comparison treatment |
| Validation: HitRate = Recall under LOO, NDCG ≤ Recall ≤ HitRate | Not checked | One check | Both plus CI coverage simulation |
| Reproducibility | No seed | Seed in code | Seeded, env file, committed worked example output |
| Full-ranking vs sampled-ranking distinction | Sampled-100 reported without note | Noted but still reported | Full-ranking only, with explicit forbidding of sampled metrics citing Krichene-Rendle |
| Worked example on a real dataset | Numbers only | One dataset, one model | One dataset, two models, decision applied |

A reference-quality submission scores **≥ 14/20** with no zero
rows.

## 5. Common mistakes

- **Normal CI on a Bernoulli metric.** `p̂ ± 1.96 · √(p̂(1 − p̂)/n)`
  can emit intervals crossing 0 or 1 at low or high `p̂`. Wilson
  avoids this and matches the standard recommendation of Agresti
  & Coull.
- **Bootstrapping at the impression or click level.** The
  resampling unit for user-level metrics is the user, not the
  click. Bootstrapping clicks undercounts within-user correlation
  and gives intervals that are too tight.
- **Averaging ratios instead of ratios of sums for corpus-level
  metrics.** Catalogue coverage is one number; computing it per-
  user and averaging (which many pipelines do by default) gives a
  different, meaningless quantity.
- **Using Wilson on a non-Bernoulli metric.** Wilson is for the
  mean of {0, 1}-valued trials. Applying it to a per-user Recall
  (which can be 0.5 if a user has two held-out items and the
  model surfaces one) is mathematically wrong.
- **Ignoring the multiple-comparisons burden.** A ten-row metric
  slate at α = 0.05 has a `1 − 0.95^10 ≈ 40 %` family-wise error
  rate under independence. State the handling (Bonferroni,
  Benjamini-Hochberg, or report-only-no-test).
- **Reporting sampled-100 Recall as if it were Recall.** Sampling
  negatives for ranking changes the metric's meaning; see
  [exercise-02](../exercise-02-krichene-rendle-sampled-metrics-replication/SOLUTION.md).
  The slate should default to full-ranking.
- **Silent exclusion of users with no held-out items.** NDCG is
  undefined for users with no relevant items; exclude them and
  *state the exclusion count*. Treating undefined as 0 biases
  everything downward.
- **Treating overlapping CIs as "equal" and non-overlapping as
  "significantly different".** CI-overlap is a conservative
  heuristic, not a test. For a formal verdict, use a paired
  bootstrap or a signed-rank test on per-user deltas.
- **NDCG log base mismatch.** `log2`, `ln`, and `log10` all exist
  in literature; mixing them between your IDCG and DCG changes
  the ratio. Fix `log2` and state it.

## 6. References

- **Wilson, E. B.** "Probable Inference, the Law of Succession,
  and Statistical Inference." *Journal of the American
  Statistical Association*, 22(158), 1927. The original Wilson
  score interval. <https://doi.org/10.1080/01621459.1927.10502953>
- **Agresti, A., Coull, B. A.** "Approximate is Better than
  'Exact' for Interval Estimation of Binomial Proportions."
  *The American Statistician*, 52(2), 1998. The paper that
  cemented Wilson as the default binomial CI over the normal
  approximation. <https://doi.org/10.1080/00031305.1998.10480550>
- **Brown, L. D., Cai, T. T., DasGupta, A.** "Interval Estimation
  for a Binomial Proportion." *Statistical Science*, 16(2), 2001.
  Coverage comparison across Wilson, Clopper-Pearson, and
  Agresti-Coull; recommends Wilson for most practical cases.
  <https://doi.org/10.1214/ss/1009213286>
- **Järvelin, K., Kekäläinen, J.** "Cumulated Gain-Based
  Evaluation of IR Techniques." *ACM TOIS*, 20(4), 2002. The
  origin of DCG / NDCG with `log2` discount.
  <https://doi.org/10.1145/582415.582418>
- **Efron, B.** *The Jackknife, the Bootstrap, and Other
  Resampling Plans*. SIAM, 1982. The reference for bootstrap and
  jackknife CIs used on non-Bernoulli metrics here.
- **Schenker, N., Gentleman, J. F.** "On Judging the Significance
  of Differences by Examining the Overlap Between Confidence
  Intervals." *The American Statistician*, 55(3), 2001. Shows
  CI-overlap is a conservative decision rule, not a test.
  <https://doi.org/10.1198/000313001317097960>
- **Krichene, W., Rendle, S.** "On Sampled Metrics for Item
  Recommendation." KDD 2020 (best paper). The paper forbidding
  sampled-100 negatives for Recall / NDCG; see
  [exercise-02](../exercise-02-krichene-rendle-sampled-metrics-replication/SOLUTION.md).
  <https://dl.acm.org/doi/10.1145/3394486.3403226>
- **Dacrema, M. F., Cremonesi, P., Jannach, D.** "Are We Really
  Making Much Progress? A Worrying Analysis of Recent Neural
  Recommendation Approaches." RecSys 2019. Why metric-slate
  discipline matters in this field; see
  [exercise-03](../exercise-03-dacrema-reproducibility-check-on-two-neural-recsys-claims/SOLUTION.md).
  <https://dl.acm.org/doi/10.1145/3298689.3347058>
- **Benjamini, Y., Hochberg, Y.** "Controlling the False
  Discovery Rate: A Practical and Powerful Approach to Multiple
  Testing." *JRSS B*, 57(1), 1995. The standard FDR correction
  for a metric slate reported with hypothesis tests.
  <https://doi.org/10.1111/j.2517-6161.1995.tb02031.x>
- **OWASP Machine Learning Security Top 10.** `ML05 Model
  Theft` and `ML02 Data Poisoning` both intersect with offline
  metric reporting: a leaked slate tells an attacker which
  catalogue slices the model is weakest on, and poisoned labels
  in the test set silently move the slate.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** `AML.T0024 Exfiltration via ML Inference API`
  and `AML.T0020 Poison Training Data` map to the above risks on
  the metric-pipeline surface.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** The Measure function
  calls for explicit uncertainty bounds, pre-registered acceptance
  thresholds, and documented metric definitions — all of which
  this slate operationalises.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-107 [exercise-01 — LambdaRank/LambdaMART](../../mod-107-learning-to-rank-and-counterfactual-eval/exercise-01-lambdarank-and-lambdamart-with-lightgbm/SOLUTION.md)
  — the LTR models whose offline NDCG this slate scores.
- Mod-106 [exercise-03 — SASRec](../../mod-106-sequential-and-session-recsys/exercise-03-sasrec-self-attentive-sequential-recsys/SOLUTION.md)
  — the leave-one-out evaluation protocol the slate is defined
  on.
