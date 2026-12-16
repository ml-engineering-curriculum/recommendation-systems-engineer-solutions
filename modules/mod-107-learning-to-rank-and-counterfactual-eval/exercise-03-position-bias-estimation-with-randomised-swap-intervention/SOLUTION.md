# exercise-03 — Position-Bias Estimation with Randomised-Swap Intervention — Reference Solution

## 1. Solution overview

Clicks in production ranking logs are **not** relevance signals —
they are *relevance × examination*. A user who never saw position 7
cannot click it, so position 7 looks less relevant than it is. An
LTR model trained on raw clicks internalises the position bias of
the logging policy; the trained-on-clicks ranker then looks great
offline (it predicts what the old ranker ranked) and merely matches
the baseline online.

The field's practical fix (Joachims, Swaminathan, Schnabel KDD 2017;
Wang, Bendersky et al. WSDM 2018) is the **examination hypothesis**:

> P(click = 1 | q, d, pos k) = P(examined | pos k) · P(relevant | q, d)
> = p_k · r(q, d)

where `p_k` is the **position propensity** and `r(q, d)` is the
unbiased relevance. If you can estimate `p_k`, you can divide clicks
by `p_k` (that is Inverse Propensity Scoring, IPS — see
[exercise-04](../exercise-04-ips-ltr-and-recommendations-as-treatments/SOLUTION.md))
and recover an unbiased loss.

This exercise is about the **estimation of `p_k`** from a
randomised-swap intervention: on a fraction of traffic, swap items
between positions `(k₁, k₂)` uniformly at random, then compare the
CTR of the same item in the two positions. The ratio of the two
observed CTRs is the ratio of the propensities — which, after
anchoring `p₁ := 1`, yields the full propensity vector `p = (p₁, …, p_K)`.

A reference-quality submission produces:

1. A written **intervention design** that logs the pair `(item_id,
   position_served, clicked)` under swap treatment, and a control
   group under the production ranker.
2. A **ratio-of-CTRs estimator** for `p_k / p_{k'}` from swap-pair
   clicks, with the correct **confidence interval** (Katz log-ratio
   or a proper bootstrap over sessions, not over clicks).
3. A **power analysis**: how many swap-treated impressions are
   needed for a usable `p_k` at each position.
4. A **consistency check** comparing the swap-based estimate with
   an EM-based estimate on the same corpus and a comment on when
   the two disagree.

The output artifact is a **propensity vector** `p ∈ (0, 1]^K` with
`p₁ = 1` by convention, that downstream exercises consume.

## 2. Implementation

### 2.1 Intervention design

The swap intervention sits inside the ranker service. For a small
fraction `α` of queries (typically 1–5 %), it chooses a random pair
of positions `(k₁, k₂)` from a configured set and swaps the items
the production ranker chose for those two positions. The rest of
the list is served as-is.

```
production ranker chooses: d_1, d_2, ..., d_K
                             │
                             ▼
             sample coin(α):   treatment / control
                             │
          ┌──────────────────┴───────────────────────┐
          ▼                                          ▼
   CONTROL (prob 1 − α)                        TREATMENT (prob α)
   serve as-is                                 sample (k1, k2) ~ uniform
                                               swap d_{k1} ↔ d_{k2}
                                               serve
                             │
                             ▼
    log for every impression: query_id, session_id, served_position,
                              item_id, clicked, bucket ∈ {ctrl, swap},
                              original_rank (production rank),
                              swap_k1, swap_k2 (the chosen swap pair,
                              recorded on every row of a treated query;
                              NaN for ctrl rows)
```

**Why swap, not full permutation**: a full uniform shuffle (the
RandTopN intervention) degrades user experience severely — swapping
only two positions is the *minimum intervention* that still
identifies `p_k / p_{k'}`.

**Why pairs, not single-position randomisation**: if you only
randomise one position (e.g., inject a random item into position 3),
the item distribution at position 3 differs from positions 1 and 2.
You then need an unbiased relevance model to compare across
positions — which defeats the purpose. Swapping means the *same
item* appears at both `k₁` and `k₂` over the course of the
experiment, so relevance cancels out.

**Which pairs to swap**: the practical choice is adjacent pairs
`(k, k+1)` for `k ∈ {1..K−1}`. Every adjacent ratio gives one edge
in a chain; chaining them from `p₁ = 1` gives the full vector.

### 2.2 Estimator

For each swap-pair `(k₁, k₂)`, collect the set of impressions where
the *same item* appeared at position `k₁` in one impression and `k₂`
in another (across sessions). Let:

- `n_k(d)` = # impressions where item `d` appeared at position `k` under swap
- `c_k(d)` = # clicks among those impressions

Under the examination hypothesis, the unbiased relevance `r(q, d)`
is the same in both impressions (same item, same query), so:

```
E[c_{k₁}(d)] = p_{k₁} · r(q, d) · n_{k₁}(d)
E[c_{k₂}(d)] = p_{k₂} · r(q, d) · n_{k₂}(d)

⇒ p_{k₁} / p_{k₂} = (c_{k₁}(d) / n_{k₁}(d)) / (c_{k₂}(d) / n_{k₂}(d))
```

Aggregating across items (summing `c` and `n`, not averaging
ratios):

```
p̂_{k₁} / p̂_{k₂} = Σ_d c_{k₁}(d) / Σ_d n_{k₁}(d)
                     ────────────────────────────
                      Σ_d c_{k₂}(d) / Σ_d n_{k₂}(d)
```

Anchor `p̂₁ := 1`, chain adjacent ratios to get `p̂_k` for all `k`.

```python
# estimate_propensity.py
import numpy as np
import pandas as pd

def propensity_from_swaps(impressions: pd.DataFrame, K: int,
                          anchor: int = 1) -> dict:
    """impressions: columns [session_id, query_id, item_id,
    served_position, clicked, bucket, swap_k1, swap_k2].
    Returns {'p_hat': np.ndarray of length K; index i corresponds to
             served position i+1 (so p_hat[0] == 1.0 by the p_1 anchor
             and p_hat[K-1] is the propensity for position K),
             'ci_log_ratio_adjacent': list of (k, k+1, lo, hi)}.
    """
    swap = impressions[impressions.bucket == "swap"]
    adjacent = {}
    for k in range(1, K):
        # Only rows from queries whose treatment swapped exactly (k, k+1).
        # Pooling across every treated row includes positions unaffected by
        # the realised swap, so relevance would no longer cancel in the
        # ratio-of-CTRs estimator.
        pair_rows = swap[(swap.swap_k1 == k) & (swap.swap_k2 == k + 1)]
        up = pair_rows[pair_rows.served_position == k]
        down = pair_rows[pair_rows.served_position == k + 1]
        c_up, n_up = up.clicked.sum(), len(up)
        c_dn, n_dn = down.clicked.sum(), len(down)
        if n_up == 0 or n_dn == 0 or c_dn == 0:
            adjacent[k] = (np.nan, (np.nan, np.nan))
            continue
        ctr_up = c_up / n_up
        ctr_dn = c_dn / n_dn
        ratio = ctr_up / ctr_dn if ctr_dn > 0 else np.nan
        # Katz log-ratio CI (standard for ratio of two proportions)
        var_log = 1/c_up - 1/n_up + 1/c_dn - 1/n_dn
        se = np.sqrt(max(var_log, 0.0))
        lo = np.log(ratio) - 1.96 * se
        hi = np.log(ratio) + 1.96 * se
        adjacent[k] = (ratio, (np.exp(lo), np.exp(hi)))
    # Chain from anchor
    p = np.full(K + 1, np.nan)
    p[anchor] = 1.0
    # Walk up
    for k in range(anchor, K):
        r, _ = adjacent.get(k, (np.nan, (np.nan, np.nan)))
        p[k + 1] = p[k] / r if (r and not np.isnan(r)) else np.nan
    # Walk down
    for k in range(anchor - 1, 0, -1):
        r, _ = adjacent.get(k, (np.nan, (np.nan, np.nan)))
        p[k] = p[k + 1] * r if (r and not np.isnan(r)) else np.nan
    return {"p_hat": p[1:], "ci_log_ratio_adjacent": adjacent}
```

Three properties the review will check:

- **Aggregate numerators and denominators, not ratios.** `mean(c/n)
  across items` is a biased estimator of the pooled CTR when per-
  item `n` is small. Always sum first, divide once.
- **Katz log-ratio CI** (or a proper bootstrap over sessions). A
  naïve normal CI on `ĉr_up − ĉr_down` is wrong at low CTR because
  the distribution is asymmetric.
- **Chain from anchor `k = 1`.** Setting `p_K := 1` and chaining
  upward works too, but downstream IPS will reweight by `1/p` and
  very small `p_K` blows up weights; anchoring at the most-examined
  position avoids that.

### 2.3 Bootstrap confidence interval (session-level)

Impressions within a session are not independent; a session's user
has a per-visit examination level that is correlated across
positions. Bootstrap at the **session** level:

```python
def bootstrap_propensity(impressions, K, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    sessions = impressions.session_id.unique()
    boots = []
    for _ in range(n_boot):
        sampled = rng.choice(sessions, size=len(sessions), replace=True)
        counts = pd.Series(sampled).value_counts()
        # Repeat each session's rows by its sampled count
        rep = impressions.merge(
            counts.rename("w"), left_on="session_id", right_index=True)
        rep = rep.loc[rep.index.repeat(rep.w)].drop(columns=["w"])
        boots.append(propensity_from_swaps(rep, K)["p_hat"])
    boots = np.vstack(boots)
    return {"mean": np.nanmean(boots, axis=0),
            "lo": np.nanpercentile(boots, 2.5, axis=0),
            "hi": np.nanpercentile(boots, 97.5, axis=0)}
```

Bootstrapping at the impression level or at the click level is wrong
and will produce intervals that are too tight by roughly a factor
of `sqrt(average_session_length)`.

### 2.4 Power analysis

For a target precision on `p̂_k / p̂_{k+1}`, the required swap sample
size depends on the base CTR. From the Katz log-ratio variance
above, the standard error of `log(ratio)` is approximately:

```
SE(log ratio) ≈ sqrt( 1/c_up − 1/n_up + 1/c_dn − 1/n_dn )
             ≈ sqrt( (1 − ctr_up) / (ctr_up · n_up) +
                     (1 − ctr_dn) / (ctr_dn · n_dn) )
             ≈ sqrt(2 / (ctr · n))   (approximately, equal n and small ctr)
```

For a 95 % CI with half-width 0.1 on the log ratio (i.e., `exp(0.1)
≈ 1.105` multiplicative precision), set `1.96 · SE ≤ 0.1`:

```
n ≥ 2 · (1.96 / 0.1)² / ctr ≈ 770 / ctr  per position
```

At `ctr = 0.05` that is **~15,000** swap-treated impressions
*per position pair*, not per experiment total. A 1 % traffic
allocation to swap means ~1.5 M total daily impressions to converge
in one day; a 0.1 % allocation means ten days.

### 2.5 Consistency with EM-based estimation

An alternative that does not require an intervention is the
**Regression-EM** method of Wang et al. (WSDM 2018): train a joint
model of `(examination | position)` and `(relevance | query, doc)`
with EM. It is cheaper (no traffic cost) but relies on a modelling
assumption (relevance model well-specified) that the swap
intervention does not.

Report both; the swap estimate is the ground truth the EM result
should be compared against.

```python
def em_propensity(impressions, K, max_iter=50, tol=1e-4):
    # Simple EM assuming binary relevance per (query, item);
    # production code uses a learned r(q, d).
    df = impressions[impressions.bucket == "swap"].copy()
    df["qd"] = df.query_id.astype(str) + "|" + df.item_id.astype(str)
    p = np.full(K + 1, 0.5); p[1] = 1.0
    r = {}  # qd -> P(relevant)
    for it in range(max_iter):
        # E-step: posterior over (examined, relevant) given click
        prev_p = p.copy()
        # For click=1: both examined and relevant.
        # For click=0: integrate out. Standard PBM EM.
        # (See Wang et al. 2018 §3.)
        # ... (left as exercise; keep the E/M loop short in solution)
        pass
    return p
```

A fully written EM is out of scope for this reference; cite
Wang et al. and reproduce their notation if implementing.

## 3. Validation steps

1. **Randomisation integrity.** `P(bucket == swap)` is within one
   SE of the configured `α`. For `α = 0.01` and `N = 10^7`, the SE
   is ~3e-5, so an observed rate outside `[0.0097, 0.0103]` suggests
   a bug in the splitter (e.g., hashing on an attribute correlated
   with a user cohort).
2. **Same-item coverage across swap positions.** For each pair
   `(k, k+1)`, assert there is at least one item with
   `n_k(d) ≥ 1` and `n_{k+1}(d) ≥ 1`. If no item appears at both
   positions under swap, the ratio is not identified.
3. **Propensities are monotone non-increasing in `k`.** Position
   bias says lower positions are less examined. If `p̂_3 > p̂_2`
   there is either a sampling bug or the intervention is too small.
   Note: *click* position bias can be non-monotone around tails of
   the page (position 10 can look better than 9 because of
   "next page" effects) — bound the range of `k` you claim
   monotonicity for.
4. **Confidence interval includes bootstrap check.** The Katz log-
   ratio CI and the session-level bootstrap CI agree within ~10 %
   on the half-width. A large disagreement means either sessions
   are very correlated (bootstrap wider) or the Katz approximation
   has broken down at low CTR.
5. **Power analysis documented.** For the reported experiment, the
   required sample size per position is computed and the actual
   sample size exceeds it. Running the estimator on under-powered
   data is the single most common cause of absurd `p̂` values (e.g.,
   `p̂_5 = 1.8`).
6. **Anchor stated.** `p̂₁ := 1` is a convention; a different
   anchor shifts the whole vector by a constant and does not affect
   IPS (which only uses `1/p̂`). State the anchor explicitly so the
   consuming exercise does not accidentally double-anchor.
7. **Impression-level deduplication.** One impression → one row;
   if the logging pipeline double-logs re-renders (e.g., mobile
   pull-to-refresh), the swap/control ratios drift. Verify by
   joining on `(session_id, query_id, served_position)` and
   checking uniqueness.
8. **Serve-time consistency.** The swap bucket assignment is
   deterministic per session so that one user does not alternate
   between swap and control within a session. Random per-impression
   assignment inflates variance and biases session-level analyses.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Intervention design: swap (not random perm), adjacent pairs, bucket logged | Not defined | Defined but with full-permutation hit | Adjacent-swap design with explicit bucket log columns |
| Estimator: ratio of pooled CTRs, not average of ratios | Average of ratios | Mixed | Pooled numerator/denominator; anchor `p₁ = 1` |
| CI: session-level bootstrap or Katz log-ratio | None | Normal CI on CTR difference | Katz log-ratio **and** session-level bootstrap |
| Power analysis for reported traffic allocation | None | Hand-wave | Explicit n ≥ formula applied; sample size above threshold |
| Monotonicity check and discussion of exceptions | Not checked | Checked, exceptions unexplained | Checked; tail effects (last position, "next page") called out |
| Consistency with EM-based estimate | Not mentioned | Mentioned | Both computed; disagreement discussed |
| Randomisation integrity asserted | Not asserted | Asserted on α only | α, item-coverage, and dedup all asserted |
| Output artifact: propensity vector `p̂` with CI, anchor stated | Not produced | Produced without CI or anchor | Vector with per-position CI, anchor stated, consumable by exercise-04/05 |
| Session-level bucketing (not per-impression) | Per-impression | Mixed | Session-level, verified by join |

A reference-quality submission scores **≥ 14/18** with no zero rows.

## 5. Common mistakes

- **Averaging ratios across items.** `mean_d(c_k(d) / n_k(d))` is
  not the pooled CTR; it over-weights items with few impressions.
  Sum numerators and denominators across items, then divide once.
- **Per-impression bucketing.** Flipping the swap/control coin on
  every impression means one user's session alternates buckets,
  which both hurts UX (inconsistent results within a session) and
  breaks the session-level bootstrap. Bucket by session (or by
  user) and log it.
- **Full RandTopN when swap is enough.** Fully randomising the top-
  K positions does give identifiable propensities but at a
  catastrophic UX cost. Swap pairs — especially adjacent — are the
  minimum intervention.
- **Bootstrapping at the click level.** Clicks within a session
  are correlated; bootstrapping on clicks (or even on impressions)
  undercounts the correlation and gives CIs that are too tight.
  Bootstrap on **sessions**.
- **Running the estimator on the control bucket.** The whole point
  of the intervention is that in the control bucket, the item at
  position `k` is systematically different (more relevant) than
  the item at position `k+1`. Pooling control impressions makes the
  propensity estimate confound bias with relevance.
- **Treating `p̂` as a probability of click.** `p̂_k` is the
  probability of **examination** at position `k`, not click.
  `p̂_1 = 1` means "when a user sees the list, they examined
  position 1" — it does not mean they clicked. IPS downstream
  divides by `p̂_k`, not multiplies.
- **Not logging the production rank.** Without the original rank
  from the production ranker, you cannot separate position effects
  from item-quality effects within the swap bucket (two items with
  the same production rank should have, on average, equal
  relevance; without that attribute, you can't check).
- **Chaining the adjacent ratios multiplicatively without CI
  propagation.** If each `p̂_k / p̂_{k+1}` is noisy, the chained
  `p̂_K` has accumulated noise. Bootstrap end-to-end (sample
  sessions, re-estimate the full vector) rather than multiplying
  point estimates and ignoring the CI on each.
- **Using the estimated `p̂` outside its support.** A `p̂` estimated
  on positions `k ∈ {1..10}` says nothing about position 15. If
  the downstream ranker surfaces a longer list, either extend the
  intervention or truncate the training set to positions you
  measured.

## 6. References

- **Joachims, T., Swaminathan, A., Schnabel, T. "Unbiased
  Learning-to-Rank with Biased Feedback."** WSDM 2017. The
  foundational IPS-for-LTR paper; propensity estimation framed
  here.
  <https://dl.acm.org/doi/10.1145/3018661.3018699>
- **Wang, X., Bendersky, M., Metzler, D., Najork, M. "Position
  Bias Estimation for Unbiased Learning to Rank in Personal
  Search."** WSDM 2018. The Regression-EM / RandPair treatment
  this exercise models its design on.
  <https://research.google/pubs/pub46485/>
- **Agarwal, A., Takatsu, K., Zaitsev, I., Joachims, T. "A General
  Framework for Counterfactual Learning-to-Rank."** SIGIR 2019.
  Extends IPS to arbitrary losses; relevant for the IPS-LTR
  consumer.
  <https://dl.acm.org/doi/10.1145/3331184.3331202>
- **Katz, D. et al. "Obtaining Confidence Intervals for the Risk
  Ratio in Cohort Studies."** Biometrics, 1978. The Katz log-ratio
  CI used above.
  <https://www.jstor.org/stable/2530610>
- **OWASP Machine Learning Security Top 10** — ML02 Data
  Poisoning: the swap experiment logs can be poisoned by
  adversarial clicks, inflating `p̂_k` for positions that serve
  attacker content.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — "ML Supply Chain Compromise" and "Poison
  Training Data" are the techniques to cite when discussing
  defences around the swap-bucket log pipeline.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework** — the Govern and Measure
  functions frame user-impact constraints on randomised
  interventions; the swap fraction `α` is a Govern trade-off (UX
  degradation vs measurement precision).
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-107 [exercise-04 — IPS-LTR](../exercise-04-ips-ltr-and-recommendations-as-treatments/SOLUTION.md) — the direct consumer of the `p̂` vector produced here.
- Mod-107 [exercise-05 — SNIPS and Doubly Robust on KuaiRec](../exercise-05-snips-and-doubly-robust-off-policy-estimators-on-kuairec/SOLUTION.md) — same propensity framework, for off-policy evaluation.
- Mod-110 [evaluation module](../../mod-110-evaluation-and-online-experimentation/README.md) — where randomised interventions sit in the broader experimentation stack.
