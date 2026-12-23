# exercise-05 — Popularity and Selection-Bias Debiasing with IPS — Reference Solution

## 1. Solution overview

Logged recsys data has two correlated biases:

- **Popularity bias.** Popular items are shown more; because they
  are shown more, they are clicked more; because they are clicked
  more, the model learns to score them even higher. The next
  training round amplifies the loop.
- **Selection bias.** An interaction is logged only when the
  logging policy *chose to show* the item. The missingness is
  not random: it depends on the policy, which depends on the
  item's features and (usually) its popularity. Treating the
  logged set as a random sample of user preference is wrong, and
  the direction of the error is systematic.

**Inverse Propensity Scoring (IPS)** turns the logged data into
an unbiased estimator for a counterfactual policy. For each
logged interaction `(u, i, click)`, the propensity `p(i | u)` is
the probability that the **logging** policy would have shown
item `i` to user `u`. The IPS estimator for a candidate policy
`π_new` is

```
V̂_IPS(π_new) = (1/N) · Σ_n [π_new(i_n | u_n) / p_log(i_n | u_n)] · r_n
```

For a policy that is a deterministic ranking, `π_new(i | u) = 1`
if `i` is in the slate and `0` otherwise, and the sum is over
logged impressions for logged items in the counterfactual slate.
For ranking-policy IPS and position bias see
[Mod-107 exercise-04](../../mod-107-learning-to-rank-and-counterfactual-eval/exercise-04-ips-ltr-and-recommendations-as-treatments/SOLUTION.md);
this exercise is the recsys-specific version that debiases
*popularity* and *selection* in both **training** and
**evaluation**.

A reference-quality submission produces:

1. A **propensity estimator** for the logging policy (parametric
   model of `p_log(i | u)`).
2. **IPS-weighted training** of the ranker (reweighted BCE /
   softmax loss) — a drop-in replacement for the standard loss
   that undoes selection bias on the gradient.
3. An **IPS evaluation** of candidate policies with **SNIPS**
   (Self-Normalised IPS) and **Doubly-Robust** variants.
4. **Clipping and ESS diagnostics** so the estimator is actually
   trustworthy, not just mathematically unbiased.
5. A **before/after comparison** on popular vs long-tail items
   showing whether popularity bias is reduced without destroying
   warm-item accuracy.

Related solutions:

- [exercise-01 — exposure fairness](../exercise-01-exposure-fairness-eval-with-singh-joachims-and-diaz-expected-exposure/SOLUTION.md)
  — popularity bias is a producer-side fairness issue; IPS debiases
  the training signal, exposure metrics measure the outcome.
- [exercise-03 — Steck calibrated recommendations](../exercise-03-steck-calibrated-recommendations-reproduction/SOLUTION.md)
  — Steck's 2011 paper on popularity is the direct precursor;
  calibration is a complementary lever at the slate level.
- Mod-107 [exercise-04 — IPS LTR](../../mod-107-learning-to-rank-and-counterfactual-eval/exercise-04-ips-ltr-and-recommendations-as-treatments/SOLUTION.md)
  — ranking-objective IPS with position bias.
- Mod-107 [exercise-05 — SNIPS and doubly-robust](../../mod-107-learning-to-rank-and-counterfactual-eval/exercise-05-snips-and-doubly-robust-off-policy-estimators-on-kuairec/SOLUTION.md)
  — the self-normalised and DR estimators used here.
- Mod-110 [exercise-01 — offline metric slate](../../mod-110-evaluation-and-online-experimentation/exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md)
  — the slate IPS-evaluated metrics live in.

## 2. Worked implementation

### 2.1 Propensity model

The propensity is the probability the **logging** policy would
have shown item `i` to user `u`. Three practical choices:

| Estimator | When to use | Caveats |
|---|---|---|
| **Logged softmax** | Logging policy ships `π_log` scores to the log. | Must actually be logged; score sampling (not argmax) only. |
| **Marginal popularity** `p(i) ∝ freq(i)^β` | No per-request score, but item exposure counts are available. Schnabel et al. (2016). | Ignores user-conditional exposure; `β ∈ [0.5, 1]` tunable. |
| **Learned propensity** `p̂(i\|u)` | Richest signal, binary classifier for "shown vs not shown" using user and item features. | Overfits to the logging policy; needs its own regularisation. |

The reference implementation ships the first two. The learned
propensity is well-understood but adds a model and a model-error
mode that is not the point of this exercise; use it when the
marginal propensity is clearly inadequate.

```python
# debias/propensity.py
import numpy as np


def marginal_item_popularity(
    exposure_counts: np.ndarray,
    total_impressions: int,
    beta: float = 0.5,
    floor: float = 1e-4,
) -> np.ndarray:
    """Schnabel et al. (2016) marginal popularity propensity.

    p(i) ∝ count(i)^beta; renormalised. The floor keeps 1/p
    bounded for items that were shown fewer than expected times.
    beta controls aggressiveness: beta=1 is standard IPS; beta=0.5
    is the "soft" variant that often has lower variance.
    """
    raw = (exposure_counts.astype(np.float64) ** beta)
    raw /= raw.sum()
    return np.maximum(raw, floor)
```

### 2.2 IPS-weighted training

Replace the standard per-sample loss `L(θ; u, i, y)` with the
reweighted loss

```
L_IPS(θ) = (1/N) · Σ_n (1 / p_log(i_n | u_n)) · L(θ; u_n, i_n, y_n)
```

For binary-cross-entropy pointwise loss this is a one-line
change:

```python
# debias/training.py
import torch
import torch.nn.functional as F


def ips_bce_loss(
    logits: torch.Tensor,          # (B,) model scores
    y: torch.Tensor,               # (B,) binary labels
    propensity: torch.Tensor,      # (B,) p_log(i | u)
    clip: float = 100.0,
) -> torch.Tensor:
    """IPS-reweighted binary cross-entropy.

    Weight = 1 / max(p, 1/clip) so the maximum per-sample
    contribution is bounded (variance control). Return the
    *mean* so the magnitude is comparable to the unweighted BCE.
    """
    w = (1.0 / torch.clamp(propensity, min=1.0 / clip))
    per_sample = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return (w * per_sample).mean()
```

Two warnings the code must enforce:

1. **Clipping.** Without clipping, a single rare-exposure item
   with `p = 1e-6` contributes `1e6` to the loss — one batch
   explodes training. The clip is a bias/variance trade: higher
   clip is less biased but more variance. Document the chosen
   clip and re-check training stability.
2. **Normalisation.** Use `.mean()`, not `.sum()`, or the
   effective learning rate scales with the batch size *and* the
   weight distribution.

### 2.3 IPS, SNIPS, and doubly-robust evaluation

Three estimators for off-policy value of a candidate policy
`π_new`:

```python
# debias/evaluate.py
import numpy as np


def _clipped_ratio(pi_new: np.ndarray, pi_log: np.ndarray, clip: float) -> np.ndarray:
    """Return min(π_new / π_log, clip), treating π_log = 0 as the clip
    limit. Clipping the *ratio* preserves weights whose true ratio is
    already below ``clip`` — flooring ``π_log`` at ``1 / clip`` would
    distort them (e.g. ``π_new = π_log = 1e-3`` with ``clip = 100``
    gives ratio 1 under this definition, not 0.1).
    """
    pi_log = np.asarray(pi_log, dtype=float)
    pi_new = np.asarray(pi_new, dtype=float)
    ratio = np.full_like(pi_new, clip, dtype=float)
    mask = pi_log > 0
    ratio[mask] = pi_new[mask] / pi_log[mask]
    return np.minimum(ratio, clip)


def ips(reward: np.ndarray, pi_new: np.ndarray, pi_log: np.ndarray, clip: float = 100.0) -> float:
    """Unbiased, high variance. Report with its own CI."""
    w = _clipped_ratio(pi_new, pi_log, clip)
    return float((w * reward).mean())


def snips(reward: np.ndarray, pi_new: np.ndarray, pi_log: np.ndarray, clip: float = 100.0) -> float:
    """Self-normalised IPS: biased, lower variance, usually
    the right default for practical reporting."""
    w = _clipped_ratio(pi_new, pi_log, clip)
    s = w.sum()
    return float((w * reward).sum() / s) if s > 0 else float("nan")


def doubly_robust(
    reward: np.ndarray,            # (N,) observed reward for the logged action
    pi_new: np.ndarray,            # (N,) π_new(a_n | x_n) — target policy at logged action
    pi_log: np.ndarray,            # (N,) π_log(a_n | x_n) — logging propensity at logged action
    r_hat_logged: np.ndarray,      # (N,) r̂(x_n, a_n) — direct-model prediction at logged action
    direct_value: np.ndarray,      # (N,) Σ_a π_new(a | x_n) · r̂(x_n, a) — direct term under π_new
    clip: float = 100.0,
) -> float:
    """DR = direct value under π_new + IPS-correction on the residual.

    Dudík, Langford, Li (2011). Unbiased if either the propensity or
    the direct model is correct; variance lower than plain IPS. The
    direct term must be integrated over actions under the *target*
    policy, not simply evaluated at the logged action — those are
    only equal when π_new is deterministic and matches the log.
    """
    w = _clipped_ratio(pi_new, pi_log, clip)
    return float((direct_value + w * (reward - r_hat_logged)).mean())
```

**Effective Sample Size (ESS)** is the diagnostic that makes IPS
honest:

```python
def effective_sample_size(w: np.ndarray) -> float:
    """ESS = (sum w)^2 / sum(w^2). Degrades to N when weights are uniform;
    collapses to a handful when a few samples dominate."""
    s1 = w.sum()
    s2 = (w * w).sum()
    return float((s1 * s1) / s2) if s2 > 0 else 0.0
```

An IPS estimate with `ESS / N < 0.05` is not an estimate — it's
a few data points. The report must publish `ESS / N` next to
every IPS number; readers who ignore it will chase noise.

### 2.4 Reproduction protocol

Dataset choices with explicit logged propensities:

- **Coat Shopping (Schnabel et al., 2016).** Hand-collected
  unbiased test set alongside the biased training set — the
  canonical IPS benchmark.
- **Yahoo! R3 (Marlin & Zemel, 2009).** Uses an MNAR (missing
  not at random) protocol with a separate uniformly-collected
  test set.
- **KuaiRec.** Full observation matrix for a slice; lets you
  simulate biased logging and recover ground truth.

The run is a 4-cell comparison:

| Cell | Training | Evaluation |
|---|---|---|
| Naive | Unweighted BCE | Unweighted accuracy on biased test |
| IPS-train only | IPS BCE | Unweighted accuracy |
| IPS-eval only | Unweighted BCE | SNIPS / DR on biased test |
| IPS-both | IPS BCE | SNIPS / DR on biased test |

Headline numbers and what to look for:

- **Popular-item accuracy** should drop slightly under IPS
  training (less amplification), **long-tail accuracy** should
  rise substantially.
- **Unbiased-test accuracy** (Coat / R3) should rise under IPS
  training in both the IPS-eval and the unweighted evaluation.
- **ESS/N** is reported for every IPS and SNIPS number.
- The **DR estimator** should have lower variance than the SNIPS
  estimator when the direct model is good — this is the sanity
  check for DR.

### 2.5 Reporting template

```markdown
# IPS debiasing report — <dataset>, <ranker>, <date>

## Propensity model
- Method: marginal popularity, β=0.5
- Floor: 1e-4; Clip at evaluation: 100
- ESS/N: train …; eval …

## Training
- Naive BCE → Val NDCG@10 …
- IPS BCE   → Val NDCG@10 …
- (Val set uses SNIPS + DR; both numbers reported)

## By popularity bucket
| Popularity decile | Naive HR@10 | IPS HR@10 | Δ |
|---|---|---|---|
| Head (top 10 %) | … | … | … |
| Mid (10–90 %)   | … | … | … |
| Long-tail (bot 10 %) | … | … | … |

## Diagnostics
- ESS/N: … (threshold: ≥ 0.05 to publish)
- Weight distribution: histogram, max weight, clipped-sample count
- Sensitivity to β and clip: table
```

## 3. Validation steps

1. **Propensity model sanity.** On a uniformly-logged slice,
   the estimated propensities should be close to uniform; if
   they aren't, the propensity model is overfitting to the
   logged policy, not estimating it.
2. **ESS ≥ 0.05 · N.** Below this the estimator is dominated by
   a handful of large weights. Clip harder or adopt SNIPS / DR
   until ESS crosses the threshold.
3. **Unbiased recovery on simulated data.** Simulate a known
   true value, log with a known biased policy, and check that
   SNIPS recovers it within a CI. If it doesn't, the propensity
   or the clipping is wrong.
4. **Clip documented, varied, and defended.** Pick the clip by
   fixing the ESS/N target rather than by eye; report the
   sensitivity table.
5. **Direct model for DR is validated independently.** The DR
   estimator fails silently if the direct model's predictions
   on logged items are systematically biased. Validate `r̂` on a
   held-out set *before* using it in the DR formula.
6. **Paired bootstrap CIs across cells.** The 4-cell comparison
   must report CIs over the same users; a mean win that
   disappears under paired bootstrapping is not a win.
7. **Popularity decomposition reported.** Mean lift hides where
   the lift came from. Always report the head vs long-tail
   breakdown.
8. **Evaluator runs on a holdout the ranker has not seen.** IPS
   evaluation on the training set is self-consistency, not an
   estimate.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Propensity model declared and justified | Not stated | Named | Named + alternatives considered + β sensitivity |
| IPS-weighted training loss | Not implemented | Reweighted without clipping | Clipped + mean-normalised + tested |
| SNIPS evaluator | Not implemented | IPS only | IPS + SNIPS |
| Doubly-robust evaluator | Not implemented | Mentioned | Implemented with validated direct model |
| ESS diagnostic | Not reported | Mentioned | Reported next to every IPS/SNIPS number |
| 4-cell training × eval comparison | One cell | Two | All four with CIs |
| Popularity decomposition (head / tail) | Mean only | Buckets | Buckets + relative change |
| Dataset + split + seed pinned | Private / absent | Public | Public + split + seed + logging policy declared |
| Sensitivity to clip and β | None | One variant | Table of clip × β |
| Integration with offline slate | Standalone | Mentioned | SNIPS / DR added to slate with threshold |

A reference-quality submission scores **≥ 14/20** with no zero
rows.

## 5. Common mistakes

- **Forgetting to clip.** One `p = 1e-7` sample drives the loss
  or the estimator. Clip the ratio and publish the clip.
- **Using observed CTR as the propensity.** CTR and propensity
  are the same only when the logging policy is purely random; in
  every other case CTR already includes the model's score. The
  propensity is the *logging probability*, not the observed
  reward.
- **Comparing IPS to naive on the biased test set only.** IPS
  reduces bias **relative to a specified target distribution**.
  Compare on the unbiased test set (Coat, R3) or on a SNIPS
  estimator; naive accuracy on the biased test is not a fair
  judge of an IPS model.
- **Ignoring ESS.** An unbiased estimator with ESS/N < 5 % is a
  highly variable estimate dressed up in mathematical rigour.
  Always report ESS.
- **Training under IPS, evaluating under naive accuracy.** The
  loss optimises for the unbiased objective; evaluation on the
  biased test set will show a *drop* in apparent accuracy that
  is really a drop in bias.
- **Using the direct model for DR without validating it.** If `r̂`
  is systematically biased on logged items, DR's "either one
  correct" guarantee doesn't apply.
- **Treating long-tail lift as the only win.** IPS can over-
  correct and hurt popular-item utility. Report both ends and
  show the trade.
- **Reusing the propensity model as the ranker's prior.** The
  propensity captures what was *shown*, not what was *good*; a
  ranker initialised from the propensity has baked popularity
  bias back in. Keep them separate.

## 6. References

- **Schnabel, T., Swaminathan, A., Singh, A., Chandak, N.,
  Joachims, T.** "Recommendations as Treatments: Debiasing
  Learning and Evaluation." *ICML 2016.* The paper that
  formalises recsys as a treatment-effect problem and introduces
  the Coat dataset. <https://arxiv.org/abs/1602.05352>
- **Marlin, B. M., Zemel, R. S.** "Collaborative Prediction and
  Ranking with Non-Random Missing Data." *RecSys 2009.* Original
  MNAR analysis and the Yahoo! R3 benchmark setup.
  <https://doi.org/10.1145/1639714.1639717>
- **Dudík, M., Langford, J., Li, L.** "Doubly Robust Policy
  Evaluation and Learning." *ICML 2011.* The DR estimator used
  here. <https://arxiv.org/abs/1103.4601>
- **Swaminathan, A., Joachims, T.** "The Self-Normalized
  Estimator for Counterfactual Learning." *NeurIPS 2015.* SNIPS
  as a lower-variance biased alternative to plain IPS.
  <https://papers.nips.cc/paper/2015/file/39027dfad5138c9ca0c474d71db915c3-Paper.pdf>
- **Steck, H.** "Item Popularity and Recommendation Accuracy."
  *RecSys 2011.* Companion result on the systematic effect of
  popularity on reported accuracy. <https://doi.org/10.1145/2043932.2043957>
- **KuaiRec dataset.** Public dataset with a fully observed
  slice, used for simulated-logging experiments.
  <https://kuairec.com/>
- **OWASP Machine Learning Security Top 10.** `ML04 Membership
  Inference Attack` — publishing per-user propensities can
  leak membership; aggregate.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** `AML.T0024 Exfiltration via ML Inference API`
  — a propensity service is an inference surface in its own
  right. <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** The *Measure* function's
  "measurement of bias" maps directly to the head-vs-tail
  decomposition and the ESS diagnostic required here.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-107 [exercise-05 — SNIPS & DR](../../mod-107-learning-to-rank-and-counterfactual-eval/exercise-05-snips-and-doubly-robust-off-policy-estimators-on-kuairec/SOLUTION.md)
  — the ranking-objective version of these estimators.
- Mod-110 [exercise-01 — offline metric slate](../../mod-110-evaluation-and-online-experimentation/exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md)
  — where SNIPS and DR join the slate.
