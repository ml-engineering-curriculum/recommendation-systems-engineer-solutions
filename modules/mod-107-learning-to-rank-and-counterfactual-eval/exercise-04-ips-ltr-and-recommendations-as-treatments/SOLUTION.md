# exercise-04 — IPS-LTR and Recommendations-as-Treatments — Reference Solution

## 1. Solution overview

Two closely-related ideas sit behind this exercise:

- **Unbiased Learning-to-Rank via IPS** (Joachims, Swaminathan,
  Schnabel, WSDM 2017). Clicks are examined-and-relevant events;
  dividing each click by its **position propensity** `p_k` produces
  an **unbiased** estimator of the per-document relevance loss. A
  LambdaRank-style gradient computed on IPS-weighted clicks is
  consistent for the true loss as propensities are correctly
  specified.
- **Recommendations as Treatments** (Schnabel, Swaminathan, Singh,
  Chandak, Joachims, ICML 2016). Rating data in recommendation
  systems is **missing-not-at-random**: users rate items they chose
  to interact with, not a random sample. Treating each observation
  as a *treatment* under its propensity to be observed, and reweighting
  the loss by `1 / P(observed)`, yields an unbiased estimator of
  the full-matrix risk.

Both are instances of the same move: **the training data is biased
by the logging policy; divide by the propensity to recover an
unbiased loss.** This exercise asks the learner to implement both
sides on a public corpus and compare against the un-reweighted
baseline.

The deliverable has three parts:

1. **IPS-LTR**: train a pairwise LambdaRank loss on a click log
   (synthesised from an LTR corpus with labels, then click-sampled
   through a known propensity model; or real clicks with the
   propensity vector from [exercise-03](../exercise-03-position-bias-estimation-with-randomised-swap-intervention/SOLUTION.md))
   using IPS-reweighted gradients.
2. **MF-as-treatment**: train a matrix factorisation model with
   an IPS-reweighted MSE on the MovieLens corpus (or similar)
   treating each (user, item) observation as a treatment with
   propensity `P(observed | user, item)`.
3. **Comparison**: unbiased loss (IPS/SNIPS) vs biased loss (plain
   MSE/MLE) on a **held-out set with known ground truth** —
   semi-synthetic for the IPS-LTR arm; MNAR-free slice for the
   MF arm.

The headline result for both arms is the same shape: on a biased
train set, the IPS-weighted model matches the ground-truth target
while the plain model does not — **conditional on the propensity
model being correct**. When propensities are wrong, IPS is worse
than the baseline. This exercise is as much about that caveat as
about the estimator.

## 2. Implementation

### 2.1 IPS-LTR: unbiased pairwise loss on click logs

Under the examination hypothesis (see exercise-03), a click at
position `k` on document `d` under query `q` has:

```
P(click = 1 | q, d, pos = k) = p_k · r(q, d)
```

so `E[click / p_k] = r(q, d)`. The **unbiased** per-document
relevance loss for a ranker `f(q, d)` is:

```
L_unbiased(f) = Σ_{q, d, k observed} (click_{q,d,k} / p_k) · ℓ(f(q, d), relevant)
```

For **pairwise LambdaRank**, the IPS reweighting is applied **per
clicked–non-clicked pair**: the swap-gain `|ΔNDCG|` is unchanged,
but the gradient contribution of each click is divided by its
propensity.

```python
# ips_pairwise_loss.py
import numpy as np

def ips_lambdarank_grad(scores, clicks, positions, propensities,
                        truncation_k: int = 10, eps: float = 1e-6):
    """Compute IPS-weighted LambdaRank pseudo-gradients for one query.

    scores[i]       predicted score for doc i (ordering i follows the served order)
    clicks[i]       1 if clicked, 0 otherwise
    positions[i]    served rank (1-indexed), used to index propensities
    propensities    length-K vector returned by exercise-03's
                    propensity_from_swaps(...)["p_hat"]: index 0 is served
                    position 1, index k-1 is served position k. Index with
                    (positions - 1), not with positions directly, or every
                    weight is shifted by one position and position K raises
                    IndexError.
    Returns an array of per-doc pseudo-gradients (λ_i).
    """
    n = len(scores)
    # Per-document inverse propensity at the served position. Every doc gets
    # one — both sides of each (clicked, unclicked) pair below are weighted by
    # this vector, never the clicked side alone.
    inv_p_served = 1.0 / np.clip(propensities[positions - 1], eps, 1.0)
    I = np.where(clicks == 1)[0]  # clicked docs
    J = np.where(clicks == 0)[0]  # unclicked docs
    lambdas = np.zeros(n)
    # LambdaRank |ΔNDCG| needs the NDCG swap gain in the predicted ranking.
    order_pred = np.argsort(-scores)
    rank_pred = np.empty(n, dtype=int)
    rank_pred[order_pred] = np.arange(1, n + 1)
    discount = 1.0 / np.log2(rank_pred + 1)
    # Why we weight BOTH sides of each pair (and the caveat).
    #
    # Weighting only the clicked side (1/p_i) is biased for the (clicked,
    # unclicked) preference: the "unclicked" status of j is itself gated by
    # j's examination propensity p_j. For two equally relevant docs at p=1
    # and p=0.5, the p=0.5 doc is unclicked half the time *purely because it
    # was not examined*, and a 1/p_i-only objective reads that as evidence
    # that i is preferred. Weighting the pair by 1/(p_i · p_j) rescales the
    # unclicked-side imbalance toward neutrality, but does **not** eliminate
    # it: an exactly unbiased IPS estimator for pairwise preference under the
    # examination hypothesis is intractable, because the "unclick" event
    # conflates not-examined and examined-but-not-relevant. Dual-propensity
    # is a widely-used practical mitigation (see Hu et al. 2019 "Unbiased
    # LambdaMART" and Agarwal et al. 2019's counterfactual LTR framework);
    # SNIPS self-normalisation (exercise-05) and doubly-robust estimators
    # recover the remaining bias with lower variance. Document the choice in
    # the writeup — do not claim exact unbiasedness.
    for i in I:
        for j in J:
            s_ij = scores[i] - scores[j]
            sigmoid = 1.0 / (1.0 + np.exp(s_ij))  # = P(j > i)
            delta_ndcg = abs(discount[i] - discount[j])  # |gain_i - gain_j|·|discount swap|; with binary gains, factor simplifies
            weight = inv_p_served[i] * inv_p_served[j]  # BOTH sides, never just clicked
            lam = weight * sigmoid * delta_ndcg
            lambdas[i] += lam
            lambdas[j] -= lam
    return lambdas
```

Three properties the review will check:

- **Propensity indexing.** Index by **served position**, not by
  predicted rank, and align 1-indexed positions with the length-K
  `p_hat` returned by exercise-03 by using `propensities[positions - 1]`.
  Indexing with `positions` directly shifts every weight by one and
  raises `IndexError` on position K.
- **Reweight both sides of the pair.** Dividing only the clicked
  doc by `1/p_i` leaves the pair biased, because the non-clicked
  doc's status also depends on its own examination propensity:
  with two equally relevant docs at positions with `p=1` and
  `p=0.5`, only-clicked IPS produces a spurious preference for the
  top position. Weight the pair by `1/(p_i · p_j)` (equivalently:
  weight both sides of the pair). This dual-propensity weighting
  is a mitigation, not an exact correction — the writeup must say
  so and point to SNIPS/DR (exercise-05) for the lower-bias
  alternative.
- **No weight explosion at low propensity.** `p_k` for `k = 10`
  can be ~0.1–0.2; a bug in exercise-03 can push it to ~0.01,
  making `1/p_k ≈ 100` and swamping the batch. Clip at a stated
  floor (e.g., `max(p_k, 0.05)` corresponds to SNIPS-style
  variance control; log the clip rate) or switch to **SNIPS** (see
  [exercise-05](../exercise-05-snips-and-doubly-robust-off-policy-estimators-on-kuairec/SOLUTION.md)).

### 2.2 Semi-synthetic LTR corpus

You cannot verify IPS with real clicks alone (there is no ground
truth). The standard setup, following Joachims et al. (2017), is:

1. Take an LTR corpus with **graded relevance labels** (MSLR,
   Yahoo! LTR).
2. **Generate synthetic clicks** by sampling `click ~ Bernoulli(p_k
   · r(q, d))` for each `(q, d, k)` where `r(q, d) = (2^rel - 1) /
   (2^max_rel - 1)`.
3. Train the ranker on the **synthetic clicks** (hiding the
   labels), reporting NDCG@10 on the **held-out label set** (not
   the clicks).
4. Compare IPS-weighted training vs non-reweighted training against
   the "full information" training that would see the labels
   directly — which is the oracle upper bound.

```python
# synth_clicks.py
import numpy as np

def generate_clicks(y_rel, served_positions, propensities, rng):
    """y_rel: graded labels of served docs (1-D array).
    served_positions: 1-indexed served rank of each doc.
    propensities: length-K vector from exercise-03's p_hat (index 0 = position 1).
    Returns a binary click vector.
    """
    r = (np.power(2.0, y_rel) - 1.0) / (np.power(2.0, y_rel.max()) - 1.0)
    # 1-indexed served position -> 0-indexed p_hat entry.
    p = propensities[served_positions - 1]
    return (rng.random(len(y_rel)) < (r * p)).astype(np.int8)
```

The served-position vector itself needs a "logging policy":
typically a weaker ranker (e.g., BM25) that produces the served
order that the clicks come from.

### 2.3 MF as treatments on MovieLens

For the second arm, use a standard MF model
`r̂(u, i) = μ + b_u + b_i + ⟨q_u, p_i⟩` and train with an
**IPS-reweighted MSE**:

```
L_IPS(θ) = Σ_{(u, i) observed} (1 / P̂(observed | u, i)) · (r̂_θ(u, i) − r_{u, i})²
```

The propensity model `P̂(observed | u, i)` is itself learned from
the data — typically a logistic regression on user/item features
(popularity, activity level) or a simple Naive Bayes model as in
Schnabel et al. (2016).

```python
# mf_ips.py
import numpy as np
import torch
import torch.nn as nn

class MF(nn.Module):
    def __init__(self, n_users, n_items, d=32):
        super().__init__()
        self.q = nn.Embedding(n_users, d)
        self.p = nn.Embedding(n_items, d)
        self.bu = nn.Embedding(n_users, 1)
        self.bi = nn.Embedding(n_items, 1)
        self.mu = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.q.weight, std=0.1); nn.init.normal_(self.p.weight, std=0.1)
        nn.init.zeros_(self.bu.weight); nn.init.zeros_(self.bi.weight)

    def forward(self, u, i):
        return (self.mu + self.bu(u).squeeze(-1) + self.bi(i).squeeze(-1)
                + (self.q(u) * self.p(i)).sum(-1))


def ips_mse(pred, target, propensity, clip=0.05):
    w = 1.0 / torch.clamp(propensity, min=clip)
    return (w * (pred - target) ** 2).mean()  # IPS estimator (normalise by |D|)


def snips_mse(pred, target, propensity, clip=0.05):
    w = 1.0 / torch.clamp(propensity, min=clip)
    return (w * (pred - target) ** 2).sum() / w.sum()  # SNIPS estimator
```

The propensity model: a Naive Bayes classifier of `P(observed | u,
i)` using user/item popularity features. Schnabel et al. §4.1
details this; the reference implementation they published
accompanies the paper.

### 2.4 Evaluation harness

For IPS-LTR: evaluate NDCG@10 on the **label set** of the held-out
queries, scored by the trained ranker. Three runs on the same
train/test split:

| Run    | Train signal | Weighting            |
|--------|--------------|----------------------|
| Naïve  | Clicks       | 1 (no reweighting)   |
| IPS    | Clicks       | `1 / p̂_k` (clipped) |
| Oracle | Labels       | n/a                  |

For MF-as-treatments on MovieLens: use the **MovieLens 100K
MNAR-free test slice** that Schnabel et al. constructed — a random
sample where users were asked to rate uniformly-sampled items,
which breaks the MNAR correlation and gives an unbiased ground
truth.

## 3. Validation steps

1. **Oracle upper bound established first.** Train a ranker on the
   full labels (ignore clicks) and report NDCG@10. The IPS-trained
   model should approach this bound; the naïve one should not.
   Without the oracle, "IPS beats naïve" could mean anything.
2. **Propensity vector sanity-checked.** `p̂_1 = 1`, `p̂_k ∈ (0, 1]`,
   monotone decreasing over the range you measured. Pulled from
   exercise-03; see §3.3 there.
3. **Clipping rate logged.** `% of training examples where
   1 / p_k > 1 / clip_floor`. A clip rate above ~5 % suggests the
   propensity model is too sharp at the tails and the IPS estimator
   is being effectively replaced by a thresholded one — switch to
   SNIPS or widen the clip floor.
4. **Both sides of each pair carry inverse-propensity weight.**
   Unit-test `ips_lambdarank_grad` with two equally-labelled docs
   served at propensities `p=1` and `p=0.5`, synthesising clicks
   under the examination model. The clicked-only weighting
   (`weight = inv_p_served[i]`) returns a lambda asymmetry that
   favours the top position; the dual-propensity weighting
   (`weight = inv_p_served[i] * inv_p_served[j]`) returns a
   materially smaller asymmetry. A regression to clicked-only
   shows up here even when NDCG differences look like noise.
5. **Propensity-weighted empirical loss at eval.** Compute the IPS
   estimator of the test-set loss (not just the metric). If it
   diverges from the plain test-set loss, the biased data's loss
   is not a good approximation of the true loss — which is
   precisely the condition under which IPS helps.
6. **Sensitivity analysis.** Perturb the propensity vector by ±10 %
   and retrain; report how the NDCG shifts. A reliable IPS result
   is one that moves within a small band. A result that flips
   under 10 % propensity perturbation is not robust and cannot be
   claimed as "unbiased."
7. **For MF**: the MNAR-free test slice is used, and it is kept
   separate from the biased training observations. A classic bug
   is to evaluate on a random 10 % of the observed entries, which
   is still MNAR.
8. **For MF**: the propensity model is trained on a disjoint set
   from the outcome labels (observation indicator vs rating).
   Using the same data for both introduces bias in the propensity
   estimate that then enters the reweighted loss.
9. **No propensity leakage.** The propensity model does not see
   the outcome (click, rating); it predicts *whether the entry is
   observed*, from features that exist pre-interaction.
10. **Result statement includes the "if propensities are correct"
    caveat.** The headline cannot be "IPS beats naïve by 0.0X" — it
    must be "IPS beats naïve by 0.0X **given propensities were
    estimated on a randomised intervention (exercise-03)** with CI
    width ≤ Y."

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| IPS-LTR: pairwise LambdaRank with per-click inverse-propensity weight | Loss unweighted or wrong formulation | Weight applied, index wrong | Weight indexed by served position; clipped; clip rate logged |
| Semi-synthetic clicks for IPS-LTR | Not generated | Generated but not from `r · p` | Synthetic clicks via `r · p`; logging policy stated |
| MF-as-treatments: IPS-MSE on MovieLens | Plain MSE only | IPS-MSE, no SNIPS | IPS-MSE **and** SNIPS; results on MNAR-free eval |
| Propensity vector consumed, not hard-coded | Hard-coded | Consumed, anchor not checked | Consumed from exercise-03 with CI; `p̂_1 = 1` asserted |
| Oracle baseline computed | Missing | Computed but not compared | Oracle, IPS, naïve on same split; gap reported |
| Clip floor / variance control stated | None | Clip floor undocumented | Clip floor documented; alternative SNIPS run shown |
| Sensitivity to propensity error | Not checked | Mentioned | ±10 % perturbation run and reported |
| Separation of propensity training from outcome training | Combined | Partial | Fully disjoint datasets; verified by assertion |
| Conclusion with explicit "if propensities correct" caveat | Bare delta | Caveat implied | Explicit conditional statement in writeup |

A reference-quality submission scores **≥ 14/18** with no zero rows.

## 5. Common mistakes

- **Weighting only the clicked side of a pair.** The naïve IPS-LTR
  formulation that multiplies a `(clicked, unclicked)` pair's
  gradient by `1 / p_i` (clicked) and leaves `j` (unclicked) at
  weight 1 is not unbiased for the pairwise preference: whether
  `j` is unclicked is itself gated by `p_j`, so a doc at a
  low-propensity served position counts as "unclicked" partly
  because it was not examined. Use the dual-propensity weight
  `1 / (p_i · p_j)` (Hu et al. 2019, "Unbiased LambdaMART";
  Agarwal et al. 2019 counterfactual-LTR framework) — applying
  the inverse propensity to **both** sides of the pair. This is a
  practical mitigation rather than an exact correction; the
  `(clicked, unclicked)` event still conflates not-examined with
  examined-but-not-relevant, so follow it with SNIPS or DR
  (exercise-05) when the residual bias matters.
- **Using predicted rank for propensity lookup.** `p_k` is a
  property of the **served** list (the list the click was collected
  under), not the ranked list the model currently predicts. Using
  the predicted rank to index propensities makes the loss
  self-referential and breaks training.
- **No clipping / no SNIPS.** IPS variance scales with
  `max(1 / p)²`. With `p_k = 0.05` the variance scales by ~400.
  Without clipping or self-normalisation (SNIPS), one or two
  improbable clicks dominate the gradient. Clip, and log the clip
  rate.
- **Evaluating on biased test clicks.** Clicks are biased at test
  time too. An NDCG computed on clicks instead of labels is itself
  biased; any method that games clicks (predicting the logging
  policy) wins on biased eval.
- **Random 10 % holdout on MNAR data.** The train/test split must
  break the MNAR coupling. On MovieLens, use the MNAR-free sample
  Schnabel et al. constructed (or equivalent uniformly-sampled
  ratings); don't split the main matrix at random.
- **Learning the propensity on the outcome labels.** The
  propensity `P(observed | u, i)` should be learned from features
  that exist independently of the outcome. Using the rating as a
  feature of the propensity model introduces a dependency that
  then zeros out the IPS reweighting of that same rating.
- **Claiming IPS "fixes bias" without verifying propensities.**
  IPS is unbiased *if the propensity model is correct*. With a
  bad propensity model, IPS can be worse than the naïve baseline.
  The ±10 % sensitivity check is the minimum due diligence.
- **Ignoring the `p_1 = 1` anchor.** Exercise-03 anchors at
  position 1; downstream code that does not respect this will see
  all propensities too small by a constant factor and all weights
  too large by its inverse.

## 6. References

- **Joachims, T., Swaminathan, A., Schnabel, T. "Unbiased
  Learning-to-Rank with Biased Feedback."** WSDM 2017. The
  IPS-LTR foundation this exercise implements.
  <https://dl.acm.org/doi/10.1145/3018661.3018699>
- **Schnabel, T., Swaminathan, A., Singh, A., Chandak, N.,
  Joachims, T. "Recommendations as Treatments: Debiasing Learning
  and Evaluation."** ICML 2016. The MF-with-propensity arm.
  <https://proceedings.mlr.press/v48/schnabel16.html>
- **Agarwal, A., Takatsu, K., Zaitsev, I., Joachims, T. "A General
  Framework for Counterfactual Learning-to-Rank."** SIGIR 2019.
  Extends IPS-LTR to arbitrary ranker losses, including listwise.
  <https://dl.acm.org/doi/10.1145/3331184.3331202>
- **Oosterhuis, H. "Doubly Robust Estimation for Correcting
  Position Bias in Click Feedback for Unbiased Learning to
  Rank."** ACM Trans. Info. Syst. 2023. The DR counterpart to
  IPS-LTR used in exercise-05.
  <https://dl.acm.org/doi/10.1145/3569453>
- **Swaminathan, A., Joachims, T. "Counterfactual Risk
  Minimization: Learning from Logged Bandit Feedback."** ICML
  2015. Theoretical basis for CRM with SNIPS used in exercise-05.
  <https://proceedings.mlr.press/v37/swaminathan15.html>
- **MovieLens datasets.** <https://grouplens.org/datasets/movielens/>
- **OWASP Machine Learning Security Top 10** — ML02 Data
  Poisoning: a biased click log is already a data quality risk;
  crafted click patterns can skew the learned propensity model and
  therefore the reweighted loss.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — "Poison Training Data" and "Manipulate ML
  Model" are the techniques to cite when discussing attacks on
  propensity-weighted learning.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework** — the Measure function's
  emphasis on *robustness* is what the ±10 % propensity
  sensitivity analysis maps to; the Manage function covers
  deciding whether to ship IPS-trained models in production.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-107 [exercise-03 — Position-Bias Estimation](../exercise-03-position-bias-estimation-with-randomised-swap-intervention/SOLUTION.md) — upstream producer of the `p̂_k` vector consumed here.
- Mod-107 [exercise-05 — SNIPS and Doubly Robust on KuaiRec](../exercise-05-snips-and-doubly-robust-off-policy-estimators-on-kuairec/SOLUTION.md) — SNIPS and DR estimators that this exercise's IPS motivates.
- Mod-102 [classical recsys foundations](../../mod-102-recsys-classical-foundations/README.md) — baseline MF model; this exercise adds the IPS-reweighted loss on top.
