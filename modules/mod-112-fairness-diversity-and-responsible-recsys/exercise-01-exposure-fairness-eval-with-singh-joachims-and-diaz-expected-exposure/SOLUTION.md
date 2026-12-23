# exercise-01 — Exposure Fairness Eval with Singh-Joachims and Diaz Expected Exposure — Reference Solution

## 1. Solution overview

"Exposure" is the attention a ranked recommendation gets from a
user. On the vast majority of user-facing recsys surfaces, the
distribution of attention over positions is steep — the top slot
gets most clicks, position 2 gets a fraction of that, and the long
tail gets almost none. Any ranking policy therefore allocates a
scarce resource (user attention) across items or producers. An
**exposure-fairness evaluation** is the offline step that measures
whether that allocation is proportionate to merit, or whether a
protected group systematically receives less exposure than its
relevance warrants.

Two formalisms define the deliverable:

1. **Singh & Joachims (2018), "Fairness of Exposure in Rankings."**
   For a *group fairness* notion, define a per-group exposure
   given a stochastic ranking policy and a position-bias vector
   `v = (v_1, …, v_K)` (geometric or log-harmonic). The policy is
   fair under *demographic parity of exposure* if each group's
   exposure matches its share of items, under *disparate treatment*
   if each group's exposure matches its share of relevance mass,
   and under *disparate impact* if each group's click-through
   matches its share of relevance. Singh-Joachims reformulates
   fair ranking as a linear program over doubly-stochastic
   ranking matrices with a fairness constraint.
2. **Diaz, Mitra, Ekstrand, Biega (2020), "Evaluating Stochastic
   Rankings with Expected Exposure Metrics."** For an *individual*
   / per-item notion of fair exposure that works with arbitrary
   relevance labels (not only binary groups), define the expected
   exposure vector `ε(π)` over a stochastic policy `π`, and the
   target exposure vector `ε*` derived from a "principled" target
   (e.g. exposure proportional to relevance). The headline metric
   is **Expected Exposure Loss (EEL)** `‖ε(π) − ε*‖²` and its
   decomposition into **Disparity (EE-D)** and **Relevance (EE-R)**.

A reference-quality submission produces:

1. A small **evaluation harness** that computes, for a dataset of
   `(query, items, relevance, group)` and a ranking policy, the
   position-bias-weighted exposure of each item and each group.
2. The **Singh-Joachims group disparity** metrics (demographic
   parity, disparate treatment, disparate impact) with their LP
   formulation spelled out and a worked numerical example.
3. The **Diaz expected-exposure metrics** EEL, EE-D, EE-R on a
   stochastic policy constructed by *Plackett-Luce* sampling or
   mixing of deterministic rankings.
4. A **reporting template** that explains how to read the numbers
   and what counts as a regression.

Related solutions:

- [exercise-02 — MMR and DPP diversification reranker](../exercise-02-mmr-and-dpp-diversification-reranker/SOLUTION.md)
  — a complementary diversification lever that moves exposure.
- [exercise-03 — Steck calibrated recommendations](../exercise-03-steck-calibrated-recommendations-reproduction/SOLUTION.md)
  — the user-side analogue (calibration of genre exposure in the
  slate).
- [exercise-05 — Popularity / selection-bias IPS](../exercise-05-popularity-and-selection-bias-debiasing-with-ips/SOLUTION.md)
  — the counterfactual estimator that lets us compare policies
  under the same logging distribution.
- [exercise-06 — DSA / EU AI Act obligation map](../exercise-06-dsa-and-eu-ai-act-recsys-obligation-to-engineering-artifact-map/SOLUTION.md)
  — the regulatory framing that often *requires* an exposure
  report.
- Mod-110 [exercise-01 — offline metric slate](../../mod-110-evaluation-and-online-experimentation/exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md)
  — fairness metrics are added to the slate, not run in isolation.
- Mod-107 [exercise-03 — position-bias estimation](../../mod-107-learning-to-rank-and-counterfactual-eval/exercise-03-position-bias-estimation-with-randomised-swap-intervention/SOLUTION.md)
  — the position-bias vector `v` the exposure metric uses.

## 2. Worked implementation

### 2.1 Notation and position-bias model

Fix a slate length `K`. A **position-bias vector** `v ∈ ℝ^K` maps
rank to attention; the two most common choices are:

- **Geometric** (click-models with patience `γ < 1`):
  `v_k = γ^(k-1)`.
- **Log-harmonic** (as in DCG's discount):
  `v_k = 1 / log2(k + 1)`.

Pick one and document it; **the exposure numbers are not
comparable across different `v`**.

For a deterministic ranking `σ` of items `i ∈ I`, the exposure of
item `i` is `exposure(i; σ) = v_{σ(i)}` if `i` is in the top-K
slate, 0 otherwise. For a stochastic policy `π` (a distribution
over rankings), the **expected exposure** is

```
ε_i(π) = Σ_{σ} π(σ) · v_{σ(i)}        (Diaz et al., 2020, Eq. 1)
```

For a group `g ⊆ I` under group fairness, the exposure is just
the sum over its members:

```
Exposure(g) = Σ_{i ∈ g} ε_i(π)
Merit(g)    = Σ_{i ∈ g} rel_i          (sum of relevance labels)
```

### 2.2 Singh–Joachims disparity metrics

Three operational fairness constraints from Singh & Joachims
(2018):

| Name | Equation | Interpretation |
|---|---|---|
| **Demographic Parity (DP)** | `Exposure(g_0) / \|g_0\| = Exposure(g_1) / \|g_1\|` | Per-item exposure equal across groups, ignoring merit. |
| **Disparate Treatment (DTr)** | `Exposure(g_0) / Merit(g_0) = Exposure(g_1) / Merit(g_1)` | Exposure proportional to relevance mass. |
| **Disparate Impact (DImp)** | `CTR(g_0) / Merit(g_0) = CTR(g_1) / Merit(g_1)` | Clicks (exposure × utility) proportional to relevance. |

A single-number **exposure disparity** reads from DTr:

```
δ_DTr = | Exposure(g_0)/Merit(g_0) − Exposure(g_1)/Merit(g_1) |
```

Singh-Joachims formalises a **constrained LP**: optimise a
ranking-quality objective (DCG, utility) over doubly-stochastic
ranking matrices `P` subject to fairness constraints that are
linear in `P`. The matrix `P_{i,k}` is the marginal probability
that item `i` lands at position `k`; constraints are `Σ_k P_{i,k}
= 1`, `Σ_i P_{i,k} = 1`, `P_{i,k} ≥ 0`, plus the fairness term
written as `A · P · v = b` (DP, DTr, or DImp). Birkhoff-von
Neumann then decomposes `P` into a convex combination of
permutation matrices, which is a **stochastic policy that samples
deterministic rankings**. The reference solution does not ship the
LP solver; it ships the **metrics** and a baseline stochastic
policy you can plug any LP output into.

### 2.3 Diaz expected-exposure metrics

For an "ideal" target vector `ε*` (one natural choice: proportional
to relevance, rescaled to have the same total exposure mass), the
**Expected Exposure Loss** is

```
EEL(π) = ‖ ε(π) − ε* ‖²
```

Diaz et al. decompose EEL into two orthogonal components. Writing
`ε = ε(π)`:

```
EE-D(π) = ‖ ε ‖²             (disparity: concentration of exposure)
EE-R(π) = ⟨ ε, ε* ⟩          (relevance: alignment with target)
EEL(π)  = EE-D − 2·EE-R + ‖ε*‖²
```

EE-D measures **how unequal** the exposure is; EE-R measures
**how well** that exposure lands on relevant items. A policy can
trade them off — a stochastic shuffle has low EE-D but also low
EE-R; a greedy argmax has high EE-R but also high EE-D.

### 2.4 Reference harness

The harness is a single module with the metrics above, plus a
Plackett-Luce sampler for building `π` from a score vector so the
expected-exposure math is not vacuous.

```python
# fairness/exposure.py
from __future__ import annotations

import numpy as np

# ---------- position-bias vectors ----------

def geometric_bias(K: int, gamma: float = 0.6) -> np.ndarray:
    """Position bias v_k = gamma^(k-1), k = 1..K."""
    return gamma ** np.arange(K)


def log_bias(K: int) -> np.ndarray:
    """DCG-style bias v_k = 1 / log2(k + 1), k = 1..K."""
    return 1.0 / np.log2(np.arange(K) + 2)


# ---------- stochastic policy via Plackett-Luce ----------

def sample_plackett_luce(scores: np.ndarray, K: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a single top-K permutation from a Plackett-Luce model.

    Items are drawn without replacement with probability proportional
    to exp(scores). This is the canonical stochastic ranker used in
    expected-exposure evaluation when the LP policy is not available.
    """
    n = scores.shape[0]
    assert K <= n
    probs = np.exp(scores - scores.max())
    perm = np.empty(K, dtype=np.int64)
    remaining = np.arange(n)
    for k in range(K):
        p = probs[remaining] / probs[remaining].sum()
        pick = rng.choice(remaining.shape[0], p=p)
        perm[k] = remaining[pick]
        remaining = np.delete(remaining, pick)
    return perm


def expected_exposure(scores: np.ndarray, v: np.ndarray, n_samples: int = 10_000, seed: int = 0) -> np.ndarray:
    """Monte-Carlo estimate of ε_i(π) for a Plackett-Luce policy."""
    rng = np.random.default_rng(seed)
    n = scores.shape[0]
    K = v.shape[0]
    eps = np.zeros(n)
    for _ in range(n_samples):
        perm = sample_plackett_luce(scores, K, rng)
        eps[perm] += v
    return eps / n_samples


# ---------- group-fairness metrics (Singh & Joachims) ----------

def group_exposure(eps: np.ndarray, groups: np.ndarray, g: int) -> float:
    return float(eps[groups == g].sum())


def disparate_treatment(eps: np.ndarray, rel: np.ndarray, groups: np.ndarray) -> dict:
    """Return per-group exposure/merit and the DTr gap.

    A group with zero merit has an undefined exposure/merit ratio. If
    its exposure is also zero the group is degenerate and omitted from
    the gap; if its exposure is positive the ratio is infinite and the
    gap is reported as ``inf`` — exposure allocated to a zero-merit
    group is a fairness violation, not a case to silently drop.
    """
    out = {}
    for g in np.unique(groups):
        mask = groups == g
        merit = float(rel[mask].sum())
        exp_g = float(eps[mask].sum())
        if merit > 0:
            ratio = exp_g / merit
        else:
            ratio = np.inf if exp_g > 0 else np.nan
        out[int(g)] = {"exposure": exp_g, "merit": merit, "ratio": ratio}
    ratios = [v["ratio"] for v in out.values() if not np.isnan(v["ratio"])]
    if not ratios:
        out["gap"] = 0.0
    elif any(np.isinf(r) for r in ratios):
        out["gap"] = float("inf")
    else:
        out["gap"] = max(ratios) - min(ratios)
    return out


def demographic_parity(eps: np.ndarray, groups: np.ndarray) -> dict:
    """Per-item exposure equality — ignores merit."""
    out = {}
    for g in np.unique(groups):
        mask = groups == g
        out[int(g)] = float(eps[mask].sum()) / max(int(mask.sum()), 1)
    out["gap"] = max(out.values()) - min(out.values())
    return out


# ---------- individual expected-exposure metrics (Diaz et al.) ----------

def exposure_target_proportional_to_relevance(rel: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Target ε* with total mass equal to sum(v) and shape proportional to rel."""
    total = float(v.sum())
    mass = rel.sum()
    if mass <= 0:
        return np.zeros_like(rel, dtype=float)
    return total * rel / mass


def eel_decomposition(eps: np.ndarray, eps_target: np.ndarray) -> dict:
    """EEL = EE-D − 2·EE-R + ‖ε*‖²."""
    ee_d = float((eps ** 2).sum())
    ee_r = float((eps * eps_target).sum())
    eel = float(((eps - eps_target) ** 2).sum())
    return {"EEL": eel, "EE-D": ee_d, "EE-R": ee_r, "||eps*||^2": float((eps_target ** 2).sum())}
```

### 2.5 Worked numerical example

A tiny dataset — four items, two groups, binary relevance, slate
of `K=4`, log-harmonic bias.

```python
import numpy as np
from fairness.exposure import (
    log_bias, expected_exposure, disparate_treatment,
    demographic_parity, exposure_target_proportional_to_relevance,
    eel_decomposition,
)

# items 0,1 in group A; items 2,3 in group B
groups = np.array([0, 0, 1, 1])
rel    = np.array([1.0, 1.0, 1.0, 1.0])  # equal merit across groups

# ranker scores: strong preference for group A
scores_biased = np.array([5.0, 4.0, 1.0, 0.5])
scores_fair   = np.array([2.1, 2.0, 1.9, 1.8])

v = log_bias(4)

eps_b = expected_exposure(scores_biased, v, n_samples=50_000, seed=1)
eps_f = expected_exposure(scores_fair,   v, n_samples=50_000, seed=1)

print("Biased DP", demographic_parity(eps_b, groups))
print("Fair   DP", demographic_parity(eps_f, groups))
print("Biased DTr", disparate_treatment(eps_b, rel, groups))
print("Fair   DTr", disparate_treatment(eps_f, rel, groups))

target = exposure_target_proportional_to_relevance(rel, v)
print("Biased EEL", eel_decomposition(eps_b, target))
print("Fair   EEL", eel_decomposition(eps_f, target))
```

Expected behaviour when run:

- The **biased** policy concentrates exposure on group A — its
  `DP` gap and `DTr` gap are large, and its `EE-D` is high while
  `EEL` is large despite reasonable `EE-R`.
- The **fair** policy's expected exposure is nearly uniform —
  `DP` gap near zero, `DTr` gap near zero, `EE-D` near its
  minimum, `EEL` small.

The exercise's deliverable requires the same table for the
submitter's own dataset and policy, with the exact `v` and
`n_samples` reported.

### 2.6 Reporting template

The output is a one-page report that an auditor can read without
re-reading the code.

```markdown
# Exposure-fairness report (<policy>, <dataset>, <date>)

## Setup
- Position bias: log-harmonic, v_k = 1/log2(k+1), K=10
- Policy: Plackett-Luce sampling of ranker scores (version <v>)
- Samples per query: 10,000
- Protected attribute: <group definition, source, reviewers>
- Target exposure ε*: proportional to relevance (Diaz convention)

## Group fairness (Singh & Joachims, 2018)
| Metric | Group A | Group B | Gap |
|---|---|---|---|
| Exposure share | … | … | … |
| Merit share | … | … | — |
| DTr ratio (exposure/merit) | … | … | … |
| DP per-item | … | … | … |

## Individual fairness (Diaz et al., 2020)
| Metric | Value | 95 % CI (bootstrap) |
|---|---|---|
| EEL | … | … |
| EE-D | … | … |
| EE-R | … | … |

## Interpretation and action
- <plain-language summary: which group is under-exposed, by how much,
  whether the gap exceeds the regression threshold set in the metric slate>
- <Action: nothing / rerank / retrain / escalate>
```

The CI column is from a **bootstrap over queries**, not over
Plackett-Luce samples — the dominant source of variance is query
sampling, not the Monte Carlo of the policy.

### 2.7 How this plugs into the broader eval

Fairness metrics are added to the evaluation slate, **not** run
as a standalone pass. The slate contains utility (NDCG, HR@K),
diversity ([exercise-02](../exercise-02-mmr-and-dpp-diversification-reranker/SOLUTION.md)),
calibration ([exercise-03](../exercise-03-steck-calibrated-recommendations-reproduction/SOLUTION.md)),
and exposure fairness together, and a change is a regression only
if **the slate** regresses — not just one dimension. See mod-110
[exercise-01](../../mod-110-evaluation-and-online-experimentation/exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md).

## 3. Validation steps

1. **Unit test on uniform-score policy.** With a flat score vector
   and equal-size groups, `demographic_parity` and
   `disparate_treatment` must both have gap ≈ 0 up to Monte-Carlo
   noise, and `EE-D` must equal the minimum attainable disparity
   for that `v`.
2. **Unit test on single-item concentration.** With all mass on one
   item, that item's expected exposure must equal `sum(v)`; all
   others must be 0.
3. **Position-bias sensitivity.** Re-run with a steeper `v`
   (`γ=0.4` vs `γ=0.8`). Gaps should widen under steeper bias
   — the fairness problem is proportional to how concentrated
   attention is on the top.
4. **CI comes from the right level of resampling.** Bootstrapping
   over the Plackett-Luce samples (wrong) will give tiny CIs that
   hide between-query variance. Bootstrapping over queries (right)
   produces CIs that widen for small evaluation sets.
5. **Reproduce a published value.** On a small open benchmark
   (e.g. TREC Fair Ranking topics or MovieLens with a declared
   group attribute), the computed Singh-Joachims `DTr` matches
   the published value for the same policy within rounding.
6. **Target `ε*` is documented.** "Proportional to relevance" is
   one choice; "equal across groups" is another. The report must
   name its target and its justification.
7. **Protected attribute lineage.** The group labels must be
   traceable to a source (dataset field, external join, synthetic
   for testing). A silent attribute is not audit-ready.
8. **Fairness metric is in the slate, not a side channel.** The
   same CI format, regression threshold, and sign-off that gates
   NDCG now gates `DTr` and `EEL`.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Position-bias vector choice declared and justified | Not stated | Stated, no justification | Stated + per-surface justification + sensitivity analysis |
| Singh-Joachims DP / DTr / DImp computed | None | One of the three | All three + gap definition |
| Diaz EEL / EE-D / EE-R computed | None | EEL only | All three with decomposition |
| Stochastic-policy construction (Plackett-Luce or LP mix) | Deterministic ranker only | Plackett-Luce without `n_samples` reported | PL with reported samples and per-query seeds |
| Target ε* defined and defended | Not defined | Hard-coded | Principled target + sensitivity to choice |
| Group definition and lineage | Implicit | Named group | Named group + source + reviewers |
| CI method | None | Point estimate | Query-level bootstrap with reported reps |
| Integration with offline metric slate | Standalone | Mentioned | Added to slate with regression threshold |
| Position-bias sensitivity shown | No | One vector | Two vectors with a note on robustness |
| Reporting template | Numbers only | Table | Full template with interpretation and action |

A reference-quality submission scores **≥ 14/20** with no zero
rows.

## 5. Common mistakes

- **Using NDCG's discount as the position-bias vector when the
  surface's actual click curve is geometric.** NDCG's discount is
  an evaluation choice; `v` is a *model of attention*. Measure
  the actual position bias (see mod-107
  [exercise-03](../../mod-107-learning-to-rank-and-counterfactual-eval/exercise-03-position-bias-estimation-with-randomised-swap-intervention/SOLUTION.md))
  or report sensitivity to the choice.
- **Evaluating a deterministic ranker with expected-exposure
  metrics.** `ε(π)` collapses to one-hot on the top-K items; the
  Diaz decomposition is degenerate. Either expand to a stochastic
  policy (Plackett-Luce) or use the Singh-Joachims group metrics,
  which are defined on marginals the deterministic ranker
  already induces across queries.
- **Bootstrapping over Plackett-Luce samples.** Produces a CI that
  measures Monte-Carlo noise, not statistical uncertainty.
  Bootstrap over **queries** (the independent sampling unit).
- **Defining the protected group with a free-text column.**
  Inconsistent labels ("LatinX" vs "Latinx" vs "Hispanic") make
  the gap unmeaningful. Pin the group definition to a code list,
  document the mapping, and keep it versioned.
- **Treating "equal exposure" as the only fair target.** Demographic
  parity is only one of the three Singh-Joachims choices and often
  not the right one for merit-heterogeneous groups. Report DP and
  DTr side by side.
- **Comparing fairness numbers across different `v`.** The
  denominator changes, so the gap changes. Pin `v` for comparisons.
- **Treating a within-noise gap as a finding.** Without a CI the
  "gap" may be entirely sampling error. Always pair point
  estimates with CIs and declare a regression threshold.
- **Running fairness as a separate deck that never blocks a
  launch.** Fairness regressions that are not in the launch gate
  will not be fixed. Put the metric in the slate, give it a
  threshold, and give the threshold an owner.

## 6. References

- **Singh, A., Joachims, T.** "Fairness of Exposure in Rankings."
  *KDD 2018.* The LP formulation of fair ranking over doubly-
  stochastic matrices and the DP / DTr / DImp disparity metrics.
  <https://arxiv.org/abs/1802.07281>
- **Diaz, F., Mitra, B., Ekstrand, M. D., Biega, A. J., Carterette,
  B.** "Evaluating Stochastic Rankings with Expected Exposure."
  *CIKM 2020.* The EEL = EE-D − 2·EE-R + ‖ε*‖² decomposition that
  this harness implements. <https://arxiv.org/abs/2004.13157>
- **Biega, A. J., Gummadi, K. P., Weikum, G.** "Equity of Attention."
  *SIGIR 2018.* The amortised-fairness framing that motivates
  measuring exposure as a resource. <https://doi.org/10.1145/3209978.3210063>
- **TREC Fair Ranking Track overview papers** (2019–2022). The
  canonical benchmark for group and individual exposure
  evaluation. <https://fair-trec.github.io/>
- **OWASP Machine Learning Security Top 10.** `ML04 Membership
  Inference Attack` — a fairness report that publishes group
  attributes per query can leak attributes at the user level;
  aggregate before publishing.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** `AML.T0024 Exfiltration via ML Inference API`
  — exposure metrics computed from logs are a privacy surface;
  sanitise the publication pipeline.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** The *Measure* function's
  "measure AI risks and related impacts, including for
  marginalized groups" maps directly to the exposure report being
  a measured artefact attached to the model's release bundle.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-107 [exercise-03 — position-bias estimation](../../mod-107-learning-to-rank-and-counterfactual-eval/exercise-03-position-bias-estimation-with-randomised-swap-intervention/SOLUTION.md)
  — how to obtain the `v` used here.
- Mod-110 [exercise-01 — metric slate](../../mod-110-evaluation-and-online-experimentation/exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md)
  — the slate this fairness metric joins.
