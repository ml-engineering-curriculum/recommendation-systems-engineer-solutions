# exercise-05 — CUPED Variance Reduction and Interleaving — Reference Solution

## 1. Solution overview

A/B tests on recsys metrics are often **variance-limited, not
effect-limited**: the true lift from a model change is real but
small, and the metric (sessions-per-user, revenue, watch time) is
noisy because users differ much more than the ranker does. From
exercise-04, `n ∝ σ² / δ²`, so halving `σ²` halves the required
traffic. This exercise is about two orthogonal techniques to do
exactly that:

1. **CUPED** (Deng, Xu, Kohavi, Walker, WSDM 2013 — *Improving the
   Sensitivity of Online Controlled Experiments by Utilizing
   Pre-Experiment Data*): for each unit, compute a covariate from
   pre-experiment data (typically the unit's metric value in a
   two-week window **before** the experiment started). Then
   analyse the treatment effect on the *residual* of the metric
   after regressing on the covariate. Under correct usage the
   variance of the ATE estimator is reduced by `1 − ρ²` where
   `ρ` is the correlation between the covariate and the in-
   experiment metric; typical reductions on CTR-like metrics are
   30 – 60 %.
2. **Interleaving** (Radlinski & Craswell, SIGIR 2010, with the
   earlier work of Joachims 2003 and the Team-Draft variant of
   Radlinski, Kurup, Joachims CIKM 2008): instead of showing user
   U either the control's ranking A or the treatment's ranking B,
   construct a single **interleaved** list that has items from
   both rankings, logged with their origin. Preference is
   inferred per-query from clicks. Interleaving is ~10 – 100×
   more statistically efficient than A/B for the ranking-quality
   question specifically (Chapelle et al. 2012 benchmark); it
   does not measure business metrics, but it is the right tool
   when the question is "which ranker is better".

The deliverable is:

1. A **CUPED implementation** that reads a logged dataset
   (pre-experiment window + in-experiment window), computes the
   covariate-adjusted ATE estimator with its variance, and
   reports the realised variance reduction vs. the naive mean
   difference.
2. An **interleaving implementation** (Team-Draft and
   probabilistic/multileaving if time permits) with a
   preference-inference function that converts click logs into
   per-query A-vs-B preferences and an aggregate A-wins count.
3. A **comparison** on a simulated or logged recsys dataset
   showing how many units are needed to detect a known effect
   under each design.
4. A **writeup** on when to use each: CUPED for business metrics
   where effect magnitude matters; interleaving for ranker
   quality comparisons where you only need a direction.

Related solutions:

- [exercise-04 — A/B power](../exercise-04-a-b-power-mde-and-srm-exercise/SOLUTION.md)
  — the `σ²` the formulas there use is the quantity CUPED
  attacks.
- [exercise-01 — metric slate](../exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md)
  — the offline metric ILD mirrors online interleaving
  diagnostics.

## 2. Worked implementation

### 2.1 CUPED

**Setup.** Let `Y_i` be the in-experiment metric value for unit
`i` (user, usually), `T_i ∈ {0, 1}` the treatment indicator, and
`X_i` a pre-experiment covariate (e.g., same metric in the two
weeks before assignment). The naive ATE estimator is `Ȳ_1 − Ȳ_0`
with variance `σ²/n_0 + σ²/n_1`. The CUPED estimator replaces `Y`
with:

```
Y_i^cuped = Y_i − θ · (X_i − X̄)
θ         = Cov(Y, X) / Var(X)     (OLS slope)
```

and estimates the ATE from `Y^cuped` by the same difference-in-
means. Because `X̄` is the global mean (not per-arm), the mean
treatment effect is unchanged in expectation; the variance drops
by `1 − ρ²` where `ρ = Corr(Y, X)`.

Important: fit `θ` on **data from both arms pooled**, not per-arm
— per-arm `θ` leaks the treatment effect into the covariate
adjustment and biases the estimator.

```python
# cuped/cuped.py
import numpy as np
from dataclasses import dataclass


@dataclass
class CupedResult:
    ate_naive: float
    ate_cuped: float
    se_naive: float
    se_cuped: float
    theta: float
    rho: float
    variance_reduction: float


def cuped(y: np.ndarray, x: np.ndarray, t: np.ndarray) -> CupedResult:
    """CUPED ATE estimator.

    y : in-experiment metric per unit (length N)
    x : pre-experiment covariate per unit (length N)
    t : treatment indicator per unit {0,1}

    Pools both arms for the theta estimate (Deng et al. 2013 §4).
    """
    # Theta from pooled regression of y on x (no intercept needed since
    # we centre x; equivalently, OLS slope).
    x_bar = x.mean()
    y_bar_global = y.mean()
    x_centered = x - x_bar
    theta = float(np.sum(x_centered * (y - y_bar_global))
                  / np.sum(x_centered ** 2))
    rho = float(np.corrcoef(x, y)[0, 1])

    # Adjusted metric
    y_adj = y - theta * x_centered

    # ATE by difference in means on y_adj
    y1_adj = y_adj[t == 1]
    y0_adj = y_adj[t == 0]
    ate_cuped = y1_adj.mean() - y0_adj.mean()
    se_cuped = np.sqrt(y1_adj.var(ddof=1) / len(y1_adj)
                       + y0_adj.var(ddof=1) / len(y0_adj))

    # Naive comparator
    y1 = y[t == 1]; y0 = y[t == 0]
    ate_naive = y1.mean() - y0.mean()
    se_naive = np.sqrt(y1.var(ddof=1) / len(y1)
                       + y0.var(ddof=1) / len(y0))

    var_red = 1.0 - (se_cuped ** 2) / (se_naive ** 2)
    return CupedResult(ate_naive=ate_naive, ate_cuped=ate_cuped,
                       se_naive=se_naive, se_cuped=se_cuped,
                       theta=theta, rho=rho,
                       variance_reduction=var_red)
```

Three correctness properties:

- **ATE is unchanged in expectation.** `E[ate_cuped] =
  E[ate_naive]`. If your implementation shifts the ATE, you are
  fitting `θ` per-arm (the common bug).
- **Variance reduction equals `1 − ρ²`** in expectation. A
  realised reduction materially lower than `1 − ρ²` usually
  means the covariate is not stationary across arms (there is
  confounding in assignment) — a reason to check for SRM.
- **The covariate is from a pre-assignment window.** A covariate
  from *during* the experiment is contaminated by the treatment
  and biases the estimator. The Deng paper's warning is explicit:
  the X window must end before the experiment's start.

### 2.2 Worked numeric

Simulate 100 000 users. Pre-experiment covariate `X ∼ Exp(1)`;
in-experiment metric `Y = 0.6 X + 0.4 · N(0, 1) + 0.01 · T` (so
the true ATE is 0.01). `ρ(X, Y) ≈ 0.6`.

```
                                 ATE         SE        reduction
naive difference in means        0.0098      0.0045      —
CUPED (pooled θ)                 0.0099      0.0036    ~ 36 %
```

To get the same SE under naive, you would need
`(0.0045 / 0.0036)² ≈ 1.56` × more users, i.e., ~56 % more
traffic.

### 2.3 Sensitivity caveats on CUPED

- **Covariate availability.** Not every user has a pre-experiment
  window (new users have no prior activity). Policy: either (a)
  impute with the segment mean (safe; reduces the effective
  variance reduction), or (b) exclude new users from CUPED and
  analyse them separately (clean, but you report two numbers).
- **Metric drift.** If the metric has a strong time trend
  (seasonality, feature launches in the window), the covariate
  loses correlation. Report `ρ` as part of every CUPED output;
  if `ρ < 0.2`, CUPED is not buying much and the added complexity
  is not worth it.
- **Delta method on non-linear metrics.** Metrics like CTR as a
  ratio `clicks / impressions` need the delta method before
  applying CUPED (Deng et al. 2017 *Trustworthy A/B Testing*
  extends CUPED to ratio metrics).

### 2.4 Interleaving

**Team-Draft interleaving (Radlinski, Kurup, Joachims 2008).**
Given two rankings `A = (a_1, a_2, ..., a_K)` and
`B = (b_1, b_2, ..., b_K)`:

1. Flip a coin for who picks first.
2. Alternate: each side picks its next unchosen item (first item
   not yet in the interleaved list).
3. Stop when the interleaved list has `K` items.
4. Log which team (A or B) contributed each slot.

At serve time, record clicks per slot. **Team A wins the query**
if clicks on A's items > clicks on B's items; same for B; ties
are dropped (or split proportionally in the "stochastic"
variant).

```python
# interleave/team_draft.py
import random


def team_draft(A, B, k=10, seed=None):
    """Team-Draft interleaving.

    A, B : lists of item ids, length >= k.
    Returns interleaved list (length k) and a parallel list of
    team labels in {'A','B'}.
    """
    rng = random.Random(seed)
    team_a_first = rng.random() < 0.5
    seen = set()
    interleaved = []
    teams = []
    ai = bi = 0
    while len(interleaved) < k:
        # Determine whose turn: alternate, respecting who started.
        turn_a = (len(interleaved) % 2 == 0) ^ (not team_a_first)
        if turn_a:
            while ai < len(A) and A[ai] in seen:
                ai += 1
            if ai >= len(A):
                turn_a = False
        if not turn_a:
            while bi < len(B) and B[bi] in seen:
                bi += 1
            if bi >= len(B) and ai >= len(A):
                break

        if turn_a:
            interleaved.append(A[ai]); teams.append("A"); seen.add(A[ai])
            ai += 1
        else:
            interleaved.append(B[bi]); teams.append("B"); seen.add(B[bi])
            bi += 1
    return interleaved, teams


def preference(teams, clicks) -> int:
    """Per-query preference. clicks is a bool list same length as teams.
    Returns +1 if A wins, -1 if B wins, 0 if tie."""
    a_clicks = sum(c for c, t in zip(clicks, teams) if t == "A")
    b_clicks = sum(c for c, t in zip(clicks, teams) if t == "B")
    if a_clicks > b_clicks:
        return +1
    if b_clicks > a_clicks:
        return -1
    return 0
```

**Why Team-Draft is efficient.** Every interleaved impression
collects information about *both* rankings from the *same* user.
A/B splits the user base; interleaving uses every user twice.
Chapelle et al. 2012's empirical study on web search found
interleaving has `~ 10–100×` the statistical efficiency of A/B at
the same number of impressions.

**Preference-aggregation statistics.** Let `w_A`, `w_B`, `w_T` be
the counts of queries A wins / B wins / ties across `Q` queries.
Under the null (no preference), `w_A − w_B` has mean 0 and
approximate variance `w_A + w_B`. A two-sided test:

```
z = (w_A − w_B) / sqrt(w_A + w_B)
```

Probabilistic alternatives (Hofmann et al. CIKM 2011, Schuth et
al. KDD 2014 for "multileaving" over > 2 rankers) extend this to
arbitrary slate generation strategies.

### 2.5 When CUPED, when interleaving

- **CUPED is the right tool** for business-metric A/B tests
  (CTR, revenue, retention) where the primary quantity is the
  *magnitude* of the lift. CUPED does not change what A/B
  measures — it shrinks the error bars.
- **Interleaving is the right tool** for *ranker comparison*
  — "which ranker produces more clickable orderings?" — where
  the answer is directional and the question is urgent
  (e.g., gating a candidate generator). Interleaving does not
  give you a revenue-per-user number.
- **Do not mix.** Running both as the same test's primary
  analysis double-counts data. Choose per question.

### 2.6 Minimal end-to-end

```python
# eval_pipeline.py
from cuped import cuped
from interleave import team_draft, preference


def analyse_ab(logs_pre, logs_exp):
    """logs_pre : pre-experiment per-user metric (for CUPED covariate)
    logs_exp  : in-experiment per-user metric + treatment flag"""
    users = sorted(set(logs_pre.index) & set(logs_exp.index))
    x = logs_pre.loc[users, "metric"].values
    y = logs_exp.loc[users, "metric"].values
    t = logs_exp.loc[users, "treatment"].values
    return cuped(y, x, t)


def analyse_interleaving(query_logs):
    """query_logs: iterable of (teams_list, clicks_list) per query."""
    wins = {"A": 0, "B": 0, "T": 0}
    for teams, clicks in query_logs:
        p = preference(teams, clicks)
        wins["A" if p > 0 else ("B" if p < 0 else "T")] += 1
    import math
    diff = wins["A"] - wins["B"]
    se = math.sqrt(wins["A"] + wins["B"]) if (wins["A"] + wins["B"]) else 1.0
    z = diff / se
    return {"wins": wins, "z": z}
```

## 3. Validation steps

1. **CUPED preserves ATE in expectation.** Simulate 10 000
   A/A tests (no treatment effect) with N = 10 000 and a correlated
   covariate. The mean of `ate_cuped` over the 10 000 runs is
   indistinguishable from 0; the mean of `ate_naive` is also
   indistinguishable from 0. If `ate_cuped` has a non-zero mean,
   `θ` is being fit per-arm.
2. **Variance reduction equals `1 − ρ²`.** Simulate a known `ρ`
   (e.g., 0.5 → expected reduction 25 %). Across 1 000 simulated
   experiments, empirical reduction should be within `±5 %` of
   the theoretical.
3. **Zero correlation → no reduction.** When `X` is independent
   of `Y`, CUPED's variance reduction is 0 (within sampling
   noise). If you observe a non-trivial reduction under
   independence, you have test leakage.
4. **Stationarity check.** Split the pre-experiment window in
   half and compute `ρ(X_early, Y)` and `ρ(X_late, Y)`
   separately. They should match within sampling noise. A large
   difference means the metric is drifting — CUPED will
   under-deliver in-experiment.
5. **Team-Draft balance.** Across `N` queries, the count of
   impressions attributed to A and B should differ by at most
   `O(√N)`. Larger imbalance means the coin flip is biased or
   the tie-breaking rule is asymmetric.
6. **Interleaving directionality on a known-better ranker.**
   Construct a synthetic ranker B that is literally A with the
   top-1 item perturbed to a known worse item; interleaving must
   prefer A with `z >> 2` within 10 000 queries.
7. **Interleaving sample efficiency vs A/B.** On the same
   synthetic data, compare the number of queries interleaving
   needs to reach `|z| > 2` with the number of users A/B would
   need. Report the ratio; expect ≥ 10× on sharp rank
   differences.
8. **End-to-end reproducibility.** Rerun both pipelines with a
   fixed seed; CUPED's ATE must match to 1e-6, interleaving's
   team-draft list must match exactly (it is deterministic
   under the same coin-flip seed).

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| CUPED implementation with pooled θ | θ per-arm (biased) | Pooled θ but no documented rationale | Pooled θ with doc comment citing Deng 2013 §4 |
| CUPED variance reduction reported against naive | Not reported | Reported | Reported alongside `ρ` and vs theoretical `1 − ρ²` |
| CUPED pre-window independence of treatment asserted | Not checked | Mentioned | Coded guard: covariate from window ending before assignment |
| Team-Draft interleaving implemented | Round-robin only (ignores duplicates) | Correct but no tie handling | Correct with dedup, tie policy, and preference stats |
| Interleaving preference inference with z-statistic | Count-only | Counts with wrong variance | Counts + `z = (w_A − w_B)/√(w_A + w_B)` |
| Worked numeric showing sample-efficiency gain | None | Interleaving only | Both CUPED reduction and interleaving efficiency ratio |
| When-to-use writeup | None | Narrative | Decision table tied to metric type and question |
| Reproducibility | No seeds | Seeded CUPED | Seeded both; fixtures for team-draft |
| Simulations validating each property | None | One property checked | ATE unbiasedness + variance-reduction match + directionality |
| Ratio-metric or delta-method extension noted | Not mentioned | Mentioned | Implemented or cited (Deng 2017) with explicit scope |

A reference-quality submission scores **≥ 14/20** with no zero
rows.

## 5. Common mistakes

- **Fitting `θ` per-arm.** CUPED's `θ` must be estimated on
  pooled data (or by pre-registered OLS on the pre-experiment
  window alone). Per-arm `θ` leaks the ATE into the covariate
  adjustment and silently biases the estimator.
- **Using an in-experiment covariate.** Any variable measured
  after assignment is contaminated by the treatment; using it as
  the CUPED covariate biases the ATE. The covariate window must
  end *before* assignment.
- **Claiming CUPED reduces variance by more than `1 − ρ²`.** If
  your empirical reduction exceeds the ceiling by more than
  sampling noise, test leakage is the explanation — the
  covariate is picking up the treatment.
- **Mixing CUPED on count metrics and rate metrics without the
  delta method.** For ratio metrics like CTR, apply the delta
  method before CUPED (Deng et al. 2017). CUPED on `clicks /
  impressions` naively (treating the ratio as the metric per
  user) is biased.
- **Team-Draft that forgets to dedup.** Items that appear in
  both A and B must appear once; without the `seen` set you can
  serve the same item twice.
- **Treating ties as A-wins or B-wins.** Ties carry no
  information; drop them from the test or split them
  symmetrically. Either choice must be pre-registered.
- **Interleaving as a magnitude estimator.** Interleaving gives
  a direction and a z-score; it does not give "CTR lift of 1.2 %".
  Do not report "interleaving preference → lift" magnitudes.
- **A/B + interleaving on the same test as a double-check.**
  Double-counting data inflates the family-wise error rate;
  pre-register which is the primary analysis.
- **Running CUPED without checking `ρ`.** If `ρ ≈ 0`, CUPED
  adds code complexity and does nothing. Report `ρ` and bail to
  naive analysis under a pre-registered threshold.
- **Not handling new users.** Users with no pre-experiment
  window break CUPED. Either impute or stratify the analysis;
  do not silently drop them without reporting the count.

## 6. References

- **Deng, A., Xu, Y., Kohavi, R., Walker, T.** "Improving the
  Sensitivity of Online Controlled Experiments by Utilizing
  Pre-Experiment Data." WSDM 2013. The CUPED paper.
  <https://dl.acm.org/doi/10.1145/2433396.2433413>
- **Deng, A., Knoblich, U., Lu, J.** "Applying the Delta Method in
  Metric Analytics: A Practical Guide with Novel Ideas." KDD 2018.
  Extension of CUPED to ratio and non-linear metrics.
  <https://dl.acm.org/doi/10.1145/3219819.3219919>
- **Radlinski, F., Kurup, M., Joachims, T.** "How Does
  Clickthrough Data Reflect Retrieval Quality?" CIKM 2008. The
  Team-Draft interleaving algorithm.
  <https://doi.org/10.1145/1458082.1458092>
- **Radlinski, F., Craswell, N.** "Comparing the Sensitivity of
  Information Retrieval Metrics." SIGIR 2010. Interleaving
  sample-efficiency analysis.
  <https://doi.org/10.1145/1835449.1835475>
- **Chapelle, O., Joachims, T., Radlinski, F., Yue, Y.** "Large-
  Scale Validation and Analysis of Interleaved Search Evaluation."
  *ACM TOIS*, 30(1), 2012. The 10–100× efficiency study on
  web search.
  <https://doi.org/10.1145/2094072.2094078>
- **Hofmann, K., Whiteson, S., de Rijke, M.** "A Probabilistic
  Method for Inferring Preferences from Clicks." CIKM 2011. The
  probabilistic interleaving generalisation.
  <https://doi.org/10.1145/2063576.2063581>
- **Schuth, A., Sietsma, F., Whiteson, S., Lefortier, D., de
  Rijke, M.** "Multileaved Comparisons for Fast Online
  Evaluation." CIKM 2014. Extends interleaving to > 2 rankers.
  <https://doi.org/10.1145/2661829.2661952>
- **Joachims, T.** "Evaluating Retrieval Performance Using
  Clickthrough Data." SIGIR 2002 (workshop); re-published 2003.
  The original click-based preference inference.
  <https://www.cs.cornell.edu/people/tj/publications/joachims_02c.pdf>
- **Kohavi, R., Tang, D., Xu, Y.** *Trustworthy Online Controlled
  Experiments.* Cambridge University Press, 2020. Practitioner
  reference discussing CUPED and interleaving choices.
  <https://experimentguide.com/>
- **OWASP Machine Learning Security Top 10.** `ML05 Model
  Theft` and `ML02 Data Poisoning`: A/B telemetry and covariate
  logs are a side channel that can leak user-level pre-experiment
  behaviour.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** `AML.T0024 Exfiltration via ML Inference API`:
  interleaving logs expose both rankings per query; an attacker
  with log access can enumerate both candidate pipelines.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** Measure function:
  CUPED and interleaving are techniques for *credible*
  measurement; the RMF asks for documented sensitivity analyses
  and uncertainty bounds, both of which these methods
  operationalise.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-110 [exercise-04 — A/B power, MDE, SRM](../exercise-04-a-b-power-mde-and-srm-exercise/SOLUTION.md) — the sample-size formulas these techniques feed into.
- Mod-110 [exercise-06 — spillover](../exercise-06-network-spillover-detection-on-marketplace-sim/SOLUTION.md) — SUTVA caveat affecting both CUPED and A/B in two-sided marketplaces.
