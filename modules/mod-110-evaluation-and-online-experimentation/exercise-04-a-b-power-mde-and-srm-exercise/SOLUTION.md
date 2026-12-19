# exercise-04 — A/B Power, MDE, and SRM — Reference Solution

## 1. Solution overview

An A/B test for a recsys change asks a specific statistical
question: "if I ran this experiment at this traffic allocation for
this duration, could I detect an effect of this size at this false-
positive rate?" If the sample size is too small, a true effect
hides in the noise; if the allocation is too large, the business
pays the cost of a bad variant longer than necessary; if the
unit-assignment ratio drifts from what was configured, the test
is contaminated before the data is even analysed. This exercise
is about the **pre-experiment math** and **during-experiment
guardrails** that make the test trustworthy.

Three concepts are required:

1. **Statistical power.** The probability the test correctly
   rejects the null when the alternative is true. By convention,
   `1 − β = 0.80`; `α = 0.05` (two-sided). Power depends on the
   true effect size, the variance of the primary metric, and `n`.
2. **Minimum Detectable Effect (MDE).** For a chosen `n`,
   `α`, and `β`, the smallest true effect the test can detect
   with the stated power. The MDE is the right lens on power for
   a recsys team: *"at this traffic for this long, we could
   detect a 1.2 % relative lift in CTR or larger — if the true
   lift is smaller, this test is underpowered."*
3. **Sample Ratio Mismatch (SRM).** The observed unit
   assignment ratio deviates significantly from the configured
   ratio. SRM is almost always a bug (bot-filter leaking into the
   randomiser, cookie overlap across variants, redirect loss) and
   invalidates every downstream comparison. Fabijan et al.
   (KDD 2019) standardised the chi-squared check that every A/B
   platform should run before any metric comparison.

The deliverable is a **planning-and-guardrails module** with four
functions, each with a test:

1. `sample_size_for_proportions(p0, mde_rel, alpha, power, ratio)` —
   required n per variant to detect a relative lift of `mde_rel`
   on a Bernoulli metric of base rate `p0`.
2. `sample_size_for_means(sigma, mde_abs, alpha, power, ratio)` —
   same for a continuous metric with variance `sigma²`.
3. `mde_from_n(p0, n, alpha, power, ratio)` and the continuous
   analogue — invert the above to answer "what MDE do I have?"
4. `srm_check(n_ctrl, n_treat, expected_ratio)` — chi-squared
   goodness-of-fit against the configured split, returning the
   p-value and a verdict.

Related solutions:

- [exercise-01 — metric slate](../exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md)
  — the offline metrics and their CIs; online metrics here mirror
  that discipline.
- [exercise-05 — CUPED and interleaving](../exercise-05-cuped-variance-reduction-and-interleaving/SOLUTION.md)
  — the techniques that reduce the `sigma` in the sample-size
  formulas, and interleaving as an alternative that needs less
  traffic.
- [exercise-06 — spillover](../exercise-06-network-spillover-detection-on-marketplace-sim/SOLUTION.md)
  — SUTVA assumption that this exercise's math depends on; the
  next exercise says when it is violated.
- Mod-107 [exercise-03 — position-bias](../../mod-107-learning-to-rank-and-counterfactual-eval/exercise-03-position-bias-estimation-with-randomised-swap-intervention/SOLUTION.md)
  — a different randomised intervention with its own
  power-analysis formula.

## 2. Worked implementation

### 2.1 Sample size for proportions

For two independent samples of size `n_ctrl = n` and `n_treat = k·n`
(with allocation ratio `k = n_treat / n_ctrl`), detecting an
**absolute difference** `δ = p1 − p0` at significance `α`
(two-sided) and power `1 − β`:

```
          ( z_{1 − α/2} · √(p̄(1 − p̄)(1 + 1/k))  +  z_{1 − β} · √(p0(1 − p0) + p1(1 − p1)/k) )²
n_ctrl =  ───────────────────────────────────────────────────────────────────────────────────────
                                                   δ²

where p̄ = (p0 + k·p1) / (1 + k)
```

For a 50/50 split (`k = 1`) this simplifies to the familiar
`n ≈ (z_{α/2} + z_β)² · 2 · p̄(1 − p̄) / δ²` approximation; the
asymmetric form above is correct for arbitrary allocations.

```python
# ab/sample_size.py
import math
from scipy.stats import norm


def sample_size_for_proportions(p0: float, mde_rel: float, alpha: float = 0.05,
                                power: float = 0.80, ratio: float = 1.0) -> dict:
    """Per-variant sample size for a two-sample proportions test.

    p0       base rate (control)
    mde_rel  relative lift to detect (e.g., 0.01 for 1 %)
    alpha    two-sided significance
    power    1 - beta
    ratio    k = n_treat / n_ctrl

    Returns {'n_ctrl', 'n_treat', 'total', 'p1'}.
    """
    p1 = p0 * (1 + mde_rel)
    delta = p1 - p0
    if delta == 0:
        raise ValueError("mde_rel == 0; delta undefined.")
    p_bar = (p0 + ratio * p1) / (1 + ratio)
    z_a = norm.ppf(1 - alpha / 2)
    z_b = norm.ppf(power)
    num = (z_a * math.sqrt(p_bar * (1 - p_bar) * (1 + 1 / ratio))
           + z_b * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1) / ratio)) ** 2
    n_ctrl = math.ceil(num / delta ** 2)
    n_treat = math.ceil(n_ctrl * ratio)
    return {"n_ctrl": n_ctrl, "n_treat": n_treat,
            "total": n_ctrl + n_treat, "p1": p1}
```

A worked numeric: base rate 5 % CTR, MDE 1 % relative (so
`p1 = 0.0505`), 50/50 split, α = 0.05, power 0.80. The formula
returns `n_ctrl = n_treat ≈ 2.98 M` per variant, ~6 M total. If
the service receives 1 M sessions per day, the experiment needs
six days of full-traffic 50/50 allocation to be adequately
powered. A business that cannot afford six days must either live
with a higher MDE or use variance reduction
([exercise-05](../exercise-05-cuped-variance-reduction-and-interleaving/SOLUTION.md)).

### 2.2 Sample size for means

```python
def sample_size_for_means(sigma: float, mde_abs: float, alpha: float = 0.05,
                          power: float = 0.80, ratio: float = 1.0) -> dict:
    """Per-variant sample size for a two-sample t-test on a metric with
    (common) standard deviation sigma (same for control and treatment)
    and absolute MDE mde_abs. For heteroskedastic metrics use Welch:
    see Welch 1947.
    """
    z_a = norm.ppf(1 - alpha / 2)
    z_b = norm.ppf(power)
    n_ctrl = math.ceil((z_a + z_b) ** 2 * sigma ** 2 * (1 + 1 / ratio)
                       / mde_abs ** 2)
    n_treat = math.ceil(n_ctrl * ratio)
    return {"n_ctrl": n_ctrl, "n_treat": n_treat,
            "total": n_ctrl + n_treat}
```

A continuous metric common in recsys is session revenue, which is
heavy-tailed. For heavy-tailed metrics, the plain two-sample
formula understates `n` (the sample variance is dominated by rare
large sessions). Two practical remediations:

- **Winsorise** the metric at a pre-registered percentile (99th
  or 99.5th). The CI shrinks and the effect estimate stays
  close to true.
- **Bootstrap** the variance of the mean instead of plugging
  `σ²/n`.

### 2.3 MDE given n

Invert the formula to answer the dual question "given this
`n`, how big does the lift have to be to be detectable?":

```python
def mde_rel_from_n_proportions(p0: float, n_ctrl: int, alpha: float = 0.05,
                               power: float = 0.80, ratio: float = 1.0) -> float:
    """Relative MDE detectable with n_ctrl per control variant."""
    z_a = norm.ppf(1 - alpha / 2)
    z_b = norm.ppf(power)
    # Approximate: assume p1 ≈ p0 so p̄ ≈ p0.
    se = math.sqrt(p0 * (1 - p0) * (1 + 1 / ratio) / n_ctrl)
    mde_abs = (z_a + z_b) * se
    return mde_abs / p0


def mde_abs_from_n_means(sigma: float, n_ctrl: int, alpha: float = 0.05,
                         power: float = 0.80, ratio: float = 1.0) -> float:
    z_a = norm.ppf(1 - alpha / 2)
    z_b = norm.ppf(power)
    return (z_a + z_b) * sigma * math.sqrt((1 + 1 / ratio) / n_ctrl)
```

The MDE-from-n view is the one a product manager wants: "we can
afford to run this for seven days at 10 % traffic. What is the
smallest effect we could detect?" The answer is *before* running,
not after.

### 2.4 Sample Ratio Mismatch check

The configured allocation is `(w_ctrl, w_treat)` summing to 1.
After the experiment runs, the observed counts are
`(n_ctrl, n_treat)`. Under the null (no SRM), the counts follow
a multinomial with those weights. A chi-squared goodness-of-fit
test:

```
χ² = Σ_i (n_i − N · w_i)² / (N · w_i)   ;  dof = 1  for 2-arm
```

```python
# ab/srm.py
from scipy.stats import chi2


def srm_check(counts: list[int], weights: list[float],
              threshold: float = 1e-4) -> dict:
    """Chi-squared SRM check.

    counts    observed counts per arm
    weights   configured allocation weights (sum to 1)
    threshold p-value under which SRM is declared. Fabijan et al.
              2019 use 0.0001 (not 0.05) because SRM is rare and
              the false-alarm cost of stopping a test is high.

    Returns {'chi2', 'p_value', 'srm': bool, 'expected': [...]}.
    """
    N = sum(counts)
    if abs(sum(weights) - 1.0) > 1e-9:
        raise ValueError("weights must sum to 1.")
    expected = [N * w for w in weights]
    chi2_stat = sum((c - e) ** 2 / e for c, e in zip(counts, expected)
                    if e > 0)
    p = 1 - chi2.cdf(chi2_stat, df=len(counts) - 1)
    return {"chi2": chi2_stat, "p_value": p, "srm": p < threshold,
            "expected": expected}
```

Why `α = 1e-4` for SRM, not `0.05`? Fabijan et al. 2019 argue that
SRM alarms are rare (most experiments do not have SRM), so a
5 %-false-alarm threshold triggers dozens of spurious stops per
year on a platform running hundreds of experiments. `1e-4` is
calibrated to produce ≤ 1 false alarm per 10 000 experiments
while still catching almost all real SRMs.

```
example
                  configured     observed       expected
        control   0.50           4 998 345      5 000 123
        treatment 0.50           5 001 901      5 000 123
         N = 10 000 246
         χ² = 0.633;   p = 0.426     → no SRM
```

```
example with SRM (a bot filter dropped treatment users at 2 %)
        control   0.50           5 100 000      5 000 000
        treatment 0.50           4 900 000      5 000 000
         χ² = 4000;  p ≈ 0       → SRM detected; stop
```

### 2.5 Running the pre-experiment plan

A reference-quality pre-experiment doc has five sections:

1. **Hypothesis.** "Model B increases CTR on the mobile feed
   relative to model A."
2. **Primary metric.** "CTR per session, defined as `sum(clicks) /
   count(sessions)`, computed over a 7-day window starting at
   assignment."
3. **Guardrail metrics.** List 2–4 metrics that must not regress:
   catalogue coverage (from exercise-01), p99 latency, revenue
   per session, abandonment rate.
4. **Design.** Allocation (50/50), unit (user_id hashed →
   bucket), duration, exclusions (bots, internal users, markets
   not localised).
5. **Pre-registered analysis.** Primary test (two-sample
   proportions with Welch correction if variance differs by > 20 %),
   corrections for multiple comparisons on guardrails
   (Benjamini-Hochberg), stopping rule, and the SRM threshold.

Writing this document *before* the experiment runs is what
prevents HARKing (Hypothesising After Results are Known) and
makes the test reproducible.

### 2.6 During-experiment guardrails

- **SRM check daily**, from day 1. Not just at the end.
- **Peeking adjustment.** If you run the test and check the
  p-value every day, your effective α is multiplied by the
  number of looks under the naive test. Either (a) do not peek
  and commit to the pre-registered `n`, or (b) use a sequential
  test (always-valid confidence sequences; Howard et al. 2021,
  Johari et al. KDD 2017) that controls α under continuous
  monitoring.
- **Guardrail triggers.** A severe regression on a guardrail
  (p99 latency up > 50 %, revenue down > 5 %) stops the test
  immediately and triggers rollback.
- **Diagnostics logged.** Per-day arm counts, per-day primary
  metric with CI, per-day SRM χ² statistic.

## 3. Validation steps

1. **Sample-size formula agrees with reference library.** Run
   `statsmodels.stats.power.NormalIndPower.solve_power` for the
   same (p0, mde, α, power, ratio) and expect agreement within
   `±1` sample. Different sign conventions on `effect size` can
   introduce a 2× factor; check carefully.
2. **MDE-from-n inverts sample-size-from-mde.** For any
   `(p0, mde)`, `mde_rel_from_n_proportions(p0, n_from_mde, ...)`
   must return back to `mde` within 1 % relative. If it does not,
   the two functions use different `p̄` approximations; align.
3. **SRM threshold is 1e-4, not 0.05.** A test suite that
   generates 10 000 simulated experiments with no SRM should
   produce ≤ 1 false-positive SRM alarm at the 1e-4 threshold.
   This is the calibration check Fabijan et al. specify.
4. **SRM detection sensitivity.** A simulated 1 %
   allocation-loss experiment (control 505 000, treatment
   495 000) should be flagged with p < 1e-4 at `N = 1 M`.
   Smaller imbalances (0.1 %) may not be detected at smaller
   N — the write-up should state the SRM power curve.
5. **Welch vs pooled t-test agreement.** Under equal variances,
   Welch's t-test and the pooled two-sample t-test give the same
   p-value to 1e-4. Under unequal variances they diverge; the
   pre-registered analysis should state which it uses.
6. **Conservative behaviour at the tail.** For `p0 = 0.001`, a
   1 % relative MDE needs very large `n`; the function must not
   silently overflow or return a negative. Verify numerical
   stability.
7. **Allocation asymmetry correctness.** For a 90/10 split and
   the same MDE, the total `n_ctrl + n_treat` should be larger
   than for a 50/50 split by the factor `(1 + 1/ratio) · (1 +
   ratio) / 4` (balanced allocation is optimal). A function
   that reports the 90/10 and 50/50 as equally cheap has a bug.
8. **End-to-end simulation.** Simulate a test with known true
   lift at the computed `n`; across 10 000 simulations the
   empirical power should be within `±2 %` of the target. This
   is the strongest validation of the formula.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Sample size for proportions with correct asymmetric allocation | Only 50/50 | Asymmetric but wrong `p̄` | Correct formula, matches statsmodels to 1 sample |
| Sample size for means with heteroskedasticity note (Welch) | Means ignored | Means, no Welch | Welch noted, winsorisation caveat for heavy-tailed |
| MDE-from-n pair that inverts cleanly | Only one direction | Both, approximate | Both, round-trip-exact (relative 1 %) |
| SRM chi-squared with 1e-4 threshold | No SRM | SRM at 0.05 | SRM at 1e-4 with Fabijan citation and false-alarm calibration |
| Pre-experiment plan structure with hypothesis / guardrails / analysis | No plan | Plan without guardrails | Hypothesis + 3-4 guardrails + pre-registered analysis + stopping rule |
| Peeking / sequential testing handled | Ignored | Mentioned | Addressed via pre-registered `n` OR always-valid CI implemented |
| Validation suite (unit tests, simulated power) | None | Formula tests | Formula tests + simulated empirical power within 2 % of target |
| SRM power / sensitivity curve | Not computed | Rough | Plotted against imbalance magnitude |
| Guardrail multiple-comparisons correction | None | Mentioned | Benjamini-Hochberg applied with worked example |
| Writeup: when to use interleaving instead | None | Mentioned | Concrete threshold on cost-per-MDE pointing to exercise-05 |

A reference-quality submission scores **≥ 14/20** with no zero
rows.

## 5. Common mistakes

- **Using the single-sample formula for two samples.** The
  two-sample formula has a factor `(1 + 1/ratio)` (= 2 for 50/50)
  that the single-sample formula lacks. Missing this halves the
  reported `n`.
- **Treating `p̄` as `p0`.** For large MDEs,
  `p̄ = (p0 + k·p1)/(1 + k)` differs materially from `p0`. The
  approximation is fine for MDE < 10 % relative, harmful at
  MDE > 30 %.
- **Reporting MDE in absolute percentage points when the team
  expects relative percent.** Base rate 5 % with a 1-point
  absolute lift is a 20 % relative lift. State both, with units.
- **SRM at α = 0.05.** Produces constant false alarms on a
  platform running many experiments. Fabijan et al. 2019
  recommends `1e-4` for exactly this reason.
- **Running the SRM check only at the end.** SRM usually appears
  on day 1 (a redirect bug or a bot filter). Checking only at
  the end wastes the whole experiment.
- **Peeking.** Checking the p-value every day under a fixed-`n`
  test invalidates the α. Either commit to the pre-registered
  `n`, or use sequential tests (Johari et al. 2017; Howard et
  al. 2021 "always-valid" inference).
- **Ignoring guardrails.** A primary-metric win with a 15 %
  catalogue-coverage regression is usually not a net product
  win; the pre-registered plan should enforce this via a
  non-inferiority bound on each guardrail.
- **No multiple-comparisons adjustment on guardrails.** Four
  guardrails at α = 0.05 each have a family-wise error rate of
  ~18 %; adjust with Benjamini-Hochberg (or state that guardrails
  are reported but not tested).
- **Confusing SRM with imbalance from differential churn.** SRM
  detects *assignment* ratio mismatch, not *outcome* differences
  that reduce the count of users reaching the metric
  computation. The latter needs its own diagnostic (count of
  users with at least one impression, by variant).
- **Winsorising only after the test.** Variance-reducing
  transforms must be pre-registered or they are a form of
  p-hacking.

## 6. References

- **Kohavi, R., Tang, D., Xu, Y.** *Trustworthy Online
  Controlled Experiments: A Practical Guide to A/B Testing.*
  Cambridge University Press, 2020. The canonical practitioner
  reference for SRM, MDE, and guardrail design.
  <https://experimentguide.com/>
- **Fabijan, A., Gupchup, J., Gupta, S., Omhover, J., Qin, W.,
  Vermeer, L., Dmitriev, P.** "Diagnosing Sample Ratio Mismatch
  in Online Controlled Experiments." KDD 2019. The SRM
  diagnostic and the 1e-4 threshold.
  <https://dl.acm.org/doi/10.1145/3292500.3330722>
- **Johari, R., Koomen, P., Pekelis, L., Walsh, D.** "Peeking at
  A/B Tests: Why It Matters, and What to Do About It." KDD
  2017. The peeking problem and always-valid p-values.
  <https://dl.acm.org/doi/10.1145/3097983.3097992>
- **Howard, S. R., Ramdas, A., McAuliffe, J., Sekhon, J.**
  "Time-Uniform, Nonparametric, Nonasymptotic Confidence
  Sequences." *Annals of Statistics*, 49(2), 2021. Always-valid
  CIs for sequential testing.
  <https://arxiv.org/abs/1810.08240>
- **Welch, B. L.** "The Generalisation of 'Student's' Problem
  when Several Different Population Variances Are Involved."
  *Biometrika*, 34(1-2), 1947. The Welch t-test for unequal
  variances.
- **Deng, A., Lu, J., Litz, J.** "Trustworthy Analysis of Online
  A/B Tests: Pitfalls, Challenges and Solutions." WSDM 2017.
  The practitioner survey on online-experiment pitfalls.
  <https://dl.acm.org/doi/10.1145/3018661.3018677>
- **Benjamini, Y., Hochberg, Y.** "Controlling the False
  Discovery Rate." *JRSS B*, 57(1), 1995. The multiple-
  comparisons correction used on guardrails.
  <https://doi.org/10.1111/j.2517-6161.1995.tb02031.x>
- **OWASP Machine Learning Security Top 10.** `ML05 Model Theft`
  and `ML08 Model Skewing`: A/B platform is a side channel —
  an attacker who reads the SRM or allocation logs can infer
  unit-level treatment assignments.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** `AML.T0018 Backdoor ML Model` is defended
  against by SRM + guardrail monitoring: a backdoor that
  activates on specific users would produce a divergence
  detectable as SRM or a guardrail regression.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** Measure function: A/B
  tests are the production-fidelity measurement instrument; the
  RMF asks for documented uncertainty and pre-registered
  acceptance criteria, both of which the pre-experiment plan
  operationalises.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-110 [exercise-05 — CUPED + interleaving](../exercise-05-cuped-variance-reduction-and-interleaving/SOLUTION.md) — how to shrink the `σ` in the sample-size formula.
- Mod-110 [exercise-06 — spillover](../exercise-06-network-spillover-detection-on-marketplace-sim/SOLUTION.md) — when SUTVA is violated and the formulas here are invalid.
