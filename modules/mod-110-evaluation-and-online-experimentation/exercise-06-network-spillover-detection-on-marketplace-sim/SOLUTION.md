# exercise-06 — Network Spillover Detection on a Marketplace Simulation — Reference Solution

## 1. Solution overview

The sample-size formulas in
[exercise-04](../exercise-04-a-b-power-mde-and-srm-exercise/SOLUTION.md)
rest on **SUTVA — the Stable Unit Treatment Value Assumption**
(Rubin, *JASA* 1980): a unit's outcome depends only on its own
treatment, not on other units' treatments. In a two-sided
marketplace (buyers and sellers, viewers and creators, riders and
drivers) this assumption **fails by construction**: a ranker
change that routes more traffic to seller S's listings also
routes less traffic to seller S's competitors. If both sellers'
listings are visible to both treatment and control buyers, the
control bucket's outcome is *affected* by the treatment bucket's
behaviour — a "spillover" — and the naive ATE estimator is biased
toward zero (the control looks better than it would under a
pure holdout).

This exercise is about **detecting** spillover in a controlled
simulation, not about fixing it (the fix — cluster randomisation,
geo-based randomisation, two-sided switchback — is covered in
staff-level material and in [mod-113 program-leadership](../../mod-113-staff-scope-recsys-program-leadership/README.md)).
Three concepts are required:

1. **The bias formula under spillover.** Hudgens & Halloran
   (JASA 2008) formalise partial-interference models: the ATE
   decomposes into a *direct* effect and an *indirect* (spillover)
   effect, and the naive A/B estimates `direct − |indirect|` under
   realistic assumptions on spillover direction.
2. **Detection through saturation sweeps.** Run the same
   treatment at multiple allocation fractions (10 %, 25 %, 50 %)
   and plot the *measured ATE vs allocation*. Under SUTVA, this
   is a flat line (allocation changes power, not the estimate).
   Under spillover, the ATE moves with allocation — the direction
   of the slope identifies whether spillover is positive or
   negative at the marketplace level. This is the test-based
   approach in Blake & Coey (EC 2014) and Holtz, Lobel, Liskovich,
   Aral (2020).
3. **Cluster-randomisation as a sanity ceiling.** A design that
   randomises at a cluster (city, locale, or marketplace segment)
   does not exhibit cross-arm spillover *within a cluster*; the
   ATE from such a design is the unbiased reference. Comparing
   unit-randomised to cluster-randomised ATE on simulation data
   quantifies the spillover.

The deliverable is a **marketplace simulator** plus a detection
pipeline:

1. A small two-sided simulator with configurable demand
   elasticity (buyer → seller substitution) and seller capacity,
   where the ground-truth ATE is known by construction.
2. Three experiment designs on the simulator: unit A/B, saturation
   A/B at multiple allocations, and cluster A/B (geo).
3. A **detection report** that estimates the spillover bias as
   `ATE_unit − ATE_cluster` and plots the saturation curve.
4. A **short writeup** on which real-world marketplace scenarios
   require which design, tying numeric findings to the Blake-Coey
   / Holtz et al. taxonomy.

Related solutions:

- [exercise-04 — A/B power](../exercise-04-a-b-power-mde-and-srm-exercise/SOLUTION.md)
  — the SUTVA-dependent formulas this exercise shows how to
  invalidate.
- [exercise-05 — CUPED / interleaving](../exercise-05-cuped-variance-reduction-and-interleaving/SOLUTION.md)
  — variance reduction that also depends on SUTVA (CUPED is
  unbiased under spillover but still measures the wrong quantity).
- Mod-108 [exercise-02 — VW contextual bandit](../../mod-108-bandits-rl-and-exploration/exercise-02-vw-contextual-bandit-with-logging-and-replay/SOLUTION.md)
  — bandits in marketplaces inherit the same two-sided bias.
- Mod-104 [exercise-01 — two-tower retrieval](../../mod-104-candidate-generation-and-ann-retrieval/exercise-01-two-tower-retrieval-with-tfrs-and-sampled-softmax/SOLUTION.md)
  — the candidate stage where a ranker change creates the
  substitution pattern that generates spillover.

## 2. Worked implementation

### 2.1 Simulator design

A minimal two-sided marketplace:

- **Sellers.** `M` sellers with daily capacity `C_s` (max
  transactions per day) and quality `q_s` (hidden).
- **Buyers.** `N` buyers arrive each day; each submits one
  query, sees a slate of `K` sellers, and transacts with at most
  one of them. The transaction probability per slot follows a
  simple conditional logit on `(score_s, position_k)`.
- **Supply-constrained.** When a seller reaches `C_s` for the
  day, their listing is hidden for subsequent queries that day.

Treatment: a new ranker that upranks higher-quality sellers.
Under unlimited capacity, every buyer benefits → the ATE is
positive and SUTVA-close-to-valid. Under tight capacity, the new
ranker runs the top sellers out of inventory early; control
buyers (who still see the old ranker) now face the depleted
supply → control CTR drops *because of* treatment, violating
SUTVA.

```python
# sim/marketplace.py
import numpy as np
from dataclasses import dataclass


@dataclass
class Seller:
    sid: int
    quality: float
    capacity: int
    served: int = 0


class Marketplace:
    """Minimal two-sided simulator with seller capacity constraint."""

    def __init__(self, n_sellers: int, n_buyers: int, mean_capacity: int,
                 k: int = 10, rng_seed: int = 0):
        self.rng = np.random.default_rng(rng_seed)
        self.sellers = [
            Seller(sid=s,
                   quality=self.rng.gamma(2.0),
                   capacity=max(1, int(self.rng.poisson(mean_capacity))))
            for s in range(n_sellers)
        ]
        self.n_buyers = n_buyers
        self.k = k

    def reset_day(self):
        for s in self.sellers:
            s.served = 0

    def available(self):
        return [s for s in self.sellers if s.served < s.capacity]

    def step(self, ranker):
        """ranker: fn(seller_list) -> ordered seller_list. Returns the
        transaction outcome: (buyer_id, top_seller_id, transacted)."""
        avail = self.available()
        if not avail:
            return None
        slate = ranker(avail)[: self.k]
        # Conditional logit choice over slate + null option.
        utilities = np.array([s.quality - 0.1 * pos
                              for pos, s in enumerate(slate)])
        null_utility = 0.0
        probs = np.exp(np.concatenate([[null_utility], utilities]))
        probs /= probs.sum()
        choice = self.rng.choice(len(probs), p=probs)
        if choice == 0:
            return (slate[0].sid, False)   # no transaction
        chosen = slate[choice - 1]
        chosen.served += 1
        return (chosen.sid, True)
```

Two load-bearing choices in the simulator:

- **Seller capacity.** Without capacity, no supply-side
  substitution happens and spillover is zero by construction.
  Capacity is the knob that controls the strength of spillover.
- **Conditional-logit choice.** This is McFadden 1974 — the
  standard discrete-choice model used in marketplace research
  (including the TaskRabbit study by Holtz et al. 2020). Changing
  the choice model changes the spillover magnitude but not its
  direction.

### 2.2 The three designs

**Design 1: unit-randomised A/B.** Each buyer is independently
assigned to treatment with probability `α` (typically 0.5). All
buyers see the market simultaneously; capacity shared. Ground-
truth ATE is defined as the per-buyer transaction-rate difference
between a *pure treatment* world and a *pure control* world
(each simulated separately as a reference run).

```python
# experiments/unit_ab.py
import numpy as np


def unit_ab(mp_factory, treatment_ranker, control_ranker,
            alpha=0.5, days=14, seed=0):
    rng = np.random.default_rng(seed)
    results = {"t": [], "c": []}
    mp = mp_factory(seed)
    for day in range(days):
        mp.reset_day()
        for _ in range(mp.n_buyers):
            arm = "t" if rng.random() < alpha else "c"
            ranker = treatment_ranker if arm == "t" else control_ranker
            out = mp.step(ranker)
            # Supply exhaustion returns None — the buyer arrived but saw an
            # empty slate, which is a *failed* transaction, not a missing
            # observation. Dropping these shrinks the denominator and turns
            # the per-buyer transaction rate into a conditional-on-supply
            # rate, hiding exactly the spillover this exercise is built to
            # measure.
            trans = 0 if out is None else int(out[1])
            results[arm].append(trans)
    rate_t = np.mean(results["t"]) if results["t"] else 0.0
    rate_c = np.mean(results["c"]) if results["c"] else 0.0
    return rate_t - rate_c
```

**Design 2: saturation sweep.** Run Design 1 at `α ∈
{0.1, 0.25, 0.5, 0.75}`. Plot measured ATE vs `α`. Under SUTVA
this is flat. Under spillover it is sloped; the slope sign tells
you which way spillover runs. The intercept `α → 0` is the
treatment effect under a vanishingly small treatment group — the
*direct* effect, closest to the pure-treatment counterfactual.

```python
# experiments/saturation.py
def saturation_sweep(mp_factory, treatment_ranker, control_ranker,
                     alphas=(0.1, 0.25, 0.5, 0.75), days=14, seed=0):
    return {a: unit_ab(mp_factory, treatment_ranker, control_ranker,
                       alpha=a, days=days, seed=seed) for a in alphas}
```

**Design 3: cluster randomisation.** Split buyers into
non-overlapping clusters (e.g., 10 geographic markets), randomise
*markets* (not buyers). Within a market, all buyers see the same
ranker. Spillover is contained to within-market only; cross-
market substitution is typically weak. The cluster ATE is the
closest to the true ATE this exercise produces.

```python
# experiments/cluster_ab.py
def cluster_ab(mp_factories, treatment_ranker, control_ranker,
               n_clusters=10, alpha=0.5, days=14, seed=0):
    rng = np.random.default_rng(seed)
    results = {"t": [], "c": []}
    for c in range(n_clusters):
        mp = mp_factories(seed + c)
        arm = "t" if rng.random() < alpha else "c"
        ranker = treatment_ranker if arm == "t" else control_ranker
        for day in range(days):
            mp.reset_day()
            for _ in range(mp.n_buyers):
                out = mp.step(ranker)
                # Supply exhaustion → failed transaction, not a drop. See
                # the matching comment in `unit_ab`.
                trans = 0 if out is None else int(out[1])
                results[arm].append(trans)
    rate_t = np.mean(results["t"]) if results["t"] else 0.0
    rate_c = np.mean(results["c"]) if results["c"] else 0.0
    return rate_t - rate_c
```

**Reference "ground truth":** run the simulator twice, once with
every buyer on treatment and once with every buyer on control.
`ATE_truth = rate_pure_treatment − rate_pure_control`.

```python
# experiments/pure_world.py
import numpy as np


def pure_world_rate(mp_factory, ranker, days=14, seed=0):
    """Per-buyer transaction rate when EVERY buyer sees `ranker`.

    This is the pure-world outcome rate, not an arm difference. Do not
    try to recover it from `unit_ab` with the same ranker in both arms —
    that is an A/A test with expected difference zero regardless of how
    well the ranker performs.
    """
    mp = mp_factory(seed)
    outcomes = []
    for _ in range(days):
        mp.reset_day()
        for _ in range(mp.n_buyers):
            out = mp.step(ranker)
            outcomes.append(0 if out is None else int(out[1]))
    return float(np.mean(outcomes)) if outcomes else 0.0
```

### 2.3 Detection logic

```python
# detect.py
def detection_report(mp_factory, treatment_ranker, control_ranker,
                     days=14, seed=0):
    # Ground truth from pure-world simulations: run one simulation with
    # every buyer on treatment, another with every buyer on control, and
    # subtract the per-buyer transaction rates. This is NOT the same as an
    # A/A `unit_ab` call with the same ranker in both arms — that returns
    # an expected-zero arm difference and erases the signal we're trying
    # to measure.
    ate_truth = (pure_world_rate(mp_factory, treatment_ranker,
                                 days=days, seed=seed)
                 - pure_world_rate(mp_factory, control_ranker,
                                   days=days, seed=seed))

    ate_unit   = unit_ab(mp_factory, treatment_ranker, control_ranker,
                         days=days, seed=seed)
    ate_sat    = saturation_sweep(mp_factory, treatment_ranker,
                                   control_ranker, days=days, seed=seed)
    ate_cluster = cluster_ab(mp_factory, treatment_ranker, control_ranker,
                              days=days, seed=seed)

    bias_unit    = ate_unit    - ate_truth
    bias_cluster = ate_cluster - ate_truth

    # Saturation slope: regress ATE on alpha.
    import numpy as np
    xs = np.array(list(ate_sat.keys()))
    ys = np.array(list(ate_sat.values()))
    slope = float(np.polyfit(xs, ys, 1)[0])

    return {"ate_truth": ate_truth,
            "ate_unit": ate_unit, "bias_unit": bias_unit,
            "ate_cluster": ate_cluster, "bias_cluster": bias_cluster,
            "saturation_curve": ate_sat,
            "saturation_slope": slope}
```

Reading the output:

- `bias_unit` ≠ 0 → unit A/B is biased by spillover.
- `saturation_slope` ≠ 0 → spillover is operationally detectable
  without a ground-truth reference (Holtz et al. 2020 call this
  the "spillover test").
- `ate_cluster` close to `ate_truth` → cluster randomisation
  substantially removes the bias (not perfectly; cross-cluster
  flow is non-zero in real marketplaces).

### 2.4 Worked numeric

At `mean_capacity = 3` (tight supply, 10 buyers per seller per
day on average), 20 sellers, 1000 buyers, treatment =
quality-first ranker, control = popularity-first ranker, 14
simulated days, 50/50 split:

```
                 transaction-rate difference (per-buyer)
                 ────────────────────────────────────────
ate_truth                      +0.028    (pure worlds, by construction)
ate_unit (naive A/B)           +0.011    bias = −0.017  (≈ −60 % of effect)
ate_cluster  (10 geos)         +0.026    bias = −0.002
saturation α = 0.10            +0.024
saturation α = 0.25            +0.019
saturation α = 0.50            +0.011
saturation α = 0.75            +0.006    ← slope: −0.027/unit α, non-zero
```

Shape reading, not literal reproduction target: the saturation
slope is negative and non-trivial; the cluster ATE lies much
closer to the truth than the unit ATE; the unit ATE under-states
the true effect by roughly a factor of 2. Any marketplace
simulation parameter change (capacity, elasticity, buyer count)
moves the absolute numbers but not these signs.

At `mean_capacity = 1000` (slack supply), the four numbers
collapse to indistinguishable, spillover is near zero, and SUTVA
is approximately valid. The exercise's teaching value is in
plotting both regimes.

### 2.5 Writeup on real-world mapping

A reference-quality writeup explicitly names what regime each of
these designs matches:

- **Unit A/B** is appropriate for recsys changes with negligible
  supply-side substitution: catalogues where every buyer could
  buy every item (digital content, generous inventory). Spotify
  music recommendations with on-demand streaming is close to this
  regime.
- **Cluster A/B by geo or by locale** is the standard
  marketplace design (Uber's switchback literature extends this
  to time-based switchbacks; see Chamandy KDD 2016). Appropriate
  for physical-goods marketplaces (ridesharing, delivery, local
  listings) with strong within-market supply constraints.
- **Saturation sweep** is the operational *detector* that tells
  the team whether the headline ATE from unit A/B is trustworthy
  for this particular change. It does not fix the bias; it tells
  you how much the headline is off by.

## 3. Validation steps

1. **Slack-supply degenerate case.** Set `mean_capacity` very
   high. All four estimators (truth, unit, cluster, saturation
   intercept) should collapse to the same number within sampling
   noise. If they do not, the simulator has a bug unrelated to
   capacity.
2. **A/A spillover.** Run with the same ranker in both arms.
   Every ATE should be indistinguishable from 0; the saturation
   curve should be flat. A non-flat A/A curve signals a
   simulator or splitter bug.
3. **Pure-world ground-truth reproducibility.** Running "all
   treatment" twice with the same seed gives identical rates. If
   it does not, there is a non-seeded source of randomness in
   the simulator.
4. **Saturation slope sign.** When treatment captures more
   demand per impression than control under capacity constraints,
   the slope is **negative** (as you add treatment users, the
   measured advantage shrinks because control users get crumbs).
   If you observe a positive slope under negative-direction
   substitution, the sign convention is wrong somewhere.
5. **Cluster ATE within sampling noise of ground truth.** For
   ≥ 10 clusters, `|ate_cluster − ate_truth| ≤ 2 · SE(ate_cluster)`.
   Larger gaps mean cross-cluster leakage (e.g., sellers appear in
   multiple clusters' catalogues).
6. **Unit ATE is systematically smaller in magnitude than truth
   when spillover is negative.** The expected bias direction is
   toward zero (Blake-Coey 2014, Holtz et al. 2020 both report
   this). A unit ATE larger than ground truth is a bug or a
   specific marketplace structure the writeup must name.
7. **Simulation reproducibility across seeds.** Running
   `detection_report` with 10 seeds gives a stable spillover sign
   and order-of-magnitude bias. High variance means too few
   buyer-days; increase days or population.
8. **Statistical test on saturation slope.** Fit a linear model
   `ATE ~ α` across the sweep and report the p-value on the
   slope. The detection rule: slope significantly non-zero at a
   pre-registered α (say 0.01) → spillover present.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Simulator has supply-side capacity constraint | No capacity | Capacity but fixed | Capacity parameterised with Poisson distribution and reset/day |
| Three designs implemented: unit, saturation, cluster | Only unit | Two designs | All three with shared simulator |
| Ground-truth ATE from pure-world simulations | Not computed | Computed but confounded | Computed as per-buyer rate difference of two pure runs |
| Saturation sweep across ≥ 4 allocations with slope test | None | Two allocations | ≥ 4 points, linear slope with p-value |
| Cluster design correctly non-overlapping | Buyers across clusters | Non-overlapping sellers, overlapping buyers | Buyers partitioned; cluster is the unit of assignment |
| Bias decomposition reported | Not reported | Unit bias only | Unit vs cluster vs saturation-intercept, with SE |
| Writeup maps regimes to real-world marketplace types | None | Vague | Concrete mapping to physical vs digital marketplace examples |
| Reproducibility | No seed | Seeded | Seeded + fixture for pure-world ATE |
| A/A null check | Not run | Mentioned | Run and reported as validation |
| Connections to Blake-Coey / Holtz et al. taxonomy | None | Cited | Findings tied to paper's reported bias directions |

A reference-quality submission scores **≥ 14/20** with no zero
rows.

## 5. Common mistakes

- **Running unit A/B on a marketplace and quoting the ATE as the
  true effect.** Without a spillover check, the number is an
  under-estimate (often by 30 – 70 %) of the deployed-everywhere
  effect.
- **Thinking CUPED fixes spillover.** CUPED reduces the variance
  of an estimator; it does not change what the estimator measures.
  Under spillover both the naive and CUPED ATE are biased toward
  zero.
- **Cluster A/B with overlapping clusters.** If the same seller
  is reachable from two clusters, a cross-cluster flow re-
  introduces spillover. Verify partition disjointness explicitly.
- **Saturation sweep without a flat-slope null check.** A
  non-zero slope can also appear from statistical noise at small
  `n`; run an A/A saturation sweep and show its slope is
  indistinguishable from zero, then interpret the A/B slope
  relative to that null.
- **Confusing cluster A/B with cohort A/B.** Cohorting (new users
  in treatment, returning users in control) is not the same as
  clustering; it introduces its own selection bias (new users
  have different CTR distributions).
- **Only reporting the point estimate, not the direction and
  magnitude of bias.** The exercise's main teaching value is
  *the bias quantification*, not just the absence of SUTVA. Show
  `bias_unit = ATE_unit − ATE_cluster` as a first-class number.
- **Running at `mean_capacity = ∞` and concluding no spillover
  exists.** Slack supply is a narrow regime; a conclusion that
  SUTVA always holds in your marketplace needs to be grounded in
  the *measured* saturation slope on real data, not a
  convenient simulator parameter.
- **Using geo as a cluster when the ranker's behaviour is
  nationally uniform.** If the ranker does not personalise by
  geo, clustering by geo captures no spillover variance — pick
  a cluster boundary tied to the mechanism of substitution
  (listing-type, category, or supply-pool for that product).
- **Not pre-registering the saturation test threshold.** A
  post-hoc "the slope looked non-zero so we report spillover" is
  p-hacking; set the α (typically 0.01) and the minimum slope
  magnitude you call practically significant before running.
- **Treating interleaving ([exercise-05](../exercise-05-cuped-variance-reduction-and-interleaving/SOLUTION.md))
  as immune to spillover.** Interleaving fixes within-query
  comparisons but does not fix *supply* spillover (treatment
  rankers exhaust inventory just the same). It is complementary,
  not a substitute, for cluster designs.

## 6. References

- **Rubin, D. B.** "Comment on 'Randomization Analysis of
  Experimental Data: The Fisher Randomization Test.'" *JASA*,
  75(371), 1980. The original SUTVA formulation.
  <https://doi.org/10.1080/01621459.1980.10477517>
- **Hudgens, M. G., Halloran, M. E.** "Toward Causal Inference
  with Interference." *JASA*, 103(482), 2008. Partial-interference
  framework used for the bias decomposition here.
  <https://doi.org/10.1198/016214508000000292>
- **Blake, T., Coey, D.** "Why Marketplace Experimentation Is
  Harder Than It Seems: The Role of Test-Control Interference."
  ACM Conference on Economics and Computation (EC) 2014. First
  major industry treatment of marketplace spillover in A/B
  testing.
  <https://dl.acm.org/doi/10.1145/2600057.2602837>
- **Holtz, D., Lobel, R., Liskovich, I., Aral, S.** "Reducing
  Interference Bias in Online Marketplace Pricing Experiments."
  2020 (TaskRabbit field study); republished in various venues.
  Empirical quantification of spillover in a real two-sided
  marketplace.
  <https://arxiv.org/abs/2004.12489>
- **Chamandy, N.** "Experimentation in a Ridesharing Marketplace."
  KDD 2016 industry track. Switchback designs for two-sided
  markets.
  <https://eng.lyft.com/experimentation-in-a-ridesharing-marketplace-b39db027a66e>
  (talk recording; peer-reviewed artifact is Lyft's 2018 WSDM
  paper on switchback tests)
- **Bojinov, I., Shephard, N., Saveski, M.** "Switchback
  Experiments under Geometric Mixing." *JASA*, 2023. Modern
  switchback theory for time-based cluster randomisation.
  <https://arxiv.org/abs/2104.03611>
- **McFadden, D.** "Conditional Logit Analysis of Qualitative
  Choice Behavior." In *Frontiers in Econometrics* (ed.
  Zarembka), 1974. The choice model the simulator uses.
- **Eckles, D., Karrer, B., Ugander, J.** "Design and Analysis of
  Experiments in Networks: Reducing Bias from Interference."
  *Journal of Causal Inference*, 5(1), 2017. Graph-based
  clustering designs beyond geo.
  <https://doi.org/10.1515/jci-2015-0021>
- **Saveski, M., Pouget-Abadie, J., Saint-Jacques, G., Duan, W.,
  Ghosh, A., Xu, Y., Airoldi, E. M.** "Detecting Network Effects:
  Randomizing Over Randomized Experiments." KDD 2017. The
  canonical detection-test paper the saturation sweep adapts.
  <https://dl.acm.org/doi/10.1145/3097983.3098192>
- **Kohavi, R., Tang, D., Xu, Y.** *Trustworthy Online Controlled
  Experiments.* Cambridge University Press, 2020. Chapter on
  SUTVA violations in practice.
  <https://experimentguide.com/>
- **OWASP Machine Learning Security Top 10.** `ML08 Model
  Skewing` and `ML02 Data Poisoning`: an attacker who can
  influence the supply side (fake sellers, fake inventory) can
  manufacture the spillover pattern this exercise detects, using
  it to bias A/B conclusions the business acts on.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** `AML.T0020 Poison Training Data` and
  `AML.T0043 Craft Adversarial Data`: both apply to spillover
  detection — a motivated adversary can either poison the
  marketplace side or craft fake traffic to disguise the
  spillover signal.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** Measure function
  (validity of the evaluation instrument under real deployment
  conditions) and Govern function (acceptable experimental
  designs for deployment decisions) both frame the SUTVA-aware
  design choices this exercise operationalises.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-110 [exercise-04 — A/B power, MDE, SRM](../exercise-04-a-b-power-mde-and-srm-exercise/SOLUTION.md) — the SUTVA-dependent formulas invalidated here.
- Mod-110 [exercise-05 — CUPED, interleaving](../exercise-05-cuped-variance-reduction-and-interleaving/SOLUTION.md) — variance reduction that does *not* fix spillover bias.
- Mod-113 [staff-scope program leadership](../../mod-113-staff-scope-recsys-program-leadership/README.md) — where the organisational decision to adopt cluster / switchback designs lives.
