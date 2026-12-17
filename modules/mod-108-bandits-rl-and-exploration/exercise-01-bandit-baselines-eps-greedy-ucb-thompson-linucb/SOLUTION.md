# exercise-01 — Bandit Baselines: ε-Greedy, UCB, Thompson Sampling, LinUCB — Reference Solution

## 1. Solution overview

This exercise asks the learner to implement the four baseline
exploration algorithms every recsys engineer should be able to
re-derive on a whiteboard:

1. **ε-greedy** — the "any ML engineer can read this" baseline.
2. **UCB1** — the first finite-time optimal regret bound for the
   stochastic multi-armed bandit (MAB)
   (Auer, Cesa-Bianchi, Fischer, 2002,
   *Finite-time Analysis of the Multiarmed Bandit Problem*).
3. **Thompson Sampling** — Bayesian posterior sampling; competitive
   with UCB in theory and consistently better in production
   according to Chapelle & Li, NIPS 2011,
   *An Empirical Evaluation of Thompson Sampling*.
4. **LinUCB (disjoint-model)** — the contextual bandit from
   Li, Chu, Langford, Schapire, WWW 2010,
   *A Contextual-Bandit Approach to Personalized News Article
   Recommendation*. Introduces per-arm linear models over context
   features and a confidence-bound selector on top.

The deliverable is a self-contained Python simulator that drives
all four policies against a shared synthetic environment, reports
**cumulative regret** and **per-step average reward**, and shows
the qualitative differences the textbooks promise (ε-greedy is
flat-regret; UCB is log-regret with a large constant; TS is
log-regret with a smaller constant; LinUCB wins when arms differ
by context, loses to the stateless baselines when they don't).

Related solutions in this module:
- [exercise-02 — VW contextual bandit](../exercise-02-vw-contextual-bandit-with-logging-and-replay/SOLUTION.md)
  takes LinUCB-style exploration out of a simulator and into a
  logged-feedback loop with offline replay.
- [exercise-03 — ILTCB / decision service](../exercise-03-ilovetoconbandits-and-decision-service-architecture/SOLUTION.md)
  generalises to a cost-sensitive classifier oracle and the
  production serving pattern.

## 2. Implementation

### 2.1 Pipeline shape

```
     ┌────────────────────────────────────────────────────┐
     │ Environment (shared across all policies)           │
     │   - K arms with ground-truth reward distributions  │
     │   - stochastic rewards in [0, 1]                   │
     │   - optional context vector x_t drawn per step     │
     └──────────────┬─────────────────────────────────────┘
                    │ at step t: emit x_t (if any)
                    ▼
     ┌────────────────────────────────────────────────────┐
     │ Policy.select(x_t) -> a_t                          │
     │   ε-greedy  / UCB1 / TS / LinUCB                   │
     └──────────────┬─────────────────────────────────────┘
                    │ a_t
                    ▼
     Environment.reward(a_t, x_t) -> r_t ∈ [0, 1]
                    │
                    ▼
     Policy.update(x_t, a_t, r_t)
                    │
                    ▼
     Logger: (t, policy, a_t, r_t, best_arm_reward_at_t)
                    │
                    ▼
     Metrics: cumulative regret, avg reward, arm-pull histogram
```

Every policy conforms to the same two-method interface:

```python
# policy.py
from abc import ABC, abstractmethod
import numpy as np


class BanditPolicy(ABC):
    """All policies in this exercise implement the same interface.
    The simulator never special-cases a policy; the only thing that
    differs is what update() stores internally."""

    @abstractmethod
    def select(self, t: int, context: np.ndarray | None = None) -> int:
        """Return arm index a_t ∈ [0, K)."""

    @abstractmethod
    def update(self, a: int, r: float,
               context: np.ndarray | None = None) -> None:
        """Record (a, r) and optionally context."""
```

Keeping this interface strict is what lets the same driver report
regret for all four policies — a learner who gives LinUCB a
different signature is giving up the apples-to-apples comparison
that is the whole point of the exercise.

### 2.2 Environment: stochastic MAB + contextual MAB

```python
# env.py
import numpy as np


class BernoulliMAB:
    """K arms with Bernoulli rewards. Sufficient for ε-greedy,
    UCB1, Thompson Sampling comparisons."""

    def __init__(self, means: np.ndarray, seed: int = 0):
        assert np.all((0 <= means) & (means <= 1))
        self.means = means
        self.K = len(means)
        self.rng = np.random.default_rng(seed)

    def pull(self, a: int) -> float:
        return float(self.rng.random() < self.means[a])

    def best_mean(self) -> float:
        return self.means.max()

    def regret_step(self, a: int) -> float:
        return self.best_mean() - self.means[a]


class LinearContextualBandit:
    """K arms, each with its own hidden coefficient vector theta_a ∈ R^d.
    At each step a d-dim context x_t ~ N(0, I) is drawn. Expected reward
    for pulling arm a is clip(x_t . theta_a, 0, 1); observed reward is
    Bernoulli at that probability. This matches the LinUCB paper's
    'disjoint model' setup (per-arm theta_a)."""

    def __init__(self, thetas: np.ndarray, seed: int = 0):
        # thetas: [K, d]
        self.thetas = thetas
        self.K, self.d = thetas.shape
        self.rng = np.random.default_rng(seed)

    def context(self) -> np.ndarray:
        x = self.rng.standard_normal(self.d)
        return x / (np.linalg.norm(x) + 1e-9)        # unit-norm context

    def expected_reward(self, a: int, x: np.ndarray) -> float:
        return float(np.clip(x @ self.thetas[a], 0.0, 1.0))

    def pull(self, a: int, x: np.ndarray) -> float:
        p = self.expected_reward(a, x)
        return float(self.rng.random() < p)

    def regret_step(self, a: int, x: np.ndarray) -> float:
        best = max(self.expected_reward(k, x) for k in range(self.K))
        return best - self.expected_reward(a, x)
```

Two environments, not one. The non-contextual environment is where
ε-greedy / UCB / TS are supposed to perform well; the contextual
environment is where LinUCB is supposed to win and the stateless
policies are supposed to stall at a suboptimal average reward. A
submission that benchmarks only on one environment cannot show the
"LinUCB uses context" claim.

### 2.3 ε-greedy

```python
# epsilon_greedy.py
import numpy as np
from .policy import BanditPolicy


class EpsilonGreedy(BanditPolicy):
    """With probability eps, pull a uniformly random arm; otherwise
    pull the arm with the highest empirical mean. Sutton & Barto,
    Reinforcement Learning (2nd ed.), chapter 2.2."""

    def __init__(self, K: int, eps: float = 0.1,
                 decay: str = "constant", seed: int = 0):
        assert 0.0 <= eps <= 1.0
        self.K = K
        self.eps0 = eps
        self.decay = decay
        self.counts = np.zeros(K, dtype=np.int64)
        self.means = np.zeros(K, dtype=np.float64)
        self.rng = np.random.default_rng(seed)

    def _eps(self, t: int) -> float:
        if self.decay == "constant":
            return self.eps0
        if self.decay == "1/t":
            # Mild schedule: eps_t = min(1, K / t) — guarantees
            # every arm is tried infinitely often but with
            # decaying probability.
            return min(1.0, self.K / max(t, 1))
        raise ValueError(self.decay)

    def select(self, t: int, context=None) -> int:
        if self.rng.random() < self._eps(t):
            return int(self.rng.integers(self.K))
        # Ties broken randomly so arm 0 is not favoured at init.
        best = np.flatnonzero(self.means == self.means.max())
        return int(self.rng.choice(best))

    def update(self, a: int, r: float, context=None) -> None:
        self.counts[a] += 1
        # incremental mean (Sutton & Barto eq. 2.3)
        self.means[a] += (r - self.means[a]) / self.counts[a]
```

Two defensible knobs: the ε value itself and the decay schedule.
Fixed ε = 0.1 is the textbook starting point; a decaying schedule
like ε_t = min(1, K/t) is theoretically preferable but noisier in
small-sample regimes. A reference-quality submission runs both
and shows the gap.

### 2.4 UCB1

```python
# ucb.py
import numpy as np
from .policy import BanditPolicy


class UCB1(BanditPolicy):
    """UCB1 from Auer, Cesa-Bianchi, Fischer (2002):
    pick arm a maximizing  mu_hat_a + sqrt(2 ln t / n_a).
    Initialisation convention: pull each arm once first so that
    n_a > 0 before the first UCB computation."""

    def __init__(self, K: int, c: float = np.sqrt(2.0)):
        self.K = K
        self.c = c
        self.counts = np.zeros(K, dtype=np.int64)
        self.means = np.zeros(K, dtype=np.float64)

    def select(self, t: int, context=None) -> int:
        # Warmup: pull every arm once.
        for a in range(self.K):
            if self.counts[a] == 0:
                return a
        bonus = self.c * np.sqrt(np.log(max(t, 2)) / self.counts)
        ucb = self.means + bonus
        best = np.flatnonzero(ucb == ucb.max())
        # Deterministic tie-break not strictly required; pick lowest
        # index for reproducibility. Compare the random tie-break in
        # ε-greedy — the two policies are testing different things.
        return int(best[0])

    def update(self, a: int, r: float, context=None) -> None:
        self.counts[a] += 1
        self.means[a] += (r - self.means[a]) / self.counts[a]
```

The exploration constant `c` is tunable. The paper proves
regret bounds for `c = sqrt(2)`; sub-Gaussian noise with variance
proxy ≠ 1 should scale `c` accordingly. Learners who hard-code
`c = 2` are not wrong — they are using the bound for a different
noise model; just state which bound you are implementing.

### 2.5 Thompson Sampling (Beta-Bernoulli)

```python
# thompson.py
import numpy as np
from .policy import BanditPolicy


class ThompsonBernoulli(BanditPolicy):
    """Beta(alpha_a, beta_a) posterior over each arm's success
    probability. Update: alpha += r, beta += 1 - r. Sampling: draw
    one theta_a ~ Beta(alpha_a, beta_a) per arm, pull the argmax.
    Chapelle & Li, NIPS 2011, 'An Empirical Evaluation of Thompson
    Sampling'."""

    def __init__(self, K: int, alpha0: float = 1.0, beta0: float = 1.0,
                 seed: int = 0):
        self.K = K
        # Beta(1, 1) == Uniform(0, 1). A learner who sets alpha0 = 0
        # breaks the conjugate update (alpha stays at the prior
        # until the first success) — keep the prior away from 0.
        self.alpha = np.full(K, alpha0, dtype=np.float64)
        self.beta = np.full(K, beta0, dtype=np.float64)
        self.rng = np.random.default_rng(seed)

    def select(self, t: int, context=None) -> int:
        samples = self.rng.beta(self.alpha, self.beta)
        return int(samples.argmax())

    def update(self, a: int, r: float, context=None) -> None:
        self.alpha[a] += r
        self.beta[a] += 1.0 - r
```

TS extends to Gaussian rewards (Normal-Gamma prior) and to
contextual bandits via Bayesian linear regression — see LinTS in
the extension exercises. The Beta-Bernoulli case is what the
Chapelle & Li paper empirically evaluates and is the version the
reviewer is expected to see here.

### 2.6 LinUCB (disjoint model)

```python
# linucb.py
import numpy as np
from .policy import BanditPolicy


class LinUCBDisjoint(BanditPolicy):
    """Per-arm ridge regression + confidence bound.
    Li, Chu, Langford, Schapire (WWW 2010):
      A_a := I_d  (ridge-penalised Gram matrix for arm a)
      b_a := 0_d  (response sum for arm a)
    At selection time, given context x:
      theta_a_hat = A_a^-1 b_a
      p_a         = theta_a_hat . x + alpha * sqrt(x . A_a^-1 . x)
      choose argmax_a p_a
    After observing reward r_t for arm a_t:
      A_{a_t} += x x^T
      b_{a_t} += r_t x
    """

    def __init__(self, K: int, d: int, alpha: float = 1.0):
        self.K = K
        self.d = d
        self.alpha = alpha
        self.A = np.stack([np.eye(d) for _ in range(K)])      # [K, d, d]
        self.b = np.zeros((K, d))

    def select(self, t: int, context: np.ndarray) -> int:
        x = context
        ucbs = np.empty(self.K)
        for a in range(self.K):
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            mean = float(theta @ x)
            bonus = self.alpha * float(np.sqrt(x @ A_inv @ x))
            ucbs[a] = mean + bonus
        return int(ucbs.argmax())

    def update(self, a: int, r: float, context: np.ndarray) -> None:
        x = context
        self.A[a] += np.outer(x, x)
        self.b[a] += r * x
```

Two LinUCB details a reviewer should check:

1. **`A_a` starts at `I_d`, not `0`.** The ridge penalty is what
   makes `A_a` invertible from the very first step. A learner who
   starts `A_a = 0` hits `np.linalg.inv` on a singular matrix on
   step 1.
2. **`alpha` controls exploration.** The paper shows how to pick
   `alpha = 1 + sqrt(ln(2/delta) / 2)` for confidence `1 - delta`.
   `alpha = 1.0` is a reasonable default; `alpha = 0.0` reduces
   LinUCB to greedy per-arm ridge regression and is a useful
   ablation.

The disjoint model uses K separate `(A_a, b_a)` pairs — no
parameter sharing across arms. The paper also defines a **hybrid
model** with shared features; that is bonus material, not in
scope for this exercise.

### 2.7 Simulator driver

```python
# driver.py
import numpy as np


def simulate(env, policy, horizon: int, contextual: bool = False,
             seed: int = 0):
    """Return (regret_curve, reward_curve) each of length `horizon`.
    regret_curve[t] is the per-step regret; cumulative is .cumsum().
    """
    rng = np.random.default_rng(seed)       # not used by policy; here for
                                             # future reproducibility hooks
    regret = np.zeros(horizon)
    reward = np.zeros(horizon)
    for t in range(1, horizon + 1):
        x = env.context() if contextual else None
        a = policy.select(t, x)
        r = env.pull(a, x) if contextual else env.pull(a)
        reg = env.regret_step(a, x) if contextual else env.regret_step(a)
        policy.update(a, r, x)
        regret[t - 1] = reg
        reward[t - 1] = r
    return regret, reward
```

The driver does the one thing the reviewer cares about: it never
leaks the ground-truth means into the policy. The policy only ever
sees `(a, r, x)`.

### 2.8 Experiment configuration

```python
# experiment.py
import numpy as np

HORIZON = 10_000
N_RUNS = 50                                    # average over 50 seeds
K = 10

# Non-contextual means: one 'best' arm and nine competitors.
# Spacing matters: UCB and TS beat eps-greedy more decisively when
# the suboptimality gaps are small, because the stateless baselines
# can't tell which arm is best without lots of pulls.
BERN_MEANS = np.array([0.50, 0.48, 0.46, 0.44, 0.42,
                       0.40, 0.38, 0.36, 0.34, 0.32])

# Contextual: d = 5, per-arm theta drawn once and fixed.
D = 5
rng_setup = np.random.default_rng(42)
THETAS = rng_setup.standard_normal((K, D))
THETAS /= np.linalg.norm(THETAS, axis=1, keepdims=True)
```

Average over `N_RUNS ≥ 20`. A single seed is meaningless for a
Thompson Sampling comparison because TS is a randomized policy —
one seed can make it look either worse or better than UCB. Report
the **mean and a 95 % confidence band** across seeds.

## 3. Validation steps

1. **Interface compliance.** Every policy must accept the same
   `(t, context=None)` signature on `select` and the same
   `(a, r, context=None)` on `update`. A unit test instantiates all
   four and calls `select(1)` and `update(0, 0.5)` with no error.
2. **Non-contextual regret ordering.** On the Bernoulli environment
   averaged over ≥ 20 runs at horizon 10 000:
   - ε-greedy (constant ε = 0.1) has **linear** cumulative regret
     (approximately `ε * Δ̄ * T`, where Δ̄ is the average
     suboptimality gap across arms).
   - UCB1 and Thompson Sampling have **sublinear** cumulative
     regret (the Lai-Robbins lower bound is O(log T); both policies
     are O(log T) in theory).
   - Thompson Sampling typically has the smaller constant on the
     Bernoulli case (consistent with Chapelle & Li 2011's empirical
     finding). This is a trend, not a theorem — report the number.
3. **Contextual environment, LinUCB wins.** On the
   `LinearContextualBandit`, LinUCB's cumulative regret curve bends
   below the three context-free policies by the end of horizon.
   ε-greedy / UCB / TS plateau at a non-zero per-step regret
   because they cannot use `x_t`. If LinUCB does **not** win, the
   most likely bugs are (a) `A_a = 0` initialisation,
   (b) `context` not passed into `update`, or (c) context not unit-
   norm so `x A_a^-1 x` dominates the UCB bonus.
4. **Averaging over seeds.** The regret plot shows a **95 % CI
   band**, not a single run. A submission with a single run and no
   band is not a valid comparison — TS and UCB cross on single-
   seed plots.
5. **Arm-pull histogram.** For UCB and TS on the Bernoulli env:
   > 60 % of pulls on the best arm by the end of horizon. For
   ε-greedy with ε = 0.1: ≈ 90 % of the greedy pulls go to the
   best arm, but the ε fraction is uniform, so the overall best-
   arm fraction is roughly `0.9 * 1 + 0.1 * 1/K = 0.91`. Report
   these.
6. **LinUCB sanity: A_a is SPD.** At every step, assert
   `np.all(np.linalg.eigvalsh(A_a) > 0)` for each arm. A broken
   update (e.g., `A_a -= np.outer(x, x)`) will surface here.
7. **Determinism.** Fix all seeds (env, policy, numpy global, any
   RNG used by plotting). Two runs with the same seed produce the
   same regret curve to the last bit.
8. **Horizon sensitivity.** Run the same policies at horizons
   1 000 / 10 000 / 100 000. ε-greedy's curve stays linear; UCB /
   TS curves get visibly more sublinear. If UCB looks linear at
   horizon 100 k, `c` is too large or the warmup pass is being
   repeated every step.
9. **ε-greedy sanity under ε = 0.** With `ε = 0`, the policy is
   pure greedy and gets stuck on whichever arm was lucky first.
   This should be a visible regret regression — if ε = 0 looks
   fine, the policy is silently exploring somewhere.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| ε-greedy correctness (incremental mean, ε schedule, random tie-break) | Picks arm 0 on ties / recomputes mean from scratch | Works but no decay option | Correct + both constant and decaying ε reported |
| UCB1 correctness (I, incremental mean, bonus formula) | Missing warmup / broken bonus | UCB bonus present but `c` not stated | Correct formula, warmup, `c` justified |
| Thompson Sampling correctness (Beta prior, conjugate update) | Draws one sample and reuses for all arms | Correct update, wrong prior | Beta(1,1), per-arm sample per step, prior defended |
| LinUCB correctness (`A_a = I`, per-arm ridge, UCB bonus) | Singular matrix on step 1 / `A_a = 0` | Works but bonus coefficient hard-coded | Correct init, `alpha` tunable, contextual env shown |
| Uniform policy interface | Each policy has its own signature | Signatures almost match | Identical `select` / `update` signatures; one driver for all |
| Experiment: multi-seed averaging + CI bands | Single run | Multiple runs, no CI | ≥ 20 runs, 95 % CI bands on all plots |
| Non-contextual regret ordering reproduced | ε-greedy looks sublinear (wrong) | Ordering unclear from plot | eps linear, UCB/TS sublinear, TS ≲ UCB on constant |
| Contextual experiment: LinUCB wins | LinUCB loses on contextual env | LinUCB wins but by noise-level margin | Clear separation between LinUCB and stateless baselines |
| Reporting: plots + numbers + seeds + horizon | Plot only | Plot + numbers | Plot, final cumulative regret numbers, seeds, horizon |
| Writeup: when each policy is preferable | One-liner | Trade-off table | Table + rules of thumb (K small, context informative, etc.) |

A reference-quality submission scores **≥ 14/20** with no zero rows.

## 5. Common mistakes

- **Comparing policies at a single seed.** Thompson Sampling and
  UCB cross each other on individual seeds. Without averaging, the
  learner can "prove" either one is better.
- **ε-greedy with ε = 0.** Pure greedy sticks on the first lucky
  arm. If the plot does not regress compared to ε = 0.1, something
  else in the policy is exploring — audit `select`.
- **UCB without the warmup pull.** On step 1, `counts[a] = 0` for
  all arms; the bonus `sqrt(ln t / 0)` is `inf` everywhere and the
  tie-break picks arm 0. The policy spends the first K steps on
  arm 0 instead of sampling every arm once. Average regret looks
  fine on small K; blows up as K grows.
- **LinUCB with `A_a = 0`.** Singular matrix on step 1. The
  textbook formulation is "A_a is `I_d` plus the sum of outer
  products"; the `I_d` is the ridge penalty.
- **LinUCB with context not passed to `update`.** Policy selects
  using `x` but updates only `(a, r)`. Regret is identical to a
  bandit that ignores context — the bug is silent.
- **Thompson Sampling with `alpha0 = 0`.** `Beta(0, b)` is
  degenerate; the posterior only moves after the first success.
  If the first K pulls all fail, every arm has posterior
  `Beta(0, 1)`, every `rng.beta` draw is 0, and the policy picks
  arm 0 forever.
- **Unit-norm contexts assumed but not enforced.** LinUCB's
  exploration bonus is `alpha * sqrt(x A^-1 x)`; if `|x|` varies
  across steps, the bonus does too, and the comparison to a
  stateless UCB (which has a horizon-indexed bonus) is apples to
  oranges. Either fix `|x| = 1` in the environment or state that
  you absorbed `|x|` into `alpha`.
- **Reporting final regret only, not a curve.** A final-regret
  number can hide a policy that was good early and bad late (or
  vice versa). Always plot the curve and the per-step reward.
- **Treating the Bernoulli environment as stationary when the
  MAB claim is drift.** This exercise is stationary — but the
  learner should know that the baselines above all assume
  stationarity. Non-stationary bandits need sliding-window
  estimators or discounted means; flag this in the writeup.
- **Ignoring the Lai-Robbins lower bound in the writeup.** A
  policy can't beat O(log T); TS and UCB are known to match that
  rate up to constants. A submission that claims "my UCB variant
  is O(1)" is wrong.

## 6. References

- **Sutton, R. S. and Barto, A. G. *Reinforcement Learning: An
  Introduction*, 2nd ed.** MIT Press, 2018. Chapter 2 covers
  ε-greedy, UCB, and sample-average incremental updates.
  <http://incompleteideas.net/book/the-book-2nd.html>
- **Auer, P., Cesa-Bianchi, N., and Fischer, P.**
  "Finite-time Analysis of the Multiarmed Bandit Problem."
  *Machine Learning*, 47(2–3):235–256, 2002. UCB1 and its
  regret bound.
  <https://link.springer.com/article/10.1023/A:1013689704352>
- **Chapelle, O. and Li, L.** "An Empirical Evaluation of
  Thompson Sampling." NIPS 2011.
  <https://papers.nips.cc/paper/2011/hash/e53a0a2978c28872a4505bdb51db06dc-Abstract.html>
- **Li, L., Chu, W., Langford, J., and Schapire, R. E.**
  "A Contextual-Bandit Approach to Personalized News Article
  Recommendation." WWW 2010. LinUCB and the disjoint / hybrid
  model definitions. <https://arxiv.org/abs/1003.0146>
- **Lai, T. L. and Robbins, H.** "Asymptotically efficient
  adaptive allocation rules." *Advances in Applied Mathematics*,
  6(1):4–22, 1985. The O(log T) lower bound every baseline here
  is compared against.
- **OWASP Machine Learning Security Top 10.** ML02 (Data
  Poisoning) applies: the reward signal fed to a bandit is
  user-generated; a poisoning actor can inflate the apparent
  mean of a chosen arm by issuing synthetic rewards.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** The "Poison Training Data" technique maps
  directly to reward-channel manipulation against an online
  bandit. <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** The Measure function
  frames the regret / reward panel as the trustworthy-metric
  reporting surface; drift in those metrics is the retraining
  signal picked up by the serving pattern in mod-111.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-107 [exercise-05 — SNIPS / DR](../../mod-107-learning-to-rank-and-counterfactual-eval/exercise-05-snips-and-doubly-robust-off-policy-estimators-on-kuairec/SOLUTION.md) —
  off-policy estimators that evaluate the policies here on logged
  feedback instead of live traffic.
- Mod-108 [exercise-02 — VW contextual bandit](../exercise-02-vw-contextual-bandit-with-logging-and-replay/SOLUTION.md) —
  takes the contextual bandit idea from LinUCB into a
  logging + replay loop with a production library.
