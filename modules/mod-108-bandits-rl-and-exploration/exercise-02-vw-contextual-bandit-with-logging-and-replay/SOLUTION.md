# exercise-02 — Vowpal Wabbit Contextual Bandit with Logging and Replay — Reference Solution

## 1. Solution overview

This exercise moves from the hand-rolled policies in
[exercise-01](../exercise-01-bandit-baselines-eps-greedy-ucb-thompson-linucb/SOLUTION.md)
to a production-grade contextual bandit library: **Vowpal Wabbit
(VW)**. The learner trains a contextual bandit policy with VW,
logs decisions in the **4-tuple format**
`(context, action, probability, cost)` that VW expects, and
**replays** the logs offline to estimate the value of a new
policy without a live A/B test. VW is the toolkit that popularised
the contextual-bandit-with-logging pattern via the Microsoft
"Decision Service" line of work (Agarwal et al., *Making
Contextual Decisions with Low Technical Debt*, 2016).

The deliverable is:

1. A **VW training command** that fits a contextual bandit policy
   on a small open dataset (RCV1 one-vs-all / MovieLens 1M as a
   multi-class → contextual bandit reduction / UCI mushroom are
   typical).
2. A **logging schema** that writes 4-tuples to disk in VW's
   `--cb_adf` format, including the **propensity** of the logged
   action under the behaviour policy.
3. An **offline replay / off-policy evaluation (OPE)** routine
   that reads the log, scores a candidate new policy, and reports
   its estimated expected reward via **Inverse Propensity Scoring
   (IPS)** and the **Direct Method (DM)**, i.e. VW's
   `--cb_explore --eval` or an equivalent hand-rolled IPS.
4. A **rejection-sampling replay** (Li, Chu, Langford, Wang,
   WSDM 2011, *Unbiased Offline Evaluation of Contextual-bandit-
   based News Article Recommendation Algorithms*) for the case
   where the behaviour policy was uniformly random.
5. A one-page writeup on **which estimator to trust when** —
   propensity known vs unknown, overlap good vs poor, reward
   model well-specified vs not.

A production-shaped submission ends with VW emitting a model file
that would be loaded by an online serving process, and an offline
report that predicts whether the new policy is worth exposing to
live traffic. "VW trained, no evaluation" is not reference
quality; "evaluation only, no logs" is not reference quality.

Related solutions:
- [exercise-01](../exercise-01-bandit-baselines-eps-greedy-ucb-thompson-linucb/SOLUTION.md)
  — the hand-rolled policies VW abstracts over.
- [exercise-03](../exercise-03-ilovetoconbandits-and-decision-service-architecture/SOLUTION.md)
  — the full decision-service architecture of which this
  logging + replay pattern is the data-plane half.

## 2. Implementation

### 2.1 Pipeline shape

```
  behaviour policy π_b (uniform or ε-greedy or VW's own explore)
                 │
                 ▼
  ┌──────────────────────────────────────────────────────────┐
  │ Online loop (simulation of production traffic)           │
  │   x_t ← context                                          │
  │   a_t ← π_b(x_t)                                         │
  │   p_t ← P[π_b picks a_t | x_t]      ← must be stored!    │
  │   r_t ← env.reward(x_t, a_t)   (observed cost = -r_t)    │
  │   log line: (shared x, (cost, prob | action features)…)  │
  └────────────────────┬─────────────────────────────────────┘
                       ▼
         VW log file (CB-ADF or CB format on disk)
                       ▼
  ┌──────────────────────────────────────────────────────────┐
  │ Train: vw -d log.vw --cb_adf --cb_type ips -f model.vw   │
  │  (or --cb_type dr / mtr; defaults differ by VW version)  │
  └────────────────────┬─────────────────────────────────────┘
                       ▼
  Offline evaluation for a new policy π_e:
    IPS:   V_IPS  = mean_t  r_t · 1[π_e(x_t)=a_t] / p_t
    DM:    V_DM   = mean_t  r_hat(x_t, π_e(x_t))
    DR:    V_DR   = V_DM + mean_t (r_t - r_hat(x_t,a_t)) ·
                              1[π_e(x_t)=a_t] / p_t
```

The whole exercise is a reminder that **a contextual-bandit log
is not a supervised-learning log**: the log line must carry the
propensity of the logged action, and the evaluator must only
count steps on which π_e agrees with π_b (IPS) or must mix in a
reward model (DR). A learner who ignores propensity cannot
unbias the evaluation.

### 2.2 VW log format: CB-ADF (action-dependent features)

VW accepts two equivalent formats for contextual bandits; the
newer, more expressive one is **cb-adf** — "Contextual Bandit
with Action-Dependent Features". Each event is a block of lines
separated by a blank line.

```
shared |Context ctx_feat_1:0.3 ctx_feat_2:1.0 user_region=US
0:0.0:0.33 |Action action_feat_a1 action_feat_a2
          |Action action_feat_b1 action_feat_b2
          |Action action_feat_c1 action_feat_c2
```

Semantics:
- `shared |Context ...` — features common to the decision
  (user, request, device, time-of-day). The leading `shared`
  keyword is a VW convention that tells it the following
  namespaces are shared across every action.
- One `|Action ...` line per candidate action. The **action
  that was chosen** gets a `cost:probability` prefix *before*
  its first namespace (`0:0.0:0.33` above). Unchosen actions
  have no prefix.
- `cost` is VW's convention. It's a **cost** — *negative*
  reward. If reward is 1 for a click and 0 for no click, then
  `cost = -1` on a click and `cost = 0` otherwise. A learner
  who writes `reward` here is minimising clicks.
- `probability` is the **propensity** `π_b(a | x)` of the
  behaviour policy at logging time. For uniform logging across
  three arms, every chosen action has `probability = 0.33`.

An alternate, shorter format — plain `--cb` — writes
`action:cost:probability | features` on one line and is used
when the action set is fixed and small. Prefer `--cb_adf` for
anything that has per-action features (per-article or per-item
candidates), because it is the format VW's production tooling
(Azure Personalizer, VW-serving) consumes.

```python
# vw_logger.py
from pathlib import Path


def emit_cb_adf_event(f, shared_features: dict[str, float],
                       actions: list[dict[str, float]],
                       chosen_idx: int, cost: float, prob: float) -> None:
    """Write one CB-ADF event block to f. `cost` is VW's convention:
    cost = -reward.  `prob` is the probability that the behaviour
    policy chose `chosen_idx` given `shared_features`.

    Required invariants (checked upstream in `log_decision`):
    - chosen_idx is a valid action index
    - 0 < prob <= 1 (VW rejects 0 and negative probabilities)
    - every feature value is finite
    """
    def fmt(ns: str, feats: dict[str, float]) -> str:
        toks = [f"{k}:{v}" for k, v in feats.items()]
        return f"|{ns} " + " ".join(toks)

    f.write("shared " + fmt("Context", shared_features) + "\n")
    for i, a_feats in enumerate(actions):
        prefix = f"{cost}:{prob} " if i == chosen_idx else ""
        f.write(prefix + fmt("Action", a_feats) + "\n")
    f.write("\n")                # blank line separator between events


def log_decision(logfile: Path, *, context, actions, chosen, prob, reward):
    """Convert (reward) to VW's (cost = -reward) and append one event.
    Enforce the invariants VW relies on so bad lines never reach the
    trainer — `assert_called_once` style, not try/except, because
    silent log corruption is exactly the kind of bug propensity
    weighting cannot survive."""
    assert 0 < prob <= 1.0, f"prob must be in (0, 1], got {prob}"
    assert 0 <= chosen < len(actions)
    cost = -float(reward)
    with logfile.open("a") as f:
        emit_cb_adf_event(f, context, actions,
                           chosen_idx=chosen, cost=cost, prob=prob)
```

Three things a reviewer should look for:

- **Propensity is positive.** VW rejects `probability = 0`
  (division by zero in IPS) and treats missing probability as
  "I don't know the behaviour policy" (which disables unbiased
  estimators). A learner who logs `prob = 0.0` for a
  "deterministic" behaviour policy is logging unusable data.
- **Cost, not reward.** VW minimises cost. Swapping the sign
  silently flips the policy; the metric numbers look sane but
  the deployed policy is maximising negative clicks.
- **Exactly one action per event carries `cost:prob`.** VW
  will happily train on events with none (uninformative — no
  signal) or multiple (undefined — "which action was taken?").
  The emitter enforces this.

### 2.3 Behaviour policy during logging

The simplest reference behaviour policy is **uniform random over
K arms** — every event has `prob = 1 / K`. This maximises
coverage (overlap, in OPE terms) at the cost of expected reward
during the logging window. More realistic production behaviour
policies are **ε-greedy over a baseline model** or
**softmax with temperature τ**; both record a non-uniform `prob`
per event.

```python
# behaviour.py
import numpy as np


class UniformBehaviour:
    def __init__(self, K: int, seed: int = 0):
        self.K = K
        self.rng = np.random.default_rng(seed)
        self.p = 1.0 / K

    def act(self, context):
        a = int(self.rng.integers(self.K))
        return a, self.p


class EpsilonGreedyBehaviour:
    """Explore with probability eps uniformly; otherwise act greedily
    under a scoring model h: context -> np.ndarray[K].  Returns
    (action, propensity).  Propensity accounts for the fact that
    the greedy arm *also* gets the eps/K uniform mass."""

    def __init__(self, K: int, eps: float, h, seed: int = 0):
        self.K = K
        self.eps = eps
        self.h = h
        self.rng = np.random.default_rng(seed)

    def act(self, context):
        if self.rng.random() < self.eps:
            a = int(self.rng.integers(self.K))
        else:
            a = int(np.argmax(self.h(context)))
        greedy = int(np.argmax(self.h(context)))
        # p = eps/K + (1-eps)*1[a == greedy]
        p = self.eps / self.K + (1.0 - self.eps) * float(a == greedy)
        return a, p
```

The ε-greedy case is where propensity accounting gets interesting:
the greedy arm carries both the exploitation mass `(1 - eps)` and
its share of the uniform exploration mass `eps / K`. A learner
who records `prob = 1 - eps` on greedy pulls and `prob = eps / K`
on exploration pulls is logging a propensity that does not sum to
1 across actions — arithmetic is wrong, IPS downstream is biased.

### 2.4 VW training command

Train the policy on the log file:

```bash
# Train a cb-adf policy, ips cost-type, 1 pass:
vw --cb_adf --cb_type ips \
   -d data/logs.vw \
   -f models/policy.vw \
   --save_resume

# For a fixed-K action set with no per-action features, the older
# --cb flag is one-line-per-event and works as well:
vw --cb 10 --cb_type ips \
   -d data/logs_cb10.vw \
   -f models/policy_cb10.vw
```

`--cb_type` picks the training estimator VW uses *inside* its
training loop (the one that turns a 4-tuple into a loss for a
regressor). The three options a reviewer should know:

- **`--cb_type ips`** — Inverse propensity scoring. Default in
  older VW; still the workhorse. Unbiased, high variance.
- **`--cb_type dr`** — Doubly robust (Dudík, Langford, Li, ICML
  2011). Fits a reward model and uses IPS only to correct it.
  Unbiased if either the reward model or the propensity is
  correct; typically lower variance than IPS.
- **`--cb_type mtr`** — "Multi-task regression"; trains the
  regressor only on the chosen arm. Lowest variance, biased —
  use only if you plan to evaluate with a separate estimator.

Default depends on VW version; **state the version** in the
submission and the chosen `--cb_type` with a one-line defence.

To **evaluate** a new policy against the log (without training a
new one), use:

```bash
# Evaluate the trained policy on the same data, no learning.
vw -t --cb_adf -d data/logs.vw -i models/policy.vw --cbify ...
```

VW's exact CLI for OPE varies by version — see the "References"
below for the manual. The rest of this document uses a hand-
rolled estimator so the arithmetic is auditable.

### 2.5 Offline replay estimators (hand-rolled, auditable)

```python
# ope.py
import numpy as np


def ips(logs, policy) -> float:
    """Inverse Propensity Scoring. Unbiased if propensity is correct
    and policy's support is contained in the behaviour policy's.
      V_IPS = (1/T) Σ_t  r_t · 1[π_e(x_t) = a_t] / p_t
    Every term is zero unless the evaluation policy agrees with the
    logged action; those agreement events are called 'matches'."""
    total, n = 0.0, 0
    for (x, a, p, r) in logs:
        if policy(x) == a:
            total += r / max(p, 1e-9)
        n += 1
    return total / max(n, 1)


def snips(logs, policy) -> float:
    """Self-Normalised IPS (Swaminathan & Joachims, NIPS 2015).
    Divides by the sum of matched importance weights instead of T.
    Biased in finite samples, lower variance; converges to V_IPS.
    Useful when matches are rare."""
    num = 0.0
    den = 0.0
    for (x, a, p, r) in logs:
        if policy(x) == a:
            w = 1.0 / max(p, 1e-9)
            num += r * w
            den += w
    return num / max(den, 1e-9)


def direct_method(logs, reward_model) -> float:
    """Direct Method: fit r_hat(x, a) on the log and average
    r_hat(x, π_e(x)) over held-out contexts. Biased if r_hat is
    wrong; useful when matches are rare and we accept some bias."""
    # Caller trains reward_model on a training split; this function
    # evaluates it on the held-out split.
    preds = [reward_model(x, policy(x)) for (x, *_rest) in logs]
    return float(np.mean(preds))


def doubly_robust(logs, policy, reward_model) -> float:
    """Doubly Robust (Dudík, Langford, Li, ICML 2011). Unbiased if
    *either* the propensity *or* the reward model is correct."""
    total = 0.0
    n = 0
    for (x, a, p, r) in logs:
        dm = reward_model(x, policy(x))
        if policy(x) == a:
            dm += (r - reward_model(x, a)) / max(p, 1e-9)
        total += dm
        n += 1
    return total / max(n, 1)
```

Four estimators, picked for the four regimes the writeup is
expected to cover:

| estimator | unbiased if … | variance | use when |
|-----------|---------------|----------|----------|
| IPS       | propensity known & overlap good | high | you fully trust the logging |
| SNIPS     | ditto; biased in finite N | lower | matches are rare |
| DM        | reward model correct | low | logging propensity is unknown |
| DR        | *either* propensity or r_hat correct | medium | the defensible default |

### 2.6 Rejection-sampling replay (Li et al. 2011)

For the special case of **uniform random logging**, there is a
cleaner estimator than IPS: **rejection sampling**. Walk the log
in order; for each event, run π_e on the context; if π_e picks
the same arm as the log, *accept* the event and move its reward
into the estimator; otherwise discard and move on.

```python
# rejection_replay.py
def replay_uniform(logs, policy) -> tuple[float, int]:
    """Only valid when logs were produced by a UNIFORM behaviour
    policy over the SAME action set π_e sees.  Returns (mean reward,
    # accepted events).
    Li, Chu, Langford, Wang (WSDM 2011): 'Unbiased Offline
    Evaluation of Contextual-bandit-based News Article
    Recommendation Algorithms'. The estimator is unbiased for the
    expected reward of π_e on any single context because the
    behaviour policy was uniform (every action equally likely to
    be logged)."""
    rewards = []
    for (x, a, _p, r) in logs:
        if policy(x) == a:
            rewards.append(r)
    if not rewards:
        return 0.0, 0
    return float(sum(rewards) / len(rewards)), len(rewards)
```

This is the estimator Yahoo used in the LinUCB news-article paper
to evaluate learned policies on logged uniform-random traffic.
It is **not** usable on non-uniform logs: a hand-rolled check
that every logged event has `p == 1 / K` should guard the
function.

### 2.7 Harness: generate logs → train VW → evaluate

```python
# harness.py
from pathlib import Path
from vw_logger import log_decision
from behaviour import UniformBehaviour


def run_logging(env, horizon: int, K: int, out: Path, seed: int = 0):
    out.unlink(missing_ok=True)
    behaviour = UniformBehaviour(K=K, seed=seed)
    log_rows = []
    for _ in range(horizon):
        x = env.context()
        a, p = behaviour.act(x)
        r = env.reward(x, a)
        # Context + per-action feature dicts the logger needs.
        ctx_feats = {f"ctx_{i}": float(v) for i, v in enumerate(x)}
        action_feats = [{f"arm_{i}_f": 1.0} for i in range(K)]
        log_decision(out, context=ctx_feats, actions=action_feats,
                     chosen=a, prob=p, reward=r)
        log_rows.append((x, a, p, r))
    return log_rows
```

Then call VW:

```bash
vw --cb_adf --cb_type dr -d logs.vw -f policy.vw --save_resume
```

and reload the policy in Python via the `vowpalwabbit` package
for in-process OPE on a held-out split of the logs.

## 3. Validation steps

1. **Log integrity.** Every event in the VW log has exactly one
   `cost:probability` prefix. Assert this with a one-shot linter
   over the log file.
2. **Propensity bounds.** `0 < p <= 1` for every logged event.
   `0` breaks IPS; `> 1` is a propensity-accounting bug.
3. **Cost sign.** For a click dataset, `cost = -1` on a click and
   `cost = 0` otherwise. Spot-check with a hand grep: `grep -c
   '^-1:' logs.vw` should match the known click count.
4. **VW trains without rejecting lines.** `vw -d logs.vw --cb_adf
   --cb_type ips -f /dev/null 2>&1 | grep -i "warning\|error"`
   returns no lines. VW is tolerant of bad input and will skip
   malformed events silently; the writeup should state the
   accepted/skipped counts VW prints at the end of a run.
5. **IPS vs rejection-sampling agree under uniform logging.** On
   a uniform-random log, `ips(logs, π_e)` and
   `replay_uniform(logs, π_e)` should agree to within sampling
   noise. If they don't, one of the two is implemented wrong —
   usually IPS is forgetting the `1[π_e(x) = a]` match indicator.
6. **DR has lower variance than IPS.** Run both over ≥ 20 seeds
   on the same log; DR's across-seed std is smaller than IPS's.
   If they match, the reward model is identity or constant and
   DR has degenerated to IPS.
7. **Overlap check.** For every context in the log, assert that
   the evaluation policy's chosen arm has `p > 0` in the
   behaviour policy. If not, that event is **not evaluable** by
   IPS — flag it in the report. "effective sample size =
   `(Σ w)^2 / Σ w^2`" is the one-number summary of overlap; log
   it alongside V_IPS.
8. **Reproducibility.** Seed the environment, the behaviour
   policy, and VW (`--random_seed N`). Two end-to-end runs
   produce identical log-line counts and identical reported
   V_IPS / V_DR.
9. **Deterministic policy edge case.** If π_e is deterministic
   and the log is uniform, the fraction of matched events is
   roughly `1 / K`. Report this fraction; it's the first-order
   check that evaluation is happening on enough data.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| VW log format correctness (CB-ADF or CB) | Wrong separator, wrong prefix | Format valid but missing propensity | Exactly one `cost:prob` per event; propensities positive |
| Cost vs reward convention | Logs reward with VW's trainer | Cost used but sign unclear | Cost = -reward, verified against click counts |
| Behaviour policy records propensity correctly | `prob = 1` always | Uniform correct but ε-greedy wrong | Both uniform and ε-greedy propensities correct |
| VW training command and `--cb_type` defended | Command runs, no justification | Default `--cb_type` with no comment | `--cb_type` chosen and defended (ips / dr / mtr trade-offs) |
| IPS implementation | Missing match indicator | Correct but no safeguard against `p = 0` | Correct, defended, clipped / documented |
| At least two OPE estimators compared | One estimator | IPS + SNIPS (or IPS + DM) | IPS + DM + DR; trade-off table |
| Rejection sampling for uniform logs | Not present | Present but silently applied to non-uniform logs | Present + guards against non-uniform behaviour |
| Reproducibility | No seeds | Env seeded | Env + behaviour + VW seeded; counts reproducible |
| Reporting | Just a number | Numbers for one estimator | Point estimates + variance bands across seeds |
| Writeup: estimator choice table | Missing | Table of estimators | Table + rules of thumb for picking |

A reference-quality submission scores **≥ 14/20** with no zero rows.

## 5. Common mistakes

- **Logging reward with the cost flag.** VW is minimising cost;
  log cost = -reward or your trained policy will minimise click-
  through rate. The deployed policy looks "trained"; the live
  metric tanks.
- **`probability = 0`.** VW silently skips these events (or crashes,
  depending on version). IPS downstream divides by zero. Fix:
  clamp the behaviour policy to always assign ≥ some ε to every
  action, and record that ε honestly.
- **Treating propensity as 1 for a greedy behaviour policy.** A
  purely greedy baseline has no overlap with any other policy;
  the IPS estimator for a non-matching event is zero, for a
  matching event is 1. The resulting estimate is "V_π_e = frac
  of events where π_e matched the baseline" — garbage.
  You cannot unbias an evaluation from a deterministic log.
- **Random split of the log for OPE.** The log is an interactive
  trajectory; random-splitting it is fine for IPS (each event is
  independent conditional on its context) but **not** for the
  direct method's reward model fit — a future-leak means the
  held-out V_DM is optimistic. A time-based split is safer.
- **Missing `1[π_e(x) = a]` match indicator.** IPS without the
  indicator sums `r_t / p_t` over every event and returns the
  behaviour policy's own value — not the evaluation policy's.
  The bug is silent; the number looks reasonable.
- **Confusing DM and DR.** DR *starts* from DM and adds an IPS
  correction only on matched events. A learner who writes
  `V = IPS + DM` is implementing neither.
- **Rejection sampling applied to non-uniform logs.** The
  estimator is only unbiased when the logging distribution is
  uniform. Applied to ε-greedy logs it over-weights the greedy
  arm. Guard the function.
- **Propensities don't sum to 1.** An ε-greedy behaviour policy
  that records `p = 1 - eps` for greedy and `p = eps / K` for
  exploration ignores the fact that the greedy arm also inherits
  `eps / K` of exploration mass. Sum of propensities across the
  K arms should equal 1; test it.
- **No overlap diagnostic.** A V_IPS number alone is not
  evidence. Report the fraction of matched events and the
  effective sample size; without them the reviewer cannot
  tell whether the estimate is a tight 95 % CI or a single
  event's reward.

## 6. References

- **Agarwal, A., Bird, S., Cozowicz, M., Hoang, L., Langford, J.,
  et al.** "Making Contextual Decisions with Low Technical Debt."
  Microsoft Research TR / arXiv 1606.03966, 2016.
  Introduces the Decision Service and the 4-tuple logging
  pattern this exercise uses. <https://arxiv.org/abs/1606.03966>
- **Dudík, M., Langford, J., Li, L.** "Doubly Robust Policy
  Evaluation and Learning." ICML 2011.
  <https://arxiv.org/abs/1103.4601>
- **Li, L., Chu, W., Langford, J., Wang, X.** "Unbiased Offline
  Evaluation of Contextual-bandit-based News Article
  Recommendation Algorithms." WSDM 2011. Rejection-sampling
  replay. <https://arxiv.org/abs/1003.5956>
- **Swaminathan, A. and Joachims, T.** "The Self-Normalized
  Estimator for Counterfactual Learning." NIPS 2015. SNIPS.
  <https://papers.nips.cc/paper/2015/hash/39027dfad5138c9ca0c474d71db915c3-Abstract.html>
- **Vowpal Wabbit documentation** — contextual bandits tutorial
  and CLI reference. VW is maintained by the VW team (originally
  Microsoft Research; now community).
  <https://vowpalwabbit.org/>
  <https://vowpalwabbit.org/docs/vowpal_wabbit/python/latest/tutorials/contextual_bandits.html>
- **VW `--cb_adf` format reference.**
  <https://github.com/VowpalWabbit/vowpal_wabbit/wiki/Contextual-Bandit-algorithms>
- **OWASP Machine Learning Security Top 10.** ML02 (Data
  Poisoning) applies directly: bandit logs are logs of user
  behaviour; a bad actor can inflate logged rewards for a
  target arm to make the OPE estimator recommend it.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** "Poison Training Data" and "ML Supply Chain
  Compromise" (if the propensity-logging library is third-party)
  are the mapped techniques. <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** The Measure function
  frames reported V_IPS / V_DR with uncertainty bands as the
  trustworthy-metric surface for the deploy decision in mod-111.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-107 [exercise-05 — SNIPS / DR on KuaiRec](../../mod-107-learning-to-rank-and-counterfactual-eval/exercise-05-snips-and-doubly-robust-off-policy-estimators-on-kuairec/SOLUTION.md) —
  same estimators on a public recsys dataset.
- Mod-108 [exercise-01 — bandit baselines](../exercise-01-bandit-baselines-eps-greedy-ucb-thompson-linucb/SOLUTION.md) —
  the policies this exercise logs and replays.
- Mod-108 [exercise-03 — ILTCB / decision service](../exercise-03-ilovetoconbandits-and-decision-service-architecture/SOLUTION.md) —
  the service architecture of which this logging + replay loop
  is the data plane.
