# exercise-05 — SNIPS and Doubly Robust Off-Policy Estimators on KuaiRec — Reference Solution

## 1. Solution overview

**Off-policy evaluation (OPE)** is the task of estimating the value
of a *target* policy `π` using data logged under a different
*behaviour* policy `π₀`. This is the foundational tool of
counterfactual evaluation in recommender systems: it lets you
decide whether to ship a new ranker without running an A/B test
first, and it lets you tune hyper-parameters on logged data without
replaying them live.

Three estimators get compared on the **KuaiRec** corpus (Gao et
al., CIKM 2022) — a short-video recommendation dataset from
Kuaishou that includes a **fully-observed sub-matrix** of 1,411
users × 3,327 items, so ground-truth policy value is known. KuaiRec
is one of the few public datasets where OPE can be *verified*
against a counterfactual oracle.

- **IPS** — the plug-in importance-sampling estimator from
  [exercise-04](../exercise-04-ips-ltr-and-recommendations-as-treatments/SOLUTION.md).
  Unbiased when `π₀` is known; very high variance at low
  propensity.
- **SNIPS** (Self-Normalised IPS; Swaminathan & Joachims, NeurIPS
  2015). Divide by the sum of weights instead of the sample size.
  Trades a small, asymptotically-vanishing bias for a large
  variance reduction; often the first thing to try when IPS blows
  up.
- **Doubly Robust** (DR; Dudík, Langford, Li, ICML 2011, as applied
  to recsys by Jiang & Li, Oosterhuis 2023, and others). Combine an
  IPS term with a *direct method* model `η̂(x, a)` of the reward;
  unbiased if **either** the propensity **or** the reward model is
  correct — hence "doubly robust."

The deliverable produces:

1. A **policy-value oracle** computed on the fully-observed
   KuaiRec sub-matrix: the true `V(π)` for each target policy
   evaluated.
2. **IPS, SNIPS, DR** estimators of `V(π)` computed from a
   simulated biased log of the same matrix (hide some entries
   under a known logging policy, recover `V(π)` from the rest).
3. **Bias/variance comparison**: RMSE of each estimator against
   the oracle across ~30 random seeds, with the three estimators
   plotted on the same axis.
4. **Diagnostic**: effective sample size (ESS) and reward-model
   calibration — the two diagnostics that tell you which of the
   three to trust in a given log.

## 2. Implementation

### 2.1 Pipeline shape

```
KuaiRec fully-observed matrix M[u, v] ∈ [0, 1]   (watch ratio)
          │
          ▼
Define target policies π:   e.g., top-K-by-popularity, learned MF, uniform
          │
          ├────── oracle V(π) = (1 / |U|) Σ_u Σ_v π(v | u) · M[u, v]
          │
          ▼
Simulate a biased log:
    for each user u sample K actions from behaviour policy π₀(v | u);
    observe reward r = M[u, v]; log (u, v, p₀ := π₀(v | u), r)
          │
          ▼
    IPS:     V̂_IPS  = (1 / N) Σ_i (π(v_i | u_i) / p₀(v_i | u_i)) · r_i
    SNIPS:   V̂_SNIPS = Σ_i w_i · r_i  /  Σ_i w_i,   w_i = π/π₀
    DR:      V̂_DR   = E_π[η̂] + (1 / N) Σ_i w_i · (r_i − η̂(u_i, v_i))
          │
          ▼
    Compare against oracle; bootstrap confidence intervals;
    report RMSE, bias, variance, effective sample size.
```

### 2.2 Dataset contract

KuaiRec release includes two matrices:

- `big_matrix.csv` — sparse, biased interactions (the "log").
- `small_matrix.csv` — a 1,411 × 3,327 fully-observed sub-matrix
  (every user × item combination has a watch-ratio label). This
  is the oracle.

For this exercise, use `small_matrix` as the counterfactual ground
truth and simulate a biased log by sampling entries from it under
a known behaviour policy.

```python
# kuairec_oracle.py
import pandas as pd
import numpy as np

def load_small_matrix(path: str):
    df = pd.read_csv(path)  # columns: user_id, video_id, watch_ratio, ...
    # KuaiRec defines "reward" as clipped watch_ratio ∈ [0, 1].
    df["r"] = df["watch_ratio"].clip(0.0, 1.0)
    users = df.user_id.unique(); items = df.video_id.unique()
    u_idx = {u: i for i, u in enumerate(sorted(users))}
    v_idx = {v: i for i, v in enumerate(sorted(items))}
    M = np.zeros((len(users), len(items)), dtype=np.float32)
    for row in df.itertuples():
        M[u_idx[row.user_id], v_idx[row.video_id]] = row.r
    return M, u_idx, v_idx
```

### 2.3 Policies

Three target policies cover the range of distributions OPE must
handle; one behaviour policy drives the log.

```python
# policies.py
import numpy as np

def policy_uniform(M):   # π(v | u) = 1 / V
    U, V = M.shape
    return np.full((U, V), 1.0 / V, dtype=np.float32)

def policy_top_pop(M, tau=1.0):   # softmax over item popularity (same for all users)
    pop = M.mean(axis=0)
    e = np.exp((pop - pop.max()) / tau)
    pi = e / e.sum()
    return np.broadcast_to(pi[None, :], M.shape)

def policy_mf(M, k=16, lam=1e-3, seed=0):   # soft-argmax of learned MF
    # Toy ALS; a learner can plug in any MF they like.
    rng = np.random.default_rng(seed)
    U, V = M.shape
    P = rng.standard_normal((U, k)) * 0.1
    Q = rng.standard_normal((V, k)) * 0.1
    for _ in range(10):
        P = M @ Q @ np.linalg.inv(Q.T @ Q + lam * np.eye(k))
        Q = M.T @ P @ np.linalg.inv(P.T @ P + lam * np.eye(k))
    S = P @ Q.T
    e = np.exp(S - S.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def behaviour_policy(M, bias_to_popular=2.0):
    """A moderately biased behaviour policy: softmax over popularity
    with a moderate temperature. Overlap with the uniform policy is good;
    overlap with top-pop is excellent; overlap with MF is partial — the
    bread-and-butter OPE setting.
    """
    pop = M.mean(axis=0)
    e = np.exp(bias_to_popular * pop)
    pi0 = e / e.sum()
    return np.broadcast_to(pi0[None, :], M.shape)
```

### 2.4 Oracle and log

```python
# oracle.py
def oracle_value(M, pi):
    """V(π) = (1 / U) Σ_u Σ_v π(v | u) · M[u, v]."""
    return float((pi * M).sum() / M.shape[0])


def simulate_log(M, pi0, n_per_user, seed=0):
    """For each user, draw n_per_user video samples ~ π₀(v | u) and
    record (u, v, p0, r)."""
    rng = np.random.default_rng(seed)
    U, V = M.shape
    log = []
    for u in range(U):
        v_samples = rng.choice(V, size=n_per_user, p=pi0[u])
        for v in v_samples:
            log.append((u, v, float(pi0[u, v]), float(M[u, v])))
    import pandas as pd
    return pd.DataFrame(log, columns=["u", "v", "p0", "r"])
```

### 2.5 The three estimators

```python
# estimators.py
import numpy as np

def ips(log, pi, clip: float | None = None):
    """Vanilla IPS. clip caps the importance weight at `clip`."""
    w = pi[log.u.values, log.v.values] / log.p0.values
    if clip is not None:
        w = np.minimum(w, clip)
    return float((w * log.r.values).mean())


def snips(log, pi, clip: float | None = None):
    """Self-normalised IPS. Divides by Σ w instead of N."""
    w = pi[log.u.values, log.v.values] / log.p0.values
    if clip is not None:
        w = np.minimum(w, clip)
    return float((w * log.r.values).sum() / w.sum())


def dr(log, pi, eta_hat, clip: float | None = None):
    """Doubly robust.
    eta_hat: callable or array[U, V] with estimated reward per (u, v).
    The DR estimator is:
        V̂_DR = E_π[η̂(u, v)] + (1 / N) Σ_i w_i · (r_i − η̂(u_i, v_i))
    where E_π is taken over users in the log (the inner expectation
    over v is exact because π is a known distribution over items).
    """
    if callable(eta_hat):
        eta_vec = eta_hat(log.u.values, log.v.values)
        eta_mat = eta_hat.as_matrix()  # expect the user to provide this
    else:
        eta_mat = eta_hat
        eta_vec = eta_mat[log.u.values, log.v.values]
    direct = (pi * eta_mat).sum() / eta_mat.shape[0]
    w = pi[log.u.values, log.v.values] / log.p0.values
    if clip is not None:
        w = np.minimum(w, clip)
    correction = (w * (log.r.values - eta_vec)).mean()
    return float(direct + correction)


def effective_sample_size(w):
    return float((w.sum() ** 2) / (w ** 2).sum())
```

### 2.6 Reward model for DR

Any flexible-enough regressor works for `η̂(u, v) ≈ E[r | u, v]`;
on KuaiRec a simple MF or a neural factorisation suffices. The key
discipline: **fit `η̂` on the log, not on the oracle matrix** — the
oracle is only used to evaluate `V̂`, not to train anything.

```python
def fit_reward_mf(log, U, V, k=16, lam=1e-3, n_iter=20, seed=0):
    rng = np.random.default_rng(seed)
    P = rng.standard_normal((U, k)) * 0.1
    Q = rng.standard_normal((V, k)) * 0.1
    # Weighted-ALS with observation count as implicit weight;
    # no reweighting by propensity here — DR's IPS term handles bias.
    # (A learner can also train a plain MLP regressor; the point is
    # η̂ is an *independent* model, not derived from π₀.)
    import pandas as pd
    R = log.groupby(["u", "v"]).r.mean().reset_index()
    for _ in range(n_iter):
        # ... ALS update (standard) ...
        pass
    # Return a callable with an `.as_matrix()` method
    class Eta:
        def __init__(self, P, Q): self.P = P; self.Q = Q
        def __call__(self, u, v): return (self.P[u] * self.Q[v]).sum(axis=-1)
        def as_matrix(self): return self.P @ self.Q.T
    return Eta(P, Q)
```

### 2.7 Running the comparison

```python
# run_comparison.py
import numpy as np
import pandas as pd

M, u_idx, v_idx = load_small_matrix("small_matrix.csv")
pi0 = behaviour_policy(M)
targets = {"uniform": policy_uniform(M),
           "top_pop": policy_top_pop(M),
           "mf": policy_mf(M)}
oracle = {name: oracle_value(M, pi) for name, pi in targets.items()}

records = []
for seed in range(30):
    log = simulate_log(M, pi0, n_per_user=50, seed=seed)
    eta_hat = fit_reward_mf(log, M.shape[0], M.shape[1])
    for name, pi in targets.items():
        rec = {"seed": seed, "policy": name, "oracle": oracle[name],
               "ips": ips(log, pi, clip=50),
               "snips": snips(log, pi, clip=50),
               "dr": dr(log, pi, eta_hat.as_matrix(), clip=50)}
        w = pi[log.u.values, log.v.values] / log.p0.values
        rec["ess"] = effective_sample_size(w)
        records.append(rec)
df = pd.DataFrame(records)

for name in targets:
    sub = df[df.policy == name]
    for est in ["ips", "snips", "dr"]:
        rmse = np.sqrt(((sub[est] - sub["oracle"]) ** 2).mean())
        bias = (sub[est] - sub["oracle"]).mean()
        var  = sub[est].var()
        print(f"{name:>10} {est:>6} rmse={rmse:.4f} bias={bias:+.4f} var={var:.5f}")
```

## 3. Validation steps

1. **Oracle agreement across runs.** `oracle_value(M, pi)` is a
   closed-form sum; it should be identical to machine precision
   across runs. If different, the matrix was rebuilt with
   different row/column order — pin the index mapping.
2. **IPS unbiased in expectation.** Across 30 seeds with a
   well-overlapping behaviour policy (uniform target vs biased
   log), `mean(V̂_IPS − V(π))` should be within one bootstrap SE
   of zero. A systematic bias says the propensity sampling is
   broken — e.g., `π₀` normalisation is off.
3. **SNIPS variance < IPS variance.** On target policies that
   overlap partially with `π₀` (the MF target against popularity-
   biased log), `var(V̂_SNIPS) < var(V̂_IPS)` by a wide margin.
   If not, the clip floor is masking IPS variance and the
   comparison is apples-to-oranges — re-run without clipping.
4. **DR bias ≤ min(IPS bias, direct-method bias).** DR's selling
   point is that it is unbiased if either the propensity or the
   reward model is correct. On a correct propensity and a
   deliberately-mis-specified reward model (e.g., `η̂ = 0`), DR
   should reduce to approximately IPS and be unbiased. On a
   correct reward model and a mis-specified propensity (e.g.,
   `π₀` replaced by uniform), DR should approximate the direct
   method and be unbiased. Run both as ablations.
5. **Effective sample size reported.** `ESS = (Σ w)² / Σ w²`.
   `ESS / N < 0.1` means the log is nearly useless for IPS/SNIPS
   on this target policy; a learner who reports IPS with
   `ESS / N = 0.02` and claims unbiased value is ignoring the
   diagnostic.
6. **Reward model calibration.** For DR, bin `η̂(u, v)` into
   deciles over the log and plot mean `r` per decile; the curve
   should be close to `y = x`. Severe miscalibration tells you the
   DR term is being dominated by its correction, not its direct-
   method part.
7. **Clip-rate transparency.** `% weights > clip` is logged. A clip
   rate above 1 % biases SNIPS and IPS downward; above 5 % the
   estimators are effectively truncated and no longer unbiased.
8. **Train / eval separation for reward model.** The reward model
   `η̂` is fit on the log, not on the oracle matrix. If the oracle
   leaks into the reward model, DR looks unbiased for the wrong
   reason.
9. **Random seed audit.** 30 seeds minimum for the bias/variance
   decomposition. With fewer, the variance estimate itself is
   noisy enough that "SNIPS < IPS" cannot be claimed.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Oracle computed on fully-observed KuaiRec sub-matrix | Not computed | Computed, not used | Oracle used as ground truth; three policies evaluated |
| Behaviour policy logged with correct normalisation | `π₀` not stored per row | Stored, no assertion | Stored; `Σ_v π₀(v u) = 1` asserted per user |
| IPS, SNIPS, DR all implemented | One or two of three | All three but inconsistent | All three with shared clip rate and ESS reporting |
| DR reward model fit on log only | Fit on oracle | Partial separation | Fit on log; calibration checked on log |
| Bias / variance decomposition across ≥30 seeds | Single run | 5–10 seeds | ≥30 seeds; mean, std, RMSE reported |
| Robustness ablations | None | One ablation | Both: wrong `η̂` and wrong `π₀` ablations run |
| ESS and clip rate reported per run | Not reported | One of the two | Both reported; thresholds stated |
| Policy comparison includes partial-overlap target | All targets fully-covered | One partial-overlap target | At least one target with `ESS / N < 0.3` plotted so IPS vs SNIPS contrast is visible |
| Conclusion names the estimator best suited to the fixture | Bare numbers | Suggests one | Explicit recommendation tied to ESS / calibration numbers |

A reference-quality submission scores **≥ 14/18** with no zero rows.

## 5. Common mistakes

- **Using the fully-observed matrix to fit the reward model.** The
  single biggest validity failure for the DR arm. The oracle is
  only for *evaluating* the estimator; the reward model `η̂` must
  be fit on the simulated log, otherwise DR is "double-dipping"
  and its reported RMSE looks impossibly low.
- **No clip, and then no explanation when IPS blows up.** An un-
  clipped IPS on a biased log with low-probability-under-`π₀`
  actions can produce weights of 10³–10⁴ that single-handedly set
  the estimate. Clip and log the clip rate; or use SNIPS; or both.
- **Comparing SNIPS to IPS with different clip settings.** Clip
  must be identical between estimators for the comparison to be
  meaningful. SNIPS has smaller variance *at the same clip*.
- **Normalising `π` and `π₀` differently.** Behaviour policy must
  normalise per user (`Σ_v π₀(v | u) = 1`), and so must `π`.
  Logging `π₀(v | u)` without normalisation (e.g., logging the
  raw logits) produces weights off by a per-user constant and
  biases IPS linearly.
- **Reporting RMSE without a seed sweep.** One seed gives one
  number; variance is not estimable. A reference-quality submission
  reports across ≥ 30 seeds so bias and variance are separately
  identified.
- **Picking a target that fully overlaps with `π₀`.** If `π` is
  very close to `π₀`, all three estimators look identical because
  all weights are near 1 and the estimators degenerate to the
  behaviour-policy mean. The comparison is interesting only for
  targets with partial overlap.
- **Confusing SNIPS's bias with IPS's unbiasedness.** SNIPS is
  **asymptotically** unbiased; on finite samples it has a small
  bias of order `O(1/N)`. In a 10 k-impression log this is
  negligible; in a 100-impression log it is not. State the sample
  size.
- **Treating the DR correction as the main term.** The direct
  method `E_π[η̂]` is the *primary* estimator; the IPS correction
  is a bias-correction term. If `|correction| > |direct|`, the
  DR estimator is dominated by its IPS part and shares IPS's
  variance — switch to SNIPS or improve `η̂`.
- **Not reporting ESS.** ESS is the single most useful diagnostic
  for whether to trust any OPE estimator on a given log. A
  reported `V̂_IPS` without ESS is incomplete.

## 6. References

- **Gao, C. et al. "KuaiRec: A Fully-Observed Dataset and Insights
  for Evaluating Recommender Systems."** CIKM 2022. The dataset
  used here.
  <https://dl.acm.org/doi/10.1145/3511808.3557220>
- **KuaiRec dataset page.**
  <https://kuairec.com/>
- **Swaminathan, A., Joachims, T. "The Self-Normalized Estimator
  for Counterfactual Learning."** NeurIPS 2015. The SNIPS paper.
  <https://papers.nips.cc/paper_files/paper/2015/hash/39027dfad5138c9ca0c474d71db915c3-Abstract.html>
- **Dudík, M., Langford, J., Li, L. "Doubly Robust Policy
  Evaluation and Learning."** ICML 2011. The DR origin paper.
  <https://proceedings.mlr.press/v28/dudik11.html>
- **Jiang, N., Li, L. "Doubly Robust Off-Policy Value Evaluation
  for Reinforcement Learning."** ICML 2016. DR extension to the
  sequential setting; useful if the exercise is adapted to
  contextual bandits.
  <https://proceedings.mlr.press/v48/jiang16.html>
- **Oosterhuis, H. "Doubly Robust Estimation for Correcting
  Position Bias in Click Feedback for Unbiased Learning to Rank."**
  ACM Transactions on Information Systems, 2023. DR for LTR.
  <https://dl.acm.org/doi/10.1145/3569453>
- **Saito, Y., Aihara, S., Matsutani, M., Narita, Y. "Open Bandit
  Dataset and Pipeline: Towards Realistic and Reproducible
  Off-Policy Evaluation."** NeurIPS Datasets and Benchmarks 2021.
  Complementary benchmark for OPE; `obp` library implements SNIPS
  and DR.
  <https://proceedings.neurips.cc/paper/2021/hash/33e75ff09dd601bbe69f351039152189-Abstract-round1.html>
- **OWASP Machine Learning Security Top 10** — ML02 Data
  Poisoning and ML04 Membership Inference. OPE logs contain joint
  `(user, action, reward)` triples; a poisoned subset shifts the
  estimator; membership inference on `π₀` risks exposing user
  trajectories.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — "Infer Training Data Membership" and "Poison
  Training Data" are the techniques that most directly threaten
  OPE pipelines.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework** — the Measure function's
  trust-and-interpretability subcategory includes "robust
  evaluation under distribution shift," which is exactly the
  property OPE purports to deliver; ESS and calibration are the
  measurement-adequacy signals the framework expects.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-107 [exercise-03 — Position-Bias Estimation](../exercise-03-position-bias-estimation-with-randomised-swap-intervention/SOLUTION.md) — `p̂_k` estimate; a real-world analogue of the known `π₀` used here.
- Mod-107 [exercise-04 — IPS-LTR and Recommendations as Treatments](../exercise-04-ips-ltr-and-recommendations-as-treatments/SOLUTION.md) — the IPS estimator that SNIPS and DR build on.
- Mod-108 [bandits-rl-and-exploration](../../mod-108-bandits-rl-and-exploration/README.md) — the bandit setting where OPE is the standard offline evaluation harness.
- Mod-110 [evaluation module](../../mod-110-evaluation-and-online-experimentation/README.md) — where OPE fits relative to A/B testing and interleaving.
