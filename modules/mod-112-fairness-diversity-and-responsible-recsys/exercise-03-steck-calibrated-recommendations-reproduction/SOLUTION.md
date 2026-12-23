# exercise-03 — Steck Calibrated Recommendations Reproduction — Reference Solution

## 1. Solution overview

Steck (RecSys 2018, *"Calibrated Recommendations"*) observes that
even a high-accuracy recommender can silently "flatten" a user's
taste: a user who watches 60 % drama and 40 % comedy is often
served a top-K slate of 90 % drama because drama happens to score
slightly higher per item. The recommender is pointwise accurate
but **miscalibrated** at the slate level — the distribution over
categories (genres, producers, intents) in the slate does not
match the distribution in the user's own interaction history.

Steck formalises this with a KL-based calibration metric and
shows that a cheap post-hoc re-ranker that trades a small amount
of utility for a large reduction in miscalibration beats the
pure top-K slate on both calibration and long-term user
satisfaction.

Two definitions make this reproducible:

1. **User taste distribution `p(c|u)`** — the distribution over
   categories `c` in the user's interaction history, typically
   smoothed by item-level exposure so an item with multiple
   genres contributes proportionally.
2. **Slate category distribution `q(c|u, S)`** — the induced
   distribution of category mass in the recommended slate `S`,
   with the same per-item split.

Calibration is high when `q` tracks `p`. Steck's reranker picks
`S` to maximise

```
f(S) = (1 − λ) · utility(S) − λ · C_KL(p ‖ q̃)
```

where `C_KL(p ‖ q̃) = Σ_c p(c) · log(p(c) / q̃(c))` and `q̃` is a
smoothed version of `q` to avoid `log 0`. The deliverable for
this exercise is a small reproduction: the reranker, the
calibration metric, and a before/after table on an open dataset.

Related solutions:

- [exercise-01 — exposure fairness evaluation](../exercise-01-exposure-fairness-eval-with-singh-joachims-and-diaz-expected-exposure/SOLUTION.md)
  — the producer-side analogue of the user-side calibration here.
- [exercise-02 — MMR and DPP diversification](../exercise-02-mmr-and-dpp-diversification-reranker/SOLUTION.md)
  — a different slate-shaping lever (pairwise similarity, not
  marginal distribution).
- Mod-102 [classical foundations](../../mod-102-recsys-classical-foundations/)
  — the baseline scorer whose output we re-rank.
- Mod-105 [deep ranking models](../../mod-105-deep-ranking-models-and-multitask/)
  — the deep ranker whose calibrated scores enter the utility
  term.
- Mod-110 [exercise-01 — metric slate](../../mod-110-evaluation-and-online-experimentation/exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md)
  — where `C_KL` joins NDCG and ILD in the gate.

## 2. Worked implementation

### 2.1 Taste and slate distributions

For an item `i` with a set of categories `C(i)` and per-category
mass `w_{i,c}` (equal 1/|C(i)| if categories are unweighted, or
movie-provided genre weights if available), the user's taste is

```
p(c | u) ∝ Σ_{i ∈ H(u)} w_{i,c}   (then renormalise)
```

where `H(u)` is the user's history; for streaming datasets this
can be weighted by watch-fraction or dwell time instead of counts.

The slate's induced distribution is the same, over `S` instead
of `H(u)`:

```
q(c | u, S) ∝ Σ_{i ∈ S} w_{i,c}
```

### 2.2 Calibration metric

Steck uses KL as the divergence, smoothed to be defined on zero
support in the slate:

```python
# calibration/metric.py
import numpy as np

def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 0.01) -> float:
    """KL(p || q~) with q smoothed to q~ = (1-eps)·q + eps·p.

    eps is Steck's smoothing constant (paper uses 0.01). The smoothing
    guarantees q~(c) > 0 whenever p(c) > 0 so the log is finite.
    """
    q_tilde = (1 - eps) * q + eps * p
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / q_tilde[mask])))
```

Report both `C_KL(p ‖ q̃)` and the **miscalibration gap** per
category — `|p_c − q_c|` — because a single KL number collapses
"wrong on one small category" and "wrong on many large categories"
into the same scalar.

### 2.3 Greedy reranker

Steck's reranker is submodular-greedy over the slate. Starting
from an empty `S`, add the item that most increases

```
f(S ∪ {i}) − f(S) = (1 − λ) · utility(i) − λ · ΔC_KL(S, i)
```

```python
# calibration/rerank.py
from __future__ import annotations
import numpy as np
from .metric import kl_divergence


def _slate_distribution(item_cats: list[np.ndarray], K_cats: int) -> np.ndarray:
    """Sum per-item category mass and renormalise."""
    q = np.zeros(K_cats)
    for v in item_cats:
        q += v
    s = q.sum()
    return q / s if s > 0 else q


def calibrated_rerank(
    candidate_scores: np.ndarray,     # (N,) ranker utility
    candidate_cats: np.ndarray,       # (N, K_cats) per-item category mass
    user_p: np.ndarray,               # (K_cats,) user taste distribution
    K: int,                           # slate size
    lam: float = 0.5,
    eps_smooth: float = 0.01,
) -> np.ndarray:
    """Steck (2018) calibrated recommendations greedy.

    Maximise (1-λ)·sum(utility over S) − λ·KL(p || q̃_S).
    Score utility by sum of ranker scores; slate distribution q_S by
    summed per-item category mass renormalised.
    """
    N = candidate_scores.shape[0]
    assert K <= N
    selected: list[int] = []
    remaining = set(range(N))
    chosen_cat_rows: list[np.ndarray] = []

    for _ in range(K):
        best_i = -1
        best_f = -np.inf
        util_now = sum(candidate_scores[j] for j in selected)
        for i in remaining:
            q = _slate_distribution(chosen_cat_rows + [candidate_cats[i]], user_p.shape[0])
            util = util_now + candidate_scores[i]
            kl = kl_divergence(user_p, q, eps=eps_smooth)
            f = (1 - lam) * util - lam * kl
            if f > best_f:
                best_f = f
                best_i = i
        selected.append(best_i)
        remaining.remove(best_i)
        chosen_cat_rows.append(candidate_cats[best_i])

    return np.array(selected, dtype=np.int64)
```

The `O(N·K)` inner loop is fine for the `N ≤ 500, K ≤ 50`
shapes a reranker sees in practice. For larger candidate sets,
maintain a running `q_S` and update KL incrementally.

### 2.4 Reproduction on MovieLens

Use `MovieLens 1M` (or `MovieLens 20M` if available) because
every title is tagged with multiple genres — the setting Steck
used in the paper.

Pipeline (one notebook, one data pull, deterministic seeds):

1. Train a baseline ranker (ALS or implicit MF via `implicit`
   library) on the user × movie matrix.
2. For each test user, take the ranker's top-`N=200` candidates
   and the ground-truth held-out interactions.
3. For each user, compute `p(c|u)` from the training-history genre
   mass.
4. Build the `(λ ∈ {0.0, 0.1, …, 0.9})` sweep of the reranker.
5. Report for each `λ`:
   - Mean `C_KL(p ‖ q̃)` across users (lower better).
   - Mean NDCG@10 (higher better).
   - Mean miscalibration gap on the top-3 user genres.

Reference pattern of results (reproducing Steck's qualitative
finding; exact numbers depend on preprocessing and are not
claims about MovieLens absolute values):

- At `λ = 0`, the reranker is a no-op — pure top-K by score —
  so NDCG is at the ranker's ceiling and KL is at its worst.
- At `λ ≈ 0.3–0.5`, KL drops by ~40–70 % relative to `λ=0` while
  NDCG drops by a small amount (single-digit relative).
- At `λ → 1`, KL approaches 0 but NDCG collapses because the
  utility term disappears.

The exact numbers from the submitter's run go into the Pareto
plot. Reproducing the *shape* of the trade-off (KL drops much
faster than NDCG in the knee) is what counts as a successful
reproduction, not matching a specific decimal.

### 2.5 Reporting template

```markdown
# Calibration reproduction — <dataset>, <ranker>, <date>

## Setup
- Dataset: MovieLens 1M, standard split, seed=42
- Ranker: implicit ALS, factors=64, reg=0.01
- Candidate size N=200, slate K=10
- Smoothing eps=0.01 (Steck)
- Taste: per-user genre mass from training interactions

## Pareto frontier
| λ | mean KL | NDCG@10 | KL change vs λ=0 | NDCG change vs λ=0 |
|---|---|---|---|---|
| 0.0 | … | … | 0.00 | 0.00 |
| 0.2 | … | … | −…   | −…   |
| 0.5 | … | … | −…   | −…   |
| 0.8 | … | … | −…   | −…   |

## Chosen operating point
λ = <chosen>. Reason: <trade stated in the surface's product
goal: e.g. "we accept up to 3 % NDCG loss for a 50 % KL drop">.

## Case example
For user <id>, top genres before vs after rerank:
- Before (λ=0): drama 0.70, action 0.20, …  (KL=…)
- After  (λ=0.4): drama 0.48, action 0.22, comedy 0.12, … (KL=…)
```

### 2.6 Serving plan

- **Where it runs.** Post-ranker, in the same stage as other
  rerankers. If both MMR/DPP and Steck are deployed, run Steck
  first on a wider `N` and then MMR/DPP on its output — Steck is
  about marginal distribution, MMR/DPP about pairwise similarity,
  and composing them as "distribution first, then similarity"
  is well-defined.
- **Where `p(u)` comes from.** The feature store, with the same
  parity guarantees as every other online feature (Mod-103). A
  stale `p(u)` that disagrees with the user's recent history is
  a calibration bug that looks like a model bug.
- **Cold-start.** New users have `p(u) ≈ 0` or near-uniform. The
  reranker must fall back to top-K by score when `p(u)` has
  fewer than `N_min` support items (default 5).
- **Latency.** The `O(N·K)` greedy at `N=200, K=10` is ~1 ms on
  CPU — comfortably inside the 50 ms budget
  ([Mod-111 exercise-01](../../mod-111-serving-mlops-and-continuous-training/exercise-01-latency-budget-authoring-for-a-50ms-recsys-surface/SOLUTION.md)).

## 3. Validation steps

1. **Distributions sum to 1.** Both `p` and `q` are categorical
   distributions. Assert in a test and fail loud if not.
2. **`λ=0` recovers the ranker's top-K.** Any deviation means the
   KL term is leaking into the utility branch.
3. **`λ=1` is cosmetic without the KL smoothing.** With `eps=0`,
   a category with zero mass in the slate makes KL infinite —
   the test should produce a finite number because of the
   `(1-eps)·q + eps·p` smoothing.
4. **Pareto frontier is non-crossing.** Over a λ sweep on the
   same evaluation set, KL must decrease monotonically as λ
   increases (if it doesn't, the inner optimisation is wrong).
   NDCG is allowed to be non-monotonic at the margins.
5. **Reproducibility is pinned.** Seed, split, ranker version,
   smoothing, N, K, taste-computation method are all written
   in the report. The paper is a reproduction target; the write-
   up must be a reproduction *recipe*.
6. **Qualitative match with Steck.** The knee in the Pareto
   curve must exist — large KL reduction for small NDCG loss. If
   the curve is linear, something is wrong with the taste vector
   or the smoothing.
7. **Per-user sanity.** For at least one user with a visibly
   skewed taste, show the before/after top-genre breakdown. A
   KL improvement that doesn't move any individual slate is
   suspicious.
8. **Metric is in the slate, not a side report.** `C_KL` goes
   into the offline gate; a launch that regresses `C_KL` by a
   threshold without the product owner's sign-off is blocked.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| `p(u)` from user history, documented | Not defined | Uniform or hard-coded | Smoothed from history with weighting choice stated |
| `q(S)` from slate categories | Not defined | Per-item one-hot | Multi-genre fractional mass |
| KL with smoothing | Not computed | KL without smoothing | Steck smoothing with declared `eps` |
| Greedy reranker | Absent | Non-greedy brute force | Greedy with λ sweep |
| λ sweep + Pareto plot | Single λ | Sweep without plot | Sweep + Pareto plot + chosen operating point defended |
| Ranker baseline chosen and versioned | Not stated | Named | Named + hyperparameters + seed |
| Open dataset + split | Private / unspecified | Public without split | Public with declared split and seed |
| Cold-start fallback | Not addressed | Mentioned | Implemented with `N_min` threshold |
| Case example | None | One user | Multiple users across taste shapes |
| Integration with slate gate | Standalone | Mentioned | `C_KL` added to slate with threshold |

A reference-quality submission scores **≥ 14/20** with no zero
rows.

## 5. Common mistakes

- **Treating a one-hot item as a one-hot category contribution.**
  Multi-genre movies contribute proportionally; a drama-comedy
  counts as 0.5 drama and 0.5 comedy, not 1.0 drama only. This
  is the single most common reproduction bug.
- **Dropping Steck's smoothing.** With `eps=0`, KL becomes
  infinite whenever `q(c)=0` on a category where `p(c)>0`; the
  greedy then picks items purely to make the KL defined. Keep
  `eps=0.01` (or whatever Steck's value — the paper's number is
  load-bearing).
- **Using the ranker's own calibration probabilities for `p(u)`.**
  `p(u)` is the *user's revealed taste*, not the model's belief.
  Use the user's interaction history, not model scores.
- **Reporting KL in nats and NDCG in dex without saying so.**
  State the base of the logarithm; bits vs nats changes the
  numerical values by `ln 2`.
- **Reporting the mean KL only.** The mean hides users whose
  calibration got much worse. Report the mean, the median, and
  the P90 of KL across users.
- **Picking λ from a single trade-off sentence without a Pareto
  plot.** `λ=0.5` is not a defensible default; it is the
  arithmetic middle. The sweep chooses the operating point.
- **Not re-training `p(u)` when the user's history grows.** If
  the taste vector is stale by hours, the reranker mis-targets.
  Treat `p(u)` as a feature with the same freshness contract as
  anything else in the feature store.
- **Conflating calibration with diversity.** A Steck-calibrated
  slate can still be low-ILD (lots of near-duplicate dramas).
  Calibration and diversity are orthogonal; the full slate uses
  both (see
  [exercise-02](../exercise-02-mmr-and-dpp-diversification-reranker/SOLUTION.md)).

## 6. References

- **Steck, H.** "Calibrated Recommendations." *RecSys 2018.* The
  paper this exercise reproduces; the KL-smoothed utility-vs-
  calibration trade-off and the greedy reranker.
  <https://doi.org/10.1145/3240323.3240372>
- **GroupLens — MovieLens datasets.** The canonical multi-genre
  dataset the paper uses for its reproduction target.
  <https://grouplens.org/datasets/movielens/>
- **implicit library.** Reference implementation of ALS and BPR
  for the baseline ranker.
  <https://github.com/benfred/implicit>
- **Steck, H.** "Item Popularity and Recommendation Accuracy."
  *RecSys 2011.* Companion paper that motivates calibration as
  a counterweight to popularity bias; relevant to
  [exercise-05](../exercise-05-popularity-and-selection-bias-debiasing-with-ips/SOLUTION.md).
  <https://doi.org/10.1145/2043932.2043957>
- **OWASP Machine Learning Security Top 10.** `ML04 Membership
  Inference Attack` — publishing per-user taste vectors is a
  membership-inference surface; aggregate before publishing.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** `AML.T0024 Exfiltration via ML Inference API` —
  category breakdowns leak information about a user's history
  that is not visible from raw recommendations.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** The *Govern* function's
  "transparency documentation" — calibration reports are part of
  the surface's transparency artefact when calibration is
  advertised to users or regulators.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-110 [exercise-01 — offline metric slate](../../mod-110-evaluation-and-online-experimentation/exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md)
  — the slate `C_KL` joins.
- Mod-111 [exercise-01 — latency budget](../../mod-111-serving-mlops-and-continuous-training/exercise-01-latency-budget-authoring-for-a-50ms-recsys-surface/SOLUTION.md)
  — where the reranker's 1 ms P99 is accounted.
