# exercise-02 — MMR and DPP Diversification Reranker — Reference Solution

## 1. Solution overview

A "diversification reranker" sits between the scoring ranker and
the response. It is given the ranker's top-`N` candidates and
their scores, and it emits a slate of size `K < N` that is *not*
just the top-`K` by score. The objective is to trade a small
amount of pointwise utility for substantially less **redundancy**
in the slate — fewer near-duplicates, fewer items from the same
producer or category back-to-back, better coverage of the user's
interests.

Two classical reranking algorithms define the deliverable:

1. **Maximal Marginal Relevance (MMR)** — Carbonell & Goldstein,
   *SIGIR 1998*. A greedy selector that at each step picks the
   candidate maximising `λ · rel(i) − (1−λ) · max_{j ∈ S} sim(i, j)`,
   where `S` is the already-selected set. Linear in `N·K`, trivial
   to tune, cheap to serve.
2. **Determinantal Point Processes (DPP)** — Kulesza & Taskar,
   *Foundations and Trends in ML 2012*; Chen, Zhang, Zhou *NeurIPS
   2018* for the fast greedy MAP decoder. A probabilistic model of
   diverse subsets. The MAP slate is the set `S` maximising
   `log det(L_S)`, where `L = diag(q) · K · diag(q)` is a kernel
   that factorises quality (`q`) and similarity (`K`). The
   Chen-Zhang-Zhou greedy variant gets within a `1 − 1/e`
   approximation at `O(N·K²)`.

A reference-quality submission produces:

1. A **working implementation** of MMR and greedy DPP (and ideally
   Chen-Zhang-Zhou greedy) against a common interface.
2. A **similarity source** that is documented and justified
   (embedding dot-product, category Jaccard, producer-match).
3. A **tuned λ (MMR) and θ (DPP)** sweep on an offline slate with
   a declared utility metric and a declared diversity metric,
   together with the Pareto frontier.
4. A **latency budget** for the reranker consistent with the
   surface's SLO (see Mod-111 [exercise-01](../../mod-111-serving-mlops-and-continuous-training/exercise-01-latency-budget-authoring-for-a-50ms-recsys-surface/SOLUTION.md)).
5. A **fallback and ablation plan** — what the surface does if
   the reranker is slow or absent, and what the ranker's output
   would have been.

Related solutions:

- [exercise-01 — exposure fairness evaluation](../exercise-01-exposure-fairness-eval-with-singh-joachims-and-diaz-expected-exposure/SOLUTION.md)
  — diversification is one lever that moves exposure.
- [exercise-03 — calibrated recommendations](../exercise-03-steck-calibrated-recommendations-reproduction/SOLUTION.md)
  — a complementary slate-shaping method that targets user-genre
  proportions rather than pairwise similarity.
- Mod-104 [candidate generation and ANN retrieval](../../mod-104-candidate-generation-and-ann-retrieval/)
  — the embeddings used as the similarity source.
- Mod-105 [deep ranking models and multitask](../../mod-105-deep-ranking-models-and-multitask/)
  — the ranker whose scores enter `q`.
- Mod-110 [exercise-01 — offline metric slate](../../mod-110-evaluation-and-online-experimentation/exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md)
  — the slate the diversity metric lives in.
- Mod-111 [exercise-01 — latency budget](../../mod-111-serving-mlops-and-continuous-training/exercise-01-latency-budget-authoring-for-a-50ms-recsys-surface/SOLUTION.md)
  — where the reranker's P99 is accounted.

## 2. Worked implementation

### 2.1 Interface

Both algorithms are rerankers with the same shape: given
candidates and their scores, emit a top-`K` slate.

```python
# diversify/types.py
from dataclasses import dataclass
from typing import Callable
import numpy as np

@dataclass(frozen=True)
class Candidates:
    ids: np.ndarray            # shape (N,)
    scores: np.ndarray         # shape (N,) — ranker scores (log-odds or logits)
    emb: np.ndarray            # shape (N, D) — unit-normed similarity embeddings
    # Optional metadata for category-based diversity:
    category: np.ndarray | None = None   # shape (N,) category id


Reranker = Callable[[Candidates, int], np.ndarray]   # returns array of selected indices, length K
```

### 2.2 MMR

```python
# diversify/mmr.py
import numpy as np
from .types import Candidates


def mmr(cands: Candidates, K: int, lam: float = 0.7) -> np.ndarray:
    """Carbonell & Goldstein (1998) Maximal Marginal Relevance.

    At each step pick arg max_{i ∉ S}
        λ·rel(i) − (1−λ)·max_{j ∈ S} sim(i, j).

    rel is cands.scores; sim is cosine similarity on cands.emb
    (assumed unit-normed). λ ∈ [0, 1]; λ=1 is pure relevance,
    λ=0 is pure diversity.
    """
    assert 0.0 <= lam <= 1.0
    N = cands.scores.shape[0]
    assert K <= N

    selected = []
    remaining = list(range(N))
    # Precompute similarity on demand to keep memory bounded;
    # for N < ~2000 just materialise.
    sim = cands.emb @ cands.emb.T  # (N, N), cosine if unit-normed
    np.fill_diagonal(sim, -np.inf)

    # First pick is pure relevance (nothing selected yet to penalise against).
    first = int(np.argmax(cands.scores))
    selected.append(first)
    remaining.remove(first)

    for _ in range(K - 1):
        rem = np.array(remaining, dtype=np.int64)
        max_sim_to_S = sim[rem][:, selected].max(axis=1)  # (len(remaining),)
        score = lam * cands.scores[rem] - (1.0 - lam) * max_sim_to_S
        pick = int(rem[np.argmax(score)])
        selected.append(pick)
        remaining.remove(pick)

    return np.array(selected, dtype=np.int64)
```

### 2.3 DPP — greedy MAP decoder (Chen–Zhang–Zhou, 2018)

The *L-ensemble* kernel factorises quality and similarity:

```
L_{ij} = q_i · S_{ij} · q_j,   q_i = exp(θ · score_i),
         S_{ii} = 1,            S_{ij} = cos(emb_i, emb_j)
```

The MAP problem is NP-hard, but the greedy decoder below achieves
a `1 − 1/e` approximation and runs in `O(N·K²)`. The Cholesky
update is what makes it fast enough to serve.

```python
# diversify/dpp.py
import numpy as np
from .types import Candidates


def fast_greedy_dpp(cands: Candidates, K: int, theta: float = 1.0, eps: float = 1e-10) -> np.ndarray:
    """Chen, Zhang, Zhou (NeurIPS 2018) fast greedy MAP for a DPP.

    Kernel L = diag(q) · S · diag(q) where q_i = exp(theta · score_i),
    S is cosine similarity on unit-normed embeddings. Maximises
    log det(L_S) greedily with an incremental Cholesky update so
    each step is O(N·k), total O(N·K²).

    theta scales the quality-vs-diversity trade-off; theta=0 is
    pure diversity, large theta approaches the ranker's top-K.
    """
    N = cands.scores.shape[0]
    assert K <= N

    q = np.exp(theta * (cands.scores - cands.scores.max()))  # numeric stability
    S = cands.emb @ cands.emb.T                               # (N, N), cosine
    # L_ii = q_i^2 · 1 = q_i^2  (the diagonal we start with)
    # Use the Chen-Zhang-Zhou "cis" bookkeeping:
    cis = np.zeros((K, N))
    di2 = (q * q).copy()                   # d_i^2 starts as L_{ii}
    selected = []
    j = int(np.argmax(di2))
    selected.append(j)

    for k in range(1, K):
        # Update d_i^2 for all i ∉ S using the just-added j.
        qj_qi_Sji = q[j] * q * S[j]        # L_{ji} for all i
        if k == 1:
            eis = qj_qi_Sji / np.sqrt(di2[j] + eps)
        else:
            prev = cis[:k - 1, :]          # (k-1, N)
            eis = (qj_qi_Sji - prev[:, j] @ prev) / np.sqrt(di2[j] + eps)
        cis[k - 1, :] = eis
        di2 = di2 - eis * eis
        # Forbid re-selection.
        di2[selected] = -np.inf
        j = int(np.argmax(di2))
        selected.append(j)

    return np.array(selected, dtype=np.int64)
```

### 2.4 Common interface + a category-fallback diversifier

A production-grade reranker must degrade when the embedding source
is unavailable — e.g. the embedding service is in an incident.

```python
# diversify/rerankers.py
import numpy as np
from .types import Candidates
from .mmr import mmr
from .dpp import fast_greedy_dpp


def category_round_robin(cands: Candidates, K: int) -> np.ndarray:
    """Fallback: interleave categories by score.

    If no category is available, this degrades to top-K by score.
    The point of this reranker is to be a safe failure mode when
    MMR/DPP are unavailable (e.g. embedding service down).
    """
    if cands.category is None:
        return np.argsort(-cands.scores)[:K]
    order = np.argsort(-cands.scores)
    buckets: dict[int, list[int]] = {}
    for i in order:
        buckets.setdefault(int(cands.category[i]), []).append(int(i))
    out: list[int] = []
    while len(out) < K and any(buckets.values()):
        for cat in list(buckets.keys()):
            if buckets[cat]:
                out.append(buckets[cat].pop(0))
                if len(out) == K:
                    break
    return np.array(out[:K], dtype=np.int64)
```

### 2.5 Diversity and utility metrics

At minimum report four per-slate numbers; averaging is over
queries (not over users within a query).

| Metric | Direction | Definition |
|---|---|---|
| **NDCG@K** | ↑ | Utility retained after reranking. |
| **ILD@K** (intra-list distance) | ↑ | `(2 / K(K−1)) · Σ_{i<j ∈ S} (1 − sim(i, j))`. |
| **α-NDCG@K** (Clarke et al., SIGIR 2008) | ↑ | Novelty-aware NDCG penalising subtopic redundancy. |
| **Category coverage@K** | ↑ | `\|{category(i): i ∈ S}\| / K`. |

A **single tuning point** is not a report. Produce the Pareto
frontier over the slate quality–diversity trade-off:

```python
# diversify/tune.py
import numpy as np
from .mmr import mmr
from .dpp import fast_greedy_dpp


def sweep(cands_eval, K, metric_utility, metric_diversity, lambdas, thetas):
    """Return per-config (utility, diversity) for MMR λ sweep and DPP θ sweep."""
    rows = []
    for lam in lambdas:
        picks = [mmr(c, K, lam=lam) for c in cands_eval]
        u = float(np.mean([metric_utility(c, p) for c, p in zip(cands_eval, picks)]))
        d = float(np.mean([metric_diversity(c, p) for c, p in zip(cands_eval, picks)]))
        rows.append({"reranker": "MMR", "param": lam, "utility": u, "diversity": d})
    for th in thetas:
        picks = [fast_greedy_dpp(c, K, theta=th) for c in cands_eval]
        u = float(np.mean([metric_utility(c, p) for c, p in zip(cands_eval, picks)]))
        d = float(np.mean([metric_diversity(c, p) for c, p in zip(cands_eval, picks)]))
        rows.append({"reranker": "DPP", "param": th, "utility": u, "diversity": d})
    return rows
```

The tuning deliverable is a plot of utility vs diversity with
each `(λ, θ)` labelled. The chosen operating point sits on the
Pareto frontier; the write-up defends the trade-off relative to
the surface's stated product goal.

### 2.6 Serving plan

- **Where it runs.** After ranker scoring, before policy/filter.
  The reranker consumes `N` candidates (typically `N = 2·K` to
  `10·K`) and emits `K`.
- **Latency.** MMR with `N=100, K=10` is ~0.2 ms on CPU. DPP
  with the same shape and Chen-Zhang-Zhou is ~0.5–1 ms. Both
  fit comfortably inside a 50 ms P99 budget (Mod-111
  [exercise-01](../../mod-111-serving-mlops-and-continuous-training/exercise-01-latency-budget-authoring-for-a-50ms-recsys-surface/SOLUTION.md)).
- **Fallback.** If the embedding service misses the per-item
  timeout, fall back to `category_round_robin`. If categories
  are also missing, fall back to top-K by score and emit a
  `degraded=diversification_off` flag on the response.
- **Monitoring.** Track slate ILD and category coverage as online
  KPIs. A sudden drop is almost always "the embedding feature
  parity broke" rather than a model issue (Mod-103 feature parity).

## 3. Validation steps

1. **Degenerate λ, θ recover the ranker.** `mmr(..., lam=1.0)`
   and `fast_greedy_dpp(..., theta=very_large)` must return the
   ranker's top-K up to permutation of ties.
2. **Degenerate λ=0 gives the max-diverse slate.** With equal
   scores and distinct embeddings, `mmr(..., lam=0)` must pick
   items that minimise max pairwise similarity — a geometry test
   on a synthetic 2D fixture is easy to verify.
3. **DPP Cholesky-update consistency.** The sequence of marginal
   gains `log(d_j²)` computed by the incremental update must sum
   to `log det(L_S)` recomputed directly from the kernel on the
   returned subset. (The *total* `log det(L_S)` is not monotone in
   subset size for this fixed-size MAP decoder: with orthogonal
   unit embeddings, scores `[1, 0]` and `θ=1`, the shifted quality
   vector is `[1, e⁻¹]`, giving a one-item log-det of 0 and a
   two-item log-det of `−2`. The invariant to assert is the
   Cholesky arithmetic, not sequence monotonicity.)
4. **Numerical stability.** Scores with large magnitude must not
   NaN the quality vector `q`. The shift by `scores.max()` in the
   DPP implementation is load-bearing.
5. **Pareto frontier is reported.** A single-λ, single-θ result
   is a single point; the submission must show the frontier and
   name the chosen operating point.
6. **Diversity metric is independent of the similarity metric
   used *inside* the reranker.** If you select with cosine and
   evaluate ILD with cosine, you can inflate ILD by construction.
   Use an independent held-out similarity (e.g. category Jaccard
   or a different embedding) for the diversity metric where
   possible, and label clearly if it isn't.
7. **Latency measured, not estimated.** P50 and P99 of the
   reranker are measured on real traffic shapes (`N` and `K`
   from production).
8. **Fallback is wired and tested.** Kill the embedding feature
   in staging and confirm the reranker returns a sane slate with
   `degraded=diversification_off` on every response.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| MMR implementation | Absent / wrong | Works but monolithic | Vectorised, documented, unit-tested |
| DPP greedy MAP | Absent | Naive `O(N·K³)` | Chen-Zhang-Zhou Cholesky-update `O(N·K²)` |
| Similarity source declared | Not stated | One sentence | Source + sensitivity analysis |
| Utility and diversity metrics | One of each only | Both | NDCG + ILD + α-NDCG + category coverage |
| Pareto frontier over λ, θ | Single point | Table | Plot with operating point defended |
| Fallback on embedding miss | None | Top-K | Category round-robin + `degraded` flag |
| Latency measurement | None | Theoretical estimate | Measured P50/P99 under production traffic shape |
| Integration with metric slate | Standalone | Mentioned | Added to slate with regression threshold |
| Unit tests (degenerate λ, θ, monotonicity) | None | One | All three |
| Production hand-off | Prototype | Deployable | Deployed behind flag with rollout plan |

A reference-quality submission scores **≥ 14/20** with no zero
rows.

## 5. Common mistakes

- **Using the ranker's own embedding as the similarity source.**
  Any reranker that penalises similarity in the same space the
  ranker already scores in just undoes the ranker. Use an
  independent similarity (content embedding, taxonomy, producer).
- **Picking λ or θ by eye on one query.** The frontier is a
  function of the whole evaluation set; a single query can look
  diverse while the average slate is not.
- **Evaluating diversity with the same similarity used inside
  the reranker.** Circular — the reranker is tuned to minimise
  the metric it will be judged on.
- **Reranking before the ranker has produced calibrated scores.**
  MMR and DPP quality terms assume `rel(i)` is comparable across
  items. If the ranker is only ordinally consistent, the trade-off
  with similarity is unprincipled. Use the ranker's calibrated
  probability or log-odds.
- **DPP without the quality shift.** `q_i = exp(θ · score_i)` is
  numerically unstable for large scores; subtract `scores.max()`
  before exponentiating.
- **Treating the reranker as a free improvement.** Diversification
  trades NDCG for diversity. The product owner must declare how
  much NDCG is acceptable to give up. Without that, the launch
  is a judgement call made by whoever ships last.
- **Ignoring the fallback.** The embedding feature is a dependency
  the ranker did not have; the surface now has a new outage mode.
  Design the degraded path.
- **Diversifying after policy/filter.** A slate that violates a
  business rule is worse than a non-diverse one. Diversify *before*
  policy.

## 6. References

- **Carbonell, J., Goldstein, J.** "The Use of MMR, Diversity-Based
  Reranking for Reordering Documents and Producing Summaries."
  *SIGIR 1998.* Original MMR formulation.
  <https://dl.acm.org/doi/10.1145/290941.291025>
- **Kulesza, A., Taskar, B.** "Determinantal Point Processes for
  Machine Learning." *Foundations and Trends in ML, 5(2–3), 2012.*
  The canonical DPP reference, including L-ensembles and MAP
  inference. <https://arxiv.org/abs/1207.6083>
- **Chen, L., Zhang, G., Zhou, E.** "Fast Greedy MAP Inference for
  Determinantal Point Process to Improve Recommendation Diversity."
  *NeurIPS 2018.* The `O(N·K²)` Cholesky-update greedy decoder
  this solution implements. <https://arxiv.org/abs/1709.05135>
- **Clarke, C. L. A., et al.** "Novelty and Diversity in Information
  Retrieval Evaluation." *SIGIR 2008.* α-NDCG, the subtopic-aware
  diversity-weighted NDCG. <https://doi.org/10.1145/1390334.1390446>
- **Vargas, S., Castells, P.** "Rank and Relevance in Novelty and
  Diversity Metrics for Recommender Systems." *RecSys 2011.* The
  reference for ILD and related diversity metrics.
  <https://doi.org/10.1145/2043932.2043955>
- **OWASP Machine Learning Security Top 10.** `ML05 Model Theft` —
  an adversary who can submit many queries and observe the slate
  can infer embedding geometry. Rate limit and audit.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** `AML.T0024 Exfiltration via ML Inference API`
  — reranker output is an information-rich API; diverse slates
  leak more about the embedding space than top-K by score.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** The *Manage* function's
  "performance of AI systems monitored" applies — ILD and
  category coverage are the monitoring signals that detect a
  reranker regression without re-reading the code.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-110 [exercise-01 — metric slate](../../mod-110-evaluation-and-online-experimentation/exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md)
  — where ILD and α-NDCG live alongside NDCG.
- Mod-111 [exercise-01 — latency budget](../../mod-111-serving-mlops-and-continuous-training/exercise-01-latency-budget-authoring-for-a-50ms-recsys-surface/SOLUTION.md)
  — where this reranker's P99 is accounted.
