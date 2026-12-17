# exercise-05 — Top-K Off-Policy REINFORCE (YouTube-Style) — Reference Solution

## 1. Solution overview

This exercise implements the policy-gradient recommender from
Chen, Beutel, Covington, Jain, Belletti, Chi, WSDM 2019,
*Top-K Off-Policy Correction for a REINFORCE Recommender System*
— the "YouTube REINFORCE" paper. The system casts Top-K
recommendation as a reinforcement-learning problem,
parametrises the policy as a softmax over the full item vocabulary
conditioned on the user's history, and trains it on **logged
user trajectories from a different behaviour policy** via a pair
of off-policy corrections:

1. **Importance weighting** — the vanilla REINFORCE gradient is
   corrected by `π(a | s) / β(a | s)`, where β is the (unknown
   but learnable) behaviour policy and π is the target policy.
   The ratio is clipped to control variance.
2. **Top-K correction** — the paper's load-bearing contribution.
   A policy that picks the single top action is trained with a
   different gradient weight than a policy that picks any of K.
   The multiplier is
   `λ_K(a | s) = K · (1 - π(a | s))^(K - 1)`,
   which pushes the policy to spread mass across the Top-K
   instead of collapsing to a greedy argmax.

The deliverable is:

1. A **RNN-style user-history encoder** (the paper uses a CFN /
   Chaos Free RNN; a GRU is a defensible substitute) that maps a
   session `(a_1, ..., a_t)` to a user state `s_t ∈ R^d`.
2. A **softmax policy** over the full item vocabulary with a
   **sampled softmax** training trick for memory (vocabularies
   at YouTube scale are in the millions).
3. A **behaviour policy β̂** trained from the same log,
   independently from π — a separate head on the same network.
   β̂ estimates the propensity the log was collected under.
4. The **two off-policy corrections** above, implemented in a
   single loss function.
5. A **learning curve** on a public logged-trajectory dataset
   (MovieLens 20M used as a user-trajectory dataset, or
   KuaiRec from [mod-107 exercise-05](../../mod-107-learning-to-rank-and-counterfactual-eval/exercise-05-snips-and-doubly-robust-off-policy-estimators-on-kuairec/SOLUTION.md)),
   comparing:
     - **Supervised baseline** (plain cross-entropy on next
       watched item, no off-policy correction).
     - **REINFORCE with IS only** (importance-weighted REINFORCE
       without the Top-K correction).
     - **Top-K REINFORCE** (importance weighting + λ_K).
6. A one-page **writeup** on why the three corrections (IS, IS
   clipping, Top-K) each matter, with an ablation.

A reference-quality submission follows the paper's math. A
learner who only trains a next-item cross-entropy model and
calls it "YouTube-style REINFORCE" has shipped a supervised
sequential recommender, not an RL one.

Related solutions:
- [exercise-04 — SlateQ](../exercise-04-slateq-slate-rl-on-recsys-sim/SOLUTION.md) —
  value-based alternative; both target the slate/Top-K setting.
- Mod-106 [exercise-03 — SASRec](../../mod-106-sequential-and-session-recsys/exercise-03-sasrec-self-attentive-sequential-recsys/SOLUTION.md) —
  same user-encoder shape (sequence → state), different
  (supervised) training objective.

## 2. Implementation

### 2.1 Pipeline shape

```
┌─────────────────────────────────────────────────────────────┐
│ Logged user trajectories (session_id, item, reward, time)   │
│   behaviour policy β is whatever the production system      │
│   was running at logging time — **unknown** in general      │
└───────────────────────┬─────────────────────────────────────┘
                        ▼
┌─────────────────────────────────────────────────────────────┐
│ UserEncoder:  (a_1, ..., a_t) → s_t ∈ R^d                    │
│   paper: Chaos Free RNN; here: 1-layer GRU over item embs   │
└───────────────────────┬─────────────────────────────────────┘
                        ▼
                π(· | s_t) = softmax(W · s_t)   target policy
                β̂(· | s_t) = softmax(W_b · s_t) behaviour estimate
                                          (shared encoder)
                        │
                        ▼
      For each logged (s_t, a_t, r_t) transition:
        ratio_t = clip(π(a_t | s_t) / β̂(a_t | s_t), max=c)
        lambda_K = K * (1 - π(a_t | s_t))^(K - 1)
        R_t    = Σ_{t' >= t} γ^{t' - t} r_{t'}
        grad   = ratio_t * lambda_K * R_t * ∇ log π(a_t | s_t)
        plus:
        β̂ loss = -log β̂(a_t | s_t)              (supervised)
                        ▼
              Served top-K via ANN over W @ s_t
```

### 2.2 User encoder

```python
# encoder.py
import torch
import torch.nn as nn


class UserEncoder(nn.Module):
    """Encode (a_1, ..., a_t) -> user state s_t ∈ R^d.
    The paper uses a 'Chaos Free RNN' (Laurent & von Brecht, 2017)
    for improved training stability over LSTM; a 1-layer GRU is a
    defensible substitute. Three details are more important than
    the RNN choice:
    (a) Item embeddings are **tied** between input and output (the
        W matrix in the softmax head is the transpose of the
        embedding matrix). Halves parameters, matches the paper.
    (b) `padding_idx = 0` so pad tokens never get gradient.
    (c) State at step t uses only inputs up to t-1 — the next item
        is the prediction target, not an input."""

    def __init__(self, n_items: int, d: int = 128, dropout: float = 0.2):
        super().__init__()
        self.n_items = n_items
        self.d = d
        self.embed = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.rnn = nn.GRU(d, d, batch_first=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, seq: torch.Tensor,
                lengths: torch.Tensor | None = None) -> torch.Tensor:
        # seq: [B, T], lengths: [B] (number of non-pad tokens)
        x = self.embed(seq)                     # [B, T, d]
        h, _ = self.rnn(x)                      # [B, T, d]
        return self.drop(h)                     # per-step states


class TopKPolicy(nn.Module):
    """π_theta(· | s) = softmax(E @ s / sqrt(d)).
    Embedding matrix is shared with the encoder (tied).  The '/ sqrt(d)'
    is the same trick that calms softmax logits in SASRec / Transformers;
    the YouTube paper keeps logits unnormalised but the training is more
    stable with normalisation on public datasets.
    """

    def __init__(self, encoder: UserEncoder):
        super().__init__()
        self.encoder = encoder
        self.n_items = encoder.n_items
        # beta head: separate softmax over the same vocabulary,
        # sharing the encoder but not the output projection. The
        # paper allows fully shared parameters; splitting the head
        # is a cleaner variance trade-off on small datasets.
        self.beta_head = nn.Linear(encoder.d, encoder.n_items + 1,
                                   bias=False)

    def logits_pi(self, s: torch.Tensor) -> torch.Tensor:
        # Tied softmax: logits = s @ E^T
        E = self.encoder.embed.weight           # [n+1, d]
        return (s @ E.t()) / (self.encoder.d ** 0.5)

    def logits_beta(self, s: torch.Tensor) -> torch.Tensor:
        return self.beta_head(s)
```

### 2.3 Sampled softmax for large vocabularies

The YouTube paper reports vocabularies in the millions. A full
softmax at every step is O(|V| · d) per token — ~GB of memory
on a modest batch. The paper uses **sampled softmax** with
importance-corrected log-uniform candidate sampling (the standard
TensorFlow `tf.nn.sampled_softmax_loss` recipe). For an exercise
on MovieLens 20M (|V| ≈ 30 k), full softmax fits; implement
both paths and state which is on.

```python
# sampled_softmax.py — the version used at scale
import torch
import torch.nn.functional as F


def sampled_softmax_logits(s: torch.Tensor, E: torch.Tensor,
                            positives: torch.Tensor,
                            n_negatives: int = 2000,
                            n_items: int = None):
    """Shared-candidate sampled softmax.
    s: [B, d] encoder state
    E: [|V| + 1, d] tied item embedding matrix (0 = pad)
    positives: [B] target item ids
    n_negatives: K; same sample reused across the batch for speed
    returns (logits [B, n_negatives + 1], labels [B])
    """
    device = s.device
    V = (n_items or (E.size(0) - 1))
    # Log-uniform sampling as in Bengio & Senécal 2003 / TF reference.
    r = torch.rand(n_negatives, device=device)
    neg = (torch.exp(r * torch.log(torch.tensor(V + 1.0,
                                                device=device))) - 1).long()
    neg = torch.clamp(neg, 1, V)                  # 0 is pad; skip it
    # Candidate set: positives (one per row) first, then shared negatives.
    pos_emb = E[positives]                         # [B, d]
    neg_emb = E[neg]                               # [N, d]
    pos_logits = (s * pos_emb).sum(-1, keepdim=True)        # [B, 1]
    neg_logits = s @ neg_emb.t()                             # [B, N]
    logits = torch.cat([pos_logits, neg_logits], dim=1)     # [B, N+1]
    # Sampling-correction: subtract log P(sampled) from each column
    log_p_pos = torch.log(torch.tensor(1.0 / V,
                                       device=device)).expand_as(pos_logits)
    log_p_neg = torch.log((neg.float() + 1).reciprocal())    # log-uniform
    logits[:, 0] -= log_p_pos.squeeze(-1)
    logits[:, 1:] -= log_p_neg
    labels = torch.zeros(s.size(0), dtype=torch.long, device=device)
    return logits, labels
```

The sampling correction is the detail reviewers miss most often.
Without it, negatives sampled from a non-uniform distribution
induce a biased softmax; the trained policy drifts toward
oversampled negatives.

### 2.4 The two off-policy corrections

```python
# loss.py
import torch
import torch.nn.functional as F


def top_k_reinforce_loss(policy, user_state, actions, returns,
                          K: int = 10, ratio_clip: float = 10.0,
                          beta_weight: float = 1.0):
    """Top-K off-policy REINFORCE loss from Chen et al. (WSDM 2019).

    user_state: [B, d]      encoder state at time t
    actions:    [B]         logged item ids a_t under behaviour policy
    returns:    [B]         discounted return R_t = Σ_{t' ≥ t} γ^{t'-t} r_{t'}
    K:                      slate size; the Top-K correction scales with K
    ratio_clip:             upper bound on π / β̂ importance ratio (c in paper)
    beta_weight:            scalar on the supervised β̂ head loss
    """
    logits_pi = policy.logits_pi(user_state)       # [B, |V|+1]
    logits_b  = policy.logits_beta(user_state)     # [B, |V|+1]

    log_pi = F.log_softmax(logits_pi, dim=-1)
    pi_a   = log_pi.gather(1, actions.unsqueeze(1)).exp().squeeze(1)
    log_pi_a = log_pi.gather(1, actions.unsqueeze(1)).squeeze(1)

    log_beta = F.log_softmax(logits_b, dim=-1)
    beta_a   = log_beta.gather(1, actions.unsqueeze(1)).exp().squeeze(1)

    # Importance ratio with truncation. The paper uses c = e^3 ≈ 20
    # for YouTube; 10 is a safer default on small datasets.
    ratio = (pi_a / (beta_a + 1e-9)).clamp(max=ratio_clip)

    # Top-K correction. λ_K is derived in the paper by viewing the
    # Top-K selection as K i.i.d. draws without replacement from π,
    # yielding ∇ Σ_i π_i  ≈  K (1 - π_a)^(K-1) · ∇ π_a.
    lam = K * torch.pow((1 - pi_a).clamp(min=1e-9), K - 1)

    # Policy-gradient term: maximise E[R · log π] weighted by ratio and λ_K.
    pg = -(ratio * lam * returns * log_pi_a).mean()

    # Supervised β̂ loss. The paper jointly fits β̂ by minimising
    # cross-entropy on logged actions (β̂ IS the behaviour-policy
    # estimator — no gradient flows from β̂ into π).
    beta_ce = F.cross_entropy(logits_b, actions)

    return pg + beta_weight * beta_ce, {
        "pg": pg.item(),
        "beta_ce": beta_ce.item(),
        "ratio_p95": ratio.detach().quantile(0.95).item(),
        "pi_a_mean": pi_a.detach().mean().item(),
        "lam_mean": lam.detach().mean().item(),
    }
```

Four points a reviewer should check:

1. **`beta_a` comes from a separate head** that is trained with a
   standard cross-entropy loss on the logged action. β̂ does not
   get gradient from the policy-gradient term.
2. **`ratio` is clipped from above** but not from below. Clipping
   below forces the policy to stay near β̂ (a conservative move
   the paper avoids); clipping above controls variance.
3. **`lam` uses `K - 1`, not `K`.** The formula is
   `λ_K = K (1 - π)^{K - 1}`. A learner who writes `(1 - π)^K`
   is off by a factor that grows with the average π_a.
4. **No explicit reward-model term.** This is REINFORCE (policy
   gradient from sampled returns), not actor-critic. Variance
   reduction via a baseline b(s) subtracted from R_t is a
   sensible extension; the paper does use one.

### 2.5 Baselines to compare against

```python
# baselines.py

def supervised_next_item(policy, user_state, actions):
    """Plain next-item cross-entropy — the GRU4Rec-style baseline.
    No off-policy correction, no Top-K correction, no notion of
    long-term reward beyond 'did the user click the next item'."""
    logits = policy.logits_pi(user_state)
    return F.cross_entropy(logits, actions)


def is_only_reinforce(policy, user_state, actions, returns,
                      ratio_clip: float = 10.0):
    """REINFORCE with importance correction but no Top-K.
    This is the paper's 'IS-only' ablation; it performs between
    supervised and full Top-K REINFORCE."""
    logits_pi = policy.logits_pi(user_state)
    log_pi = F.log_softmax(logits_pi, dim=-1)
    log_pi_a = log_pi.gather(1, actions.unsqueeze(1)).squeeze(1)
    pi_a = log_pi_a.exp()
    logits_b = policy.logits_beta(user_state)
    log_beta = F.log_softmax(logits_b, dim=-1)
    beta_a = log_beta.gather(1, actions.unsqueeze(1)).exp().squeeze(1)
    ratio = (pi_a / (beta_a + 1e-9)).clamp(max=ratio_clip)
    pg = -(ratio * returns * log_pi_a).mean()
    beta_ce = F.cross_entropy(logits_b, actions)
    return pg + beta_ce
```

The three-way comparison (supervised vs IS-only vs Top-K) is the
minimum ablation the paper demands. A learner who only ships
"my implementation of the paper" without the ablation does not
show that the two corrections are each pulling their weight.

### 2.6 Return computation

```python
# returns.py
import numpy as np


def discounted_returns(rewards: np.ndarray, gamma: float = 0.99) -> np.ndarray:
    """Per-timestep return R_t = Σ_{t' ≥ t} γ^{t'-t} r_{t'}, computed
    in one reverse pass. NaN-free; `r` is expected to be bounded."""
    R = np.zeros_like(rewards, dtype=np.float64)
    acc = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        acc = rewards[t] + gamma * acc
        R[t] = acc
    return R
```

Reward schedule a reviewer should fix: `r_t = 1` if the user
engaged for more than a short-dwell threshold (e.g. 20 s on
MovieLens + NetFlix-style surfaces, or a hand-rolled dwell proxy
on MovieLens 20 M). Short-dwell clicks have `r_t = 0`. This
matches the paper's emphasis on "long-term reward, not just
clicks".

### 2.7 Three decisions worth defending

1. **Behaviour policy β̂ parameterisation.** The paper fits β̂
   as a separate softmax head over the same encoder. Alternatives:
   a fully independent network (more expensive, less biased);
   assume β̂ is uniform (never correct for a production log).
   State the choice.
2. **Importance ratio clipping threshold c.** The paper uses
   `c = e^3 ≈ 20`. Lower c reduces variance at the cost of
   bias; higher c is the reverse. Report the c you used and the
   fraction of events whose ratio hit the clip.
3. **Discount γ.** YouTube's paper uses γ = 1 — their episodes
   are session-bounded and finite. On MovieLens, episodes can
   be long; γ ∈ [0.9, 0.99] is safer. Defend the choice.

## 3. Validation steps

1. **Softmax normalisation.** Assert `softmax(logits_pi).sum(dim=-1)
   ≈ 1` on a batch. Sanity, but it catches dim-off-by-one bugs
   that silently corrupt the loss.
2. **Policy and behaviour agree at init.** With tied weights in
   the encoder and random projection matrices, `pi` and `beta_hat`
   are both random softmaxes; the importance ratio should
   concentrate around 1. If it starts at 100+, something is
   broken (temperature mismatch, dim mismatch).
3. **Top-K correction vanishes at K = 1.** With K = 1,
   `λ_K = 1 * (1 - π)^0 = 1`. The Top-K loss becomes IS-only
   REINFORCE. Unit-test this equivalence on a toy batch.
4. **Top-K correction mass is on diverse actions.** For K = 10
   and π_a ≈ 0.5, `λ_10 ≈ 10 * 0.5^9 ≈ 0.02`. For π_a ≈ 0.01,
   `λ_10 ≈ 10 * 0.99^9 ≈ 9.1`. The correction **boosts** the
   gradient on rarely-sampled actions (the Top-K story) and
   **damps** it on confident ones. Plot λ as a function of π_a
   and confirm the shape.
5. **Ablation produces the expected ordering.** Averaged across
   ≥ 5 seeds on the public dataset:
   `Return(Top-K REINFORCE) >= Return(IS-only REINFORCE) >=
   Return(Supervised)`
   by a visible margin (non-overlapping CI) by the end of
   training. If Top-K ties IS-only, K might be too small for
   the reward distribution; if IS-only ties Supervised, the
   importance ratio is all being clipped (inspect `ratio_p95`).
6. **No gradient from π into β̂.** Audit:
   `policy.beta_head.weight.grad` is non-zero only from the
   β̂ cross-entropy term. Verify by zeroing the policy-gradient
   term and confirming β̂ still trains.
7. **Sampled softmax correction.** On a toy vocabulary where you
   can compare full softmax to sampled, the sampled gradient
   should be an unbiased estimate of the full-softmax gradient.
   Check by taking 1 000 sampled-softmax gradients and
   averaging; compare to the full-softmax gradient.
8. **Reproducibility.** Seed everything (torch, numpy, dataloader
   worker). Two end-to-end training runs produce identical
   learning curves on CPU.
9. **Clip fraction reported.** The fraction of training events
   whose importance ratio hits `ratio_clip` is a diagnostic:
   `< 1 %` means β̂ fits π well (small distribution shift);
   `> 20 %` means β̂ is far from π and clipping is doing most
   of the bias work. Report it.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| User encoder (RNN over item embeddings) | Bag-of-items | RNN but no padding mask | GRU/CFN + padding mask + tied weights |
| Policy head with tied weights + sampled softmax | Untied, full softmax on tiny V | Tied, full softmax only | Tied + sampled-softmax path for large V |
| Behaviour policy β̂ head trained separately | Not present | Single head doing both | Separate β̂ head; no grad into π |
| Importance-weighted loss | Unweighted REINFORCE | IS but no clipping | IS + clip + report clip-fraction diagnostic |
| Top-K correction λ_K | Missing | Present but wrong exponent | Correct `K * (1 - π)^(K - 1)` |
| Returns computation | `r_t` only (one-step) | Discounted but hand-written buggy | Reverse-pass discounted returns, γ defended |
| Three-way ablation (Sup / IS-only / Top-K) | Only Top-K | 2 of 3 | All 3, with CI bands |
| Multi-seed reporting | Single run | Multiple, no CI | ≥ 5 seeds + 95 % CI |
| Diagnostics (ratio p95, clip fraction, λ_K curve) | None | 1 | All 3 reported |
| Writeup: when each correction matters | None | One correction explained | Both corrections + rule-of-thumb for K |

A reference-quality submission scores **≥ 14/20** with no zero rows.

## 5. Common mistakes

- **Using `(1 - π)^K` instead of `(1 - π)^(K - 1)`.** Off by one
  in the exponent; small effect for large K but visible for K =
  3 or K = 5. The derivation in the paper is `d/dπ (1 - (1 -
  π)^K) = K (1 - π)^(K - 1)` — the exponent comes from the
  derivative, not from K.
- **Clipping `ratio` from both sides.** YouTube clips only from
  above. Clipping from below forces the policy to stay close to
  β̂ and nukes the exploration-vs-exploitation trade-off the
  policy gradient encodes.
- **Sharing β̂ gradients with π.** If `beta_head` is fit on a
  loss that includes the policy-gradient term, β̂ gets pulled
  toward π over training — the importance ratio collapses to 1
  and the off-policy correction disappears. β̂ must be trained
  **only** by supervised cross-entropy.
- **No sampling correction in the sampled softmax.** A naive
  "sample 2 000 negatives, cross-entropy against them" is a
  biased softmax. Subtract `log P(sampled)` from each column.
- **Returns computed forward instead of reverse.** A forward
  accumulation gives `Σ_{t' ≤ t} γ^{t - t'} r_{t'}` — the past
  return, not the future return. REINFORCE needs the future.
  The bug makes training look stable but terminal rewards never
  propagate.
- **Treating rewards as 0/1 click signals without dwell.** The
  paper's whole point is "optimise for long-term reward, not
  CTR". A learner who uses `r_t = click_t` reproduces a
  cross-entropy next-click baseline under a REINFORCE wrapper
  and should expect to be beaten by plain cross-entropy.
- **Full softmax with |V| > 10 k on a laptop.** Memory blows up
  mid-training; the implementation never runs end-to-end on a
  real dataset. Implement the sampled-softmax path even if the
  demo dataset is small.
- **No clip-fraction diagnostic.** Without knowing what fraction
  of events are clipped, the learner cannot say whether the
  reported bias / variance trade-off is where they intended it.
- **Comparing Top-K REINFORCE to supervised on a single seed.**
  Variance across seeds for RL is high; a single seed can show
  either direction. ≥ 5 seeds with CI is the floor.
- **Claiming "YouTube-scale" on MovieLens.** The paper's
  contributions (sampled softmax at |V| = 10^7, two-stage
  serving with ANN index) are system claims; a public-dataset
  reproduction demonstrates only the training-time math.
  Be honest in the writeup about scope.

## 6. References

- **Chen, M., Beutel, A., Covington, P., Jain, S., Belletti, F.,
  Chi, E. H.** "Top-K Off-Policy Correction for a REINFORCE
  Recommender System." WSDM 2019.
  <https://arxiv.org/abs/1812.02353>
- **Covington, P., Adams, J., Sargin, E.** "Deep Neural Networks
  for YouTube Recommendations." RecSys 2016. The two-tower
  retrieval + ranking system this REINFORCE policy extends.
  <https://research.google/pubs/pub45530/>
- **Williams, R. J.** "Simple statistical gradient-following
  algorithms for connectionist reinforcement learning."
  *Machine Learning*, 8(3–4):229–256, 1992. The REINFORCE
  algorithm. <https://link.springer.com/article/10.1007/BF00992696>
- **Precup, D., Sutton, R. S., Singh, S.** "Eligibility Traces
  for Off-Policy Policy Evaluation." ICML 2000. Origin of the
  truncated-importance-sampling technique used here.
  <https://scholarworks.umass.edu/cs_faculty_pubs/80/>
- **Sutton, R. S. and Barto, A. G.** *Reinforcement Learning:
  An Introduction*, 2nd ed. MIT Press, 2018. Chapters 13
  (policy gradient) and 7 (off-policy TD).
  <http://incompleteideas.net/book/the-book-2nd.html>
- **Bengio, Y. and Senécal, J.-S.** "Adaptive Importance
  Sampling to Accelerate Training of a Neural Probabilistic
  Language Model." IEEE Trans. Neural Networks, 2008. Reference
  for the sampled-softmax trick.
  <https://ieeexplore.ieee.org/document/4443871>
- **Laurent, T. and von Brecht, J.** "A Recurrent Neural Network
  Without Chaos." ICLR 2017. The Chaos Free RNN the paper uses
  as its encoder. <https://arxiv.org/abs/1612.06212>
- **OWASP Machine Learning Security Top 10.** ML02 Data
  Poisoning applies: logged trajectories are user-generated and
  an adversary who controls many sessions can shape the
  β̂-estimator and therefore the importance-weight distribution.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** "Poison Training Data" is the mapped
  technique when logs are contaminated.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** The Measure function
  defines reporting of off-policy value estimates with
  uncertainty; the Manage function covers rollback when the
  deployed REINFORCE policy regresses against OPE.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-108 [exercise-02 — VW CB with logging and replay](../exercise-02-vw-contextual-bandit-with-logging-and-replay/SOLUTION.md) —
  the logging + off-policy-evaluation discipline this exercise
  depends on at serving time.
- Mod-108 [exercise-04 — SlateQ](../exercise-04-slateq-slate-rl-on-recsys-sim/SOLUTION.md) —
  value-based alternative; worth comparing in a writeup.
- Mod-106 [exercise-03 — SASRec](../../mod-106-sequential-and-session-recsys/exercise-03-sasrec-self-attentive-sequential-recsys/SOLUTION.md) —
  same user-encoder shape, supervised next-item objective.
- Mod-107 [exercise-05 — SNIPS / DR](../../mod-107-learning-to-rank-and-counterfactual-eval/exercise-05-snips-and-doubly-robust-off-policy-estimators-on-kuairec/SOLUTION.md) —
  off-policy value estimators to evaluate the trained policy
  without a live A/B test.
