# exercise-04 — SlateQ Slate-RL on a Recsys Simulator — Reference Solution

## 1. Solution overview

This exercise moves beyond single-item bandits into **slate
recommendation under a reinforcement-learning objective**:
every "action" the policy takes is a **slate** of K items
drawn from an N-item catalogue, and the system optimises
**long-term user return** (cumulative reward over an interaction
trajectory) rather than a single-step click probability.

The canonical reference is Ie, Jain, Wang, Narvekar, Agarwal,
Wu, Chen, Boutilier, 2019, *Reinforcement Learning for Slate-
based Recommender Systems: A Tractable Decomposition and
Practical Methodology* (IJCAI 2019) — the **SlateQ** paper.
The paper's two load-bearing ideas are:

1. A **slate Q-value decomposition** under a factorised user
   choice model (typically conditional logit): the Q-value of
   a slate is the sum over slate items of
   `P(i chosen | slate, user) * Q(user, i)`. This makes the
   combinatorial slate argmax tractable — picking the top-K
   items by a scalar score Q(user, i) weighted by the choice
   probability is exact under the choice model.
2. **Off-policy fitted Q-learning** with the slate decomposition
   as the Bellman backup, trained on logged slate interactions
   from the production system. Same training-data shape as
   DQN; different target.

The reference simulator is Google's **RecSim** (Ie et al., 2019,
*RecSim: A Configurable Simulation Platform for Recommender
Systems*) — the interactive long-horizon test bed SlateQ is
evaluated on in the paper. RecSim ships a reference SlateQ agent
in `recsim.agents.slate_decomp_q_agent`; the exercise is to
reproduce the paper's SlateQ trajectory under a simplified RecSim
environment (Interest Evolution or Interest Exploration) and
compare against a myopic greedy policy.

Deliverable:

1. A RecSim environment configured with a known user-state
   dynamics (Interest Evolution is the standard choice).
2. A **greedy baseline** that picks the top-K items by expected
   immediate reward `v(user, item)` — no planning. This is the
   "contextual bandit on a slate" baseline SlateQ is compared
   against.
3. A **SlateQ agent** that learns per-item Q-values
   `Q(user, item)` via TD-learning, and selects the slate by the
   decomposition above using a conditional-logit choice model
   with known parameters.
4. A **learning curve** of cumulative episode return for both
   agents, averaged over ≥ 20 seeds, showing SlateQ overtakes
   the greedy baseline in environments with non-trivial user-
   state dynamics and tying it in degenerate (stateless) ones.
5. A **writeup** on the two ways the decomposition can be wrong
   in practice (choice model mis-specified, items not
   independent given the slate) and how to detect each in logs.

A reference-quality submission is runnable: `python train_slateq.py
--env interest_evolution --seed 0` produces a reproducible
learning curve and a saved checkpoint. A learner who delivers a
design document only without a RecSim run does not meet the
criterion of "demonstrates slate decomposition empirically".

Related solutions:
- [exercise-01](../exercise-01-bandit-baselines-eps-greedy-ucb-thompson-linucb/SOLUTION.md) —
  bandit baselines; SlateQ is the slate-level RL analogue.
- [exercise-05](../exercise-05-top-k-off-policy-reinforce-youtube-style/SOLUTION.md) —
  Top-K off-policy REINFORCE: a parallel, policy-gradient
  approach to slate / Top-K recommendation.

## 2. Implementation

### 2.1 Pipeline shape

```
┌────────────────────────────────────────────────────────────┐
│ RecSim Environment (Interest Evolution)                    │
│                                                            │
│   user_state_t  = latent interest vector in R^d            │
│   docs_t        = N candidates with topic / quality feats  │
│   render slate  = agent picks K <= N items                 │
│   choice        = user chooses 0 or 1 item via conditional │
│                    logit over slate + "null" option        │
│   reward        = quality of chosen doc (0 if null)        │
│   transition    = interest drifts toward the chosen doc's  │
│                    topic — the long-horizon signal         │
└───────────────────┬────────────────────────────────────────┘
                    │ (state, slate, choice_idx, reward, next_state)
                    ▼
┌────────────────────────────────────────────────────────────┐
│ Agent                                                      │
│   Greedy:  slate = top-K by v_hat(state, doc)              │
│   SlateQ:  slate = argmax_A Σ_{i∈A} P(i | A, s) ·          │
│                                   (r_hat(s, i) + γ V(s'))  │
│   Trained via fitted Q-learning on logged transitions.     │
└────────────────────┬───────────────────────────────────────┘
                     ▼
              Episode return E[Σ γ^t r_t]
              averaged across seeds
```

### 2.2 Why the slate argmax decomposes

The paper's claim is **not** "a greedy top-K by per-item Q is
optimal" — that is the baseline SlateQ beats. It is the stronger
claim: **under a factorised choice model**, the slate argmax
collapses to a per-item ranking **weighted by the choice
probability of each item in the slate**.

Conditional logit choice model:

```
P(i chosen | slate A, state s) = exp(w(s, i))
                                 ──────────────────────────────
                                 1 + Σ_{j ∈ A} exp(w(s, j))

P(nothing chosen | A, s)        = 1
                                 ──────────────────────────────
                                 1 + Σ_{j ∈ A} exp(w(s, j))
```

The `w(s, i)` scores are the **attractiveness** of item i to user
s — RecSim exposes them directly; in a production system they
would be a learned CTR model. The "+1" term is the null option
(user leaves without picking).

The slate Q-value is then

```
Q(s, A) = Σ_{i ∈ A} P(i | A, s) · (r(s, i) + γ V(s'))
```

where `V(s') = E_{i}[max_{A'} Q(s', A')]` is the slate value at
the next state. The paper calls this the **"Sum of per-item TD
targets weighted by choice probability"** decomposition. It is
exact under the factorised-logit assumption, which is how RecSim
is configured by default.

**SlateQ-TopK selection.** Because `P(i | A, s)` depends on A,
the slate argmax is not literally "top-K by `r_hat + γ V`" — but
the paper shows two efficient relaxations:

1. **TopK selection** — sort items by
   `exp(w(s, i)) * (r_hat(s, i) + γ V(s'))` and take the top K.
   Exact when all items have equal attractiveness; a tight
   relaxation otherwise. Fast, ships first.
2. **LP / fractional relaxation** — solve a small linear
   program to pick the K items; strictly optimal under the
   conditional-logit model. Slower, use when K is small (e.g.
   ≤ 10) and N × K cost is dominated by LP time.

The exercise expects TopK; mention LP as the stronger option.

### 2.3 Greedy baseline

```python
# greedy_agent.py
import numpy as np


class GreedyBaseline:
    """Myopic slate agent: picks K docs by predicted immediate reward.
    This is 'contextual bandit on a slate' — no planning, no γ, no
    accounting for the user's state transition after the choice.
    SlateQ is supposed to beat this in environments where the user
    state drifts in response to what is shown."""

    def __init__(self, K: int):
        self.K = K

    def act(self, state: np.ndarray, docs: np.ndarray,
            v_hat) -> list[int]:
        # docs: [N, d_doc]; v_hat(state, docs) -> [N] expected reward
        scores = v_hat(state, docs)
        topK = np.argsort(-scores)[: self.K]
        return topK.tolist()

    def update(self, *args, **kwargs):
        pass        # baseline is not trained in this exercise
```

### 2.4 SlateQ agent

```python
# slateq_agent.py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QItem(nn.Module):
    """Scalar per-item Q-value conditional on user state.
    Input: user state s (d_s) + doc features e_i (d_d).
    Output: Q(s, i) — the expected discounted return if item i is
    the one the user picks and the trajectory continues under the
    learned slate policy.
    """

    def __init__(self, d_s: int, d_d: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_s + d_d, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        # s: [B, d_s]; e: [B, N, d_d]  → [B, N]
        B, N, d_d = e.shape
        s_rep = s.unsqueeze(1).expand(B, N, -1)
        return self.net(torch.cat([s_rep, e], dim=-1)).squeeze(-1)


def slate_topk(q_item: torch.Tensor, w_attr: torch.Tensor,
               K: int) -> torch.Tensor:
    """TopK relaxation of the conditional-logit slate argmax.
    q_item:  [B, N]  predicted Q(s, i)
    w_attr:  [B, N]  attractiveness score w(s, i)
             — in Interest Evolution these come from the env;
               in production they would be a learned CTR model.
             — the SlateQ paper proves this product sort is exact
               when attractiveness is uniform across items; it is
               a tight relaxation otherwise, which is why the paper
               offers the LP alternative for small K.
    returns: [B, K]  item indices
    """
    score = torch.exp(w_attr) * q_item
    return torch.topk(score, K, dim=-1).indices


def bellman_target(r: torch.Tensor,            # [B]  observed reward
                   gamma: float,
                   q_next_all: torch.Tensor,   # [B, N] per-item Q at s'
                   w_next: torch.Tensor,       # [B, N] attractiveness at s'
                   K: int) -> torch.Tensor:
    """Target y_t for the Q head.  SlateQ decomposition:
       V(s') = Σ_{i ∈ A'} P(i | A', s') · Q(s', i)
    where A' is the slate the greedy SlateQ policy would pick at
    s'.  This is 'learning that is one bootstrap step ahead of a
    slate the agent would itself have shipped'."""
    topK = slate_topk(q_next_all, w_next, K)              # [B, K]
    gathered_q  = q_next_all.gather(1, topK)               # [B, K]
    gathered_w  = w_next.gather(1, topK)                   # [B, K]
    # Conditional-logit P(i | A', s'): softmax over K + 1 with the
    # +1 'null' column at attractiveness = 0 (exp(0) = 1).
    null = torch.zeros(gathered_w.size(0), 1,
                        device=gathered_w.device)
    logits = torch.cat([gathered_w, null], dim=1)          # [B, K+1]
    p = F.softmax(logits, dim=1)[:, :K]                    # [B, K]
    V_next = (p * gathered_q).sum(dim=1)                   # [B]
    return r + gamma * V_next
```

Training loop uses **fitted Q-learning** on a replay buffer of
`(s, slate, chosen_idx, r, s')` tuples. On each minibatch:

1. Score per-item Q at `s` for every doc in the slate and in a
   candidate set at `s'`.
2. Compute the target `y` via the Bellman target function above.
3. Loss is the MSE between `Q(s, chosen_doc)` and `y` — the
   update is on the **chosen** item only. Items in the slate
   that the user didn't pick get no direct supervision; they are
   updated only through their influence on the slate selection
   at future steps.

The last point is where learners often get confused. Intuitively
it feels like "I showed four items; none of them got a click;
shouldn't I negatively update all four?" The answer is no,
because the user picked a **null option** — a separate signal.
SlateQ uses the choice probability for negative supervision
implicitly through the next-state value; a direct negative
update on un-clicked items is a bandit heuristic that corrupts
the Q estimate (see "common mistakes").

### 2.5 Training driver

```python
# train.py
import gym                 # RecSim registers with gym
import recsim.environments.interest_evolution as ie
import numpy as np
import torch


def train_slateq(seed: int = 0, n_episodes: int = 500,
                 slate_size: int = 3, gamma: float = 0.9):
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = ie.create_environment({
        'num_candidates': 10,
        'slate_size': slate_size,
        'resample_documents': True,
        'seed': seed,
    })
    # ... build QItem net, optimiser, replay buffer, ...
    returns = []
    for ep in range(n_episodes):
        obs = env.reset()
        done = False
        G, t = 0.0, 0
        while not done:
            state = obs['user']
            docs = np.stack(list(obs['doc'].values()))
            attr = compute_attractiveness(state, docs)      # env-provided
            slate = select_slate(state, docs, attr, slate_size)
            obs, r, done, info = env.step(slate)
            replay.push(state, docs, slate, info['click'], r,
                         obs['user'])
            train_step(replay, gamma)
            G += (gamma ** t) * r
            t += 1
        returns.append(G)
    return np.array(returns)
```

Report `returns` averaged over seeds; the SlateQ learning curve
should sit above the greedy baseline's curve after
~100 episodes on Interest Evolution. In Interest Exploration
(no state dynamics), the two curves should overlap — that's the
negative control.

### 2.6 Three decisions worth defending

1. **Choice model (conditional logit vs multinomial logit vs
   data-driven).** Interest Evolution's choice model is
   conditional logit with known weights; a production
   implementation needs a learned choice model that matches the
   decomposition. State which one you use and defend why.
2. **Slate selection relaxation (TopK vs LP vs sampling).**
   TopK is fastest; LP is exact under conditional logit;
   sampling is noisy but cheap. The exercise takes TopK;
   mention the others.
3. **Replay buffer and off-policy correction.** SlateQ is an
   off-policy algorithm — the behaviour policy at logging time
   is not the policy you're training. State whether you use
   importance sampling, Retrace(λ), or naive off-policy TD.
   The paper uses naive TD under the choice-model
   decomposition; it only works because the decomposition is
   over the **next state's slate value**, not the logged
   action.

## 3. Validation steps

1. **Environment configured deterministically.** Seed RecSim,
   torch, numpy. Two training runs with the same seed produce
   identical learning curves to numerical noise (adam + GPU
   non-determinism can add bit-level drift; CPU mode is
   bit-identical).
2. **Greedy baseline sanity.** On a stateless environment
   (e.g., Interest Exploration configured without state
   transition), the greedy baseline should perform at the same
   level as SlateQ after SlateQ converges. If SlateQ is
   strictly better here, either the environment is not truly
   stateless or the greedy baseline is buggy.
3. **SlateQ on Interest Evolution wins.** Averaged across
   ≥ 20 seeds, SlateQ's mean cumulative episode return exceeds
   the greedy baseline's by a clear margin (non-overlapping 95 %
   CI) by episode ≈ 300. If it doesn't, the most common cause
   is a missing `γ` on the target (the agent is secretly myopic
   again).
4. **TD target uses next-slate decomposition.** Unit test on a
   toy state: assert that `bellman_target(r=0, gamma=1,
   q_next_all=[1, 2, 3, 4], w_next=[0, 0, 0, 0], K=3)` returns
   `(1 + 2 + 3) / 4 = 1.5` (the three top-attractiveness items
   each with equal choice probability `1/(3+1)`, Q values 1,
   2, 3; V = 6 / 4 = 1.5). This locks down the decomposition.
5. **Only chosen item updated.** Inspect gradients during
   training: only `Q(s, chosen_doc)` has nonzero gradient from
   a single transition. Items that were in the slate but
   un-chosen should have gradient 0 from the direct loss (they
   do get gradient from their appearance in `V(s')` at other
   transitions).
6. **γ sensitivity.** Train at `γ = 0.0` (myopic), `γ = 0.9`,
   `γ = 0.99`. At γ = 0, SlateQ should collapse to the greedy
   baseline (its target becomes just `r`). If it doesn't,
   there's a separate bug.
7. **Replay buffer discipline.** Replay buffer must store at
   least 10 × batch size of transitions; sample uniformly at
   random. No prioritized replay in the reference
   implementation (the paper's experiments use uniform).
8. **Choice model consistency.** The attractiveness `w` used
   for the slate TopK selection and the one used in the target
   `P(i | A, s')` must come from the same source. A learner
   who computes `w` from a different model in the two places
   has a quiet bug — slate selection and target computation
   drift apart.
9. **No negative supervision on un-chosen items.** Audit the
   loss: it should include only the term for the item the user
   clicked (or the null option — handled by not updating when
   `info['click'] == 'null'`). If the loss includes per-item
   BCE on all slate items, that's a bandit heuristic,
   not SlateQ.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Choice-model decomposition explained | Not covered | Conditional logit named but formula unclear | Formula written, null option included |
| Slate TopK selection by `exp(w) * (r + γ V)` | Missing exp | TopK but no `exp(w)` weighting | Correct, with a note that LP is exact |
| Fitted Q-learning target with next-slate V(s') | TD on r only | Includes γ but not slate decomp | SlateQ target fully implemented |
| Greedy baseline present | No baseline | Baseline exists; no comparison plot | Baseline + comparison plot with CI |
| RecSim environment configured + seeded | Hand-rolled env | RecSim used, seed unclear | RecSim Interest Evolution + explicit seed |
| Multi-seed learning curve | Single run | Multiple runs; no CI | ≥ 20 seeds + 95 % CI band |
| Only-chosen-item update discipline | Updates all slate items | Chosen-item update but no audit | Correct + gradient audit test |
| γ sensitivity reported | Single γ | γ = 0 vs γ = 0.9 | γ = 0 / 0.9 / 0.99 with learning curves |
| Stateless-env negative control | Not run | Run but not compared | Run and shown to tie with greedy |
| Writeup: when SlateQ > greedy; failure modes | None | One failure | Two failure modes + detection recipe |

A reference-quality submission scores **≥ 14/20** with no zero rows.

## 5. Common mistakes

- **Treating un-chosen slate items as negatives.** Intuitive but
  wrong: SlateQ's loss updates **only** the chosen item. Un-
  chosen items in the slate are already down-weighted by the
  choice model's probability; adding a BCE negative term on
  them is a bandit heuristic that double-counts and biases the
  Q estimate.
- **Dropping the null option from the softmax.** The null column
  (user leaves without picking) is what keeps attractiveness
  anchored. Without it, every slate has P(something chosen) =
  1, and the target collapses to the attractiveness-weighted
  average of Q values ignoring whether the user would actually
  engage.
- **Using `exp(w) * (r + γ V)` with `V` = Q of the best single
  item.** `V(s')` is the **slate** value at `s'`, not the single-
  item max Q. Replacing one with the other turns SlateQ into a
  myopic single-item DQN with cosmetic slate wrapping.
- **Different attractiveness in selection and target.** Training
  the Q head with a target that uses attractiveness `w_target`
  while selecting slates with `w_select` drifts the policy away
  from what the target is modelling. Pin them to the same model.
- **Random split of a sequential log.** The RL replay buffer is
  fine to sample uniformly at random, but the **evaluation log**
  — if you're doing off-policy eval on production logs — must
  be split by episode / session, not by transition. A random
  split across transitions leaks future-state information into
  the behaviour-policy value estimate.
- **γ = 1 on an infinite-horizon problem.** The Bellman recursion
  diverges in expectation. RecSim episodes are finite; γ = 1 is
  defensible only if the episode length is bounded and known.
- **No multi-seed averaging.** Single-seed learning curves
  routinely cross across seeds for RL. Without ≥ 20 seeds and a
  CI, the "SlateQ beats greedy" claim is anecdotal.
- **Prioritized replay in the reference baseline.** The SlateQ
  paper uses uniform replay. PER changes the gradient
  distribution and makes the comparison to the paper's numbers
  not apples-to-apples. Save it for an ablation.
- **Ignoring that RecSim's choice model is a lab assumption.**
  Production choice models are learned, not given. The SlateQ
  decomposition is exact **only under the assumed choice model**.
  A learner who ships SlateQ with a mis-specified choice model
  is implicitly running a different algorithm.
- **No stateless negative control.** If you can't show that
  SlateQ ties the greedy baseline when the environment has no
  state dynamics, the win on Interest Evolution could be a bug
  in the baseline rather than a feature of SlateQ.

## 6. References

- **Ie, E., Jain, V., Wang, J., Narvekar, S., Agarwal, R.,
  Wu, R., Cheng, H.-T., Lustman, M., Gatto, V., Covington, P.,
  McFadden, J., Chandra, T., Boutilier, C.** "Reinforcement
  Learning for Slate-based Recommender Systems: A Tractable
  Decomposition and Practical Methodology." IJCAI 2019.
  <https://arxiv.org/abs/1905.12767>
- **Ie, E., Hsu, C.-W., Mladenov, M., Jain, V., Narvekar, S.,
  Wang, J., Wu, R., Boutilier, C.** "RecSim: A Configurable
  Simulation Platform for Recommender Systems." arXiv:1909.04847,
  2019. The simulator this exercise uses.
  <https://arxiv.org/abs/1909.04847>
  <https://github.com/google-research/recsim>
- **Sutton, R. S. and Barto, A. G.** *Reinforcement Learning:
  An Introduction*, 2nd ed. MIT Press, 2018. Chapter 6
  (temporal-difference learning) and chapter 11 (off-policy
  methods) are prerequisites for this exercise.
  <http://incompleteideas.net/book/the-book-2nd.html>
- **Mnih, V., Kavukcuoglu, K., Silver, D., et al.** "Human-
  level control through deep reinforcement learning." *Nature*
  518, 529–533 (2015). The DQN paper whose replay-buffer and
  target-network discipline this implementation reuses.
  <https://www.nature.com/articles/nature14236>
- **OWASP Machine Learning Security Top 10.** ML02 Data
  Poisoning: a user with persistent state is trivially a
  poisoning target (click-fraud farms that shape the user-state
  distribution and therefore the trained Q head).
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** "Manipulate AI Model" / "Poison Training
  Data" techniques apply to reward-channel adversaries against
  an RL recommender. <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** The Measure function
  frames episode return / regret as the trustworthy-metric
  surface; the Manage function covers rollback of a new RL
  policy that fails OPE gates.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-108 [exercise-02 — VW CB with logging and replay](../exercise-02-vw-contextual-bandit-with-logging-and-replay/SOLUTION.md) —
  the logging + off-policy-evaluation discipline the RL version
  of this depends on.
- Mod-108 [exercise-05 — Top-K off-policy REINFORCE](../exercise-05-top-k-off-policy-reinforce-youtube-style/SOLUTION.md) —
  alternative policy-gradient approach to slate recommendation
  at YouTube scale.
- Mod-110 — evaluation and online experimentation — where the
  long-horizon return claim is validated with live users
  (solutions filling in on the ongoing autonomous cycle).
