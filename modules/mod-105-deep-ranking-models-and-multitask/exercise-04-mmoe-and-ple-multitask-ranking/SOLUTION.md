# exercise-04 — MMoE and PLE Multi-Task Ranking — Reference Solution

## 1. Solution overview

Most production ranking surfaces are multi-task: the ranker predicts
**click, dwell, like, share, complete** simultaneously and the
serving layer combines them into one score. A single shared tower
over-generalises; separate towers per task waste capacity and
coordinate updates badly. **Multi-gate Mixture-of-Experts (MMoE)**
and **Progressive Layered Extraction (PLE)** are the two
architectures the field has converged on for this problem.

- **MMoE** (Ma et al., KDD 2018). A bank of **shared experts**
  (small MLPs) sits on top of the shared embedding + dense features.
  Each task has its own **gate** — a softmax that weights the
  experts for that task. The task tower consumes the gated-average
  of the experts.
- **PLE** (Tang et al., RecSys 2020). The same idea, but experts
  are explicitly partitioned into **task-specific experts** (fed
  only into one task's gate) and **shared experts** (fed into every
  task's gate). Stacking multiple PLE layers gives a *progressive*
  separation of task-specific signal from shared signal; the paper
  shows this cures the "seesaw" effect (one task's loss drops while
  another's rises).

A reference-quality submission produces:

1. A `MMoE` module and a `PLE` module that share a common
   `SharedBackbone` (embeddings + bottom dense features).
2. A multi-task training loop that computes a weighted sum of per-
   task losses and reports per-task val metrics.
3. A **comparison** between a **shared-bottom** baseline, MMoE,
   and PLE on the same dataset and tasks (minimum: CTR + dwell, or
   CTR + conversion from a public dataset).
4. A plot or table showing the **seesaw effect**: on the shared-
   bottom baseline, co-training degrades at least one task compared
   to its single-task ceiling; on MMoE/PLE, both tasks are ≥ their
   single-task performance (or the gap is quantified).
5. A short writeup on gate selection, routing entropy, and expert
   utilisation — the diagnostics that matter if this model is
   going to serve traffic.

## 2. Implementation

### 2.1 Pipeline shape

```
shared features (sparse embeddings + dense)
        │
        ▼
┌───────────────────────┐
│ SharedBackbone        │   EBC + numerical embeddings + bottom MLP
│   → h ∈ ℝ^H           │
└───────┬───────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ Expert bank                                              │
│   MMoE:  E shared experts                                │
│   PLE :  per-task experts + shared experts, stacked      │
└──────────┬──────────────────────┬──────────────────────┘
           │                      │
           ▼                      ▼
     gate_ctr(h)              gate_dwell(h)   (softmax over experts)
           │                      │
   expert-weighted mix     expert-weighted mix
           │                      │
           ▼                      ▼
     tower_ctr → logit_ctr    tower_dwell → logit_dwell
           │                      │
           ▼                      ▼
     BCE loss                 regression / BCE
                 total_loss = Σ w_k · loss_k
```

### 2.2 MMoE module

```python
# mmoe.py
import torch
import torch.nn as nn

class Expert(nn.Sequential):
    def __init__(self, in_dim, hidden=(128, 64)):
        layers = []
        dims = [in_dim, *hidden]
        for i in range(len(dims) - 1):
            layers += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU()]
        super().__init__(*layers)


class MMoE(nn.Module):
    def __init__(self, in_dim: int, task_names: list[str],
                 n_experts: int = 4, expert_hidden=(128, 64),
                 tower_hidden=(64,)):
        super().__init__()
        self.task_names = task_names
        self.experts = nn.ModuleList(
            [Expert(in_dim, hidden=expert_hidden) for _ in range(n_experts)])
        exp_out = expert_hidden[-1]
        self.gates = nn.ModuleDict({
            t: nn.Linear(in_dim, n_experts) for t in task_names})
        self.towers = nn.ModuleDict({
            t: self._tower(exp_out, tower_hidden) for t in task_names})

    @staticmethod
    def _tower(in_dim, hidden):
        dims = [in_dim, *hidden, 1]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        return nn.Sequential(*layers)

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        # h: [B, in_dim]
        E = torch.stack([e(h) for e in self.experts], dim=1)   # [B, n_experts, exp_out]
        out = {}
        gates = {}
        for t in self.task_names:
            g = torch.softmax(self.gates[t](h), dim=-1)        # [B, n_experts]
            gates[t] = g
            z = torch.einsum("be,bed->bd", g, E)               # [B, exp_out]
            out[t] = self.towers[t](z).squeeze(-1)             # [B]
        return out, gates
```

### 2.3 PLE module

```python
# ple.py
import torch
import torch.nn as nn
from mmoe import Expert

class CGCLayer(nn.Module):
    """Customized Gate Control: per-task experts + shared experts, one layer."""
    def __init__(self, in_dim: int, task_names: list[str],
                 n_task_experts: int = 1, n_shared_experts: int = 1,
                 expert_hidden=(128, 64)):
        super().__init__()
        self.task_names = task_names
        self.n_task = n_task_experts
        self.n_shared = n_shared_experts
        self.task_experts = nn.ModuleDict({
            t: nn.ModuleList([Expert(in_dim, hidden=expert_hidden)
                              for _ in range(n_task_experts)])
            for t in task_names})
        self.shared_experts = nn.ModuleList(
            [Expert(in_dim, hidden=expert_hidden) for _ in range(n_shared_experts)])
        # Each task gate selects over (its own experts + shared).
        self.gates = nn.ModuleDict({
            t: nn.Linear(in_dim, n_task_experts + n_shared_experts)
            for t in task_names})

    def forward(self, h: torch.Tensor) -> tuple[dict[str, torch.Tensor],
                                                dict[str, torch.Tensor]]:
        shared = torch.stack([e(h) for e in self.shared_experts], dim=1)
        task_outs = {}
        gates = {}
        for t in self.task_names:
            t_experts = torch.stack(
                [e(h) for e in self.task_experts[t]], dim=1)
            pool = torch.cat([t_experts, shared], dim=1)       # [B, n_task + n_shared, D]
            g = torch.softmax(self.gates[t](h), dim=-1)
            gates[t] = g
            task_outs[t] = torch.einsum("be,bed->bd", g, pool)
        return task_outs, gates


class PLE(nn.Module):
    def __init__(self, in_dim: int, task_names: list[str],
                 n_layers: int = 2, n_task_experts: int = 1,
                 n_shared_experts: int = 1, expert_hidden=(128, 64),
                 tower_hidden=(64,)):
        super().__init__()
        self.task_names = task_names
        self.layers = nn.ModuleList()
        current_dim = in_dim
        for _ in range(n_layers):
            self.layers.append(CGCLayer(current_dim, task_names,
                                         n_task_experts, n_shared_experts,
                                         expert_hidden))
            current_dim = expert_hidden[-1]
        self.towers = nn.ModuleDict({
            t: self._tower(current_dim, tower_hidden) for t in task_names})

    @staticmethod
    def _tower(in_dim, hidden):
        dims = [in_dim, *hidden, 1]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        return nn.Sequential(*layers)

    def forward(self, h: torch.Tensor):
        task_inputs = {t: h for t in self.task_names}
        gates_per_layer = []
        for layer in self.layers:
            task_outs, gates = layer(h)
            gates_per_layer.append(gates)
            h = next(iter(task_outs.values()))   # placeholder; in practice feed per-task
            # For a cleaner implementation, extend CGCLayer to accept per-task inputs.
        logits = {t: self.towers[t](task_outs[t]).squeeze(-1)
                  for t in self.task_names}
        return logits, gates_per_layer
```

Note: the simplification above feeds the same `h` into each CGC
layer. A production-fidelity PLE feeds *the task's own output from
the previous layer* into that task's experts and the shared
pool — see Tang et al. 2020 Fig. 2. The exercise's deliverable
should mirror the paper's flow.

Two properties the review will check:

- **Each task has its own gate.** A single gate shared across tasks
  is the "OMoE" degenerate variant and is worse on every published
  benchmark. The code must have `nn.ModuleDict` of gates, one per
  task.
- **Softmax gating, not sigmoid or linear.** The gate is a
  probability distribution over experts. A sigmoid-per-expert
  scheme is a different model and loses the convex-combination
  interpretation.

### 2.4 Training loop

```python
# train.py
import torch

TASK_SPECS = {
    "ctr":   {"loss_fn": torch.nn.functional.binary_cross_entropy_with_logits,
              "weight": 1.0},
    "dwell": {"loss_fn": torch.nn.functional.mse_loss,
              "weight": 0.3},
}

def train_step(backbone, head, batch, opt):
    h = backbone(batch["dense"], batch["sparse"])
    logits, gates = head(h)
    total = 0.0
    per_task = {}
    for t, spec in TASK_SPECS.items():
        l = spec["loss_fn"](logits[t], batch[t].float())
        per_task[t] = l.detach().item()
        total = total + spec["weight"] * l
    opt.zero_grad(set_to_none=True)
    total.backward()
    opt.step()
    return total.item(), per_task, gates
```

### 2.5 The baseline, and what to compare

For a fair comparison the exercise ships three heads over the same
`SharedBackbone`:

1. **Shared-bottom**: a single MLP after the backbone, with per-
   task linear output heads. No experts, no gates.
2. **MMoE**: as in §2.2.
3. **PLE**: as in §2.3.

Train all three with the same backbone initialisation, loss
weights, and schedule. Report, per task:

- Val loss (BCE or MSE, task-appropriate).
- Val AUC (for binary tasks) or Pearson correlation (for
  regression tasks).
- Per-seed values across three seeds.

Also fit a **single-task ceiling** per task: train a backbone +
single tower on only that task. The gap between a multi-task model
and its single-task ceiling is the measure of multi-task
interference.

### 2.6 Diagnostics for a multi-task head

A production ranker needs more than a metric panel. The reference
writeup reports:

- **Routing entropy per task.** `H(g_t) = -Σ_e g_{t,e} log g_{t,e}`.
  Near-zero entropy means one expert owns the task; near-max
  entropy means the gate is uniform and the experts might as well
  be a single MLP. Both extremes are smell tests.
- **Expert utilisation across tasks.** The marginal probability
  `Σ_t p(t) · ⟨g_{t,e}⟩` for each expert. A dead expert (near-zero
  utilisation) indicates capacity waste; one expert owning every
  task indicates the gates collapsed.
- **Co-training diff.** Per task, the metric delta between the
  single-task ceiling and the multi-task model. A negative delta
  on any task is the seesaw effect PLE was designed to prevent.

### 2.7 The three choices worth defending

1. **Number of experts.** 4 for small datasets, 8 for Criteo-scale.
   Beyond ~8 experts, most gates collapse to a few experts and
   the extras are dead capacity. Start at 4, scale up only if
   utilisation is uniform.
2. **Loss weights (`w_k`).** The CTR task's loss is usually
   dominant by scale (BCE on 0.01 base rates has large per-example
   gradient variance). Reference defaults: `w_ctr = 1.0`,
   `w_dwell = 0.3` or `w_conversion = 0.5`. Learners who use
   GradNorm or uncertainty weighting (Kendall et al., 2018) should
   state it; those methods *are* the published multi-task
   weighting literature.
3. **PLE depth.** 2 CGC layers is the paper's reference. Deeper
   PLE (3+ layers) helps on datasets with strong task divergence
   but costs serving latency. Measure both.

## 3. Validation steps

1. **Gate shape.** `gates["ctr"].shape == (batch_size, n_experts)`
   and `gates["ctr"].sum(-1).allclose(1.0)`. A gate that doesn't
   sum to 1 is not a softmax gate.
2. **Per-task gates are distinct.** Assert that `gates["ctr"] !=
   gates["dwell"]` on a batch; if the two tasks always share the
   same gate values, the gating network has collapsed.
3. **Single-task ceiling exists.** The repo contains per-task
   single-task runs. Without them, there is no way to measure
   seesaw.
4. **Seesaw diagnostic.** A plot (per task, delta vs single-task
   ceiling). Negative deltas are flagged.
5. **Routing entropy logged.** Per task, per epoch. Trend down to
   a healthy middle value (`~log(2)` to `~log(n_experts) - 0.5`
   for `n_experts = 4`).
6. **Expert utilisation across tasks.** Per expert, bar chart.
   Dead experts are flagged.
7. **Reproducibility.** Seeds set, backbone initialisation is
   identical across the three heads (run the shared-bottom,
   MMoE, and PLE heads from the same backbone checkpoint, or
   assert the backbone weights are identical at step 0).
8. **No metric aggregation that hides the per-task number.**
   "Average AUC across tasks" is a useful summary but should
   never replace the per-task panel; a 0.01 drop on CTR hidden
   under a 0.02 gain on dwell is exactly the seesaw.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Shared backbone + three heads (shared-bottom, MMoE, PLE) | Only one head | Two of three | All three; identical backbone init |
| MMoE: experts + per-task softmax gates | Shared gate | Per-task gate, wrong activation | Per-task softmax gate; shape test in a unit test |
| PLE: task-specific + shared experts; ≥ 1 CGC layer | Collapsed to MMoE | PLE but only one expert type | Both expert types; stacked CGC |
| Single-task ceilings reported | Not reported | Only one task | All tasks; seesaw delta explicit |
| Metric panel: per-task loss + task-appropriate metric | One metric aggregated | Per-task loss only | Per-task loss + AUC/Pearson, mean ± std over 3 seeds |
| Routing entropy per task | Not logged | Logged, not interpreted | Logged, interpreted (healthy / collapsed) |
| Expert utilisation across tasks | Not measured | Measured | Measured, dead experts flagged |
| Design rationale on 3 non-obvious choices | None | One obvious choice | Expert count, loss weights, PLE depth all defended |
| Reproducibility | Seed unset | Seed set | Seed + backbone-identical assertion + artifact dump |

A reference-quality submission scores **≥ 14/18** with no zero rows.

## 5. Common mistakes

- **Sharing a single gate across tasks (OMoE).** The whole point of
  MMoE is per-task gating. Without it, every task sees the same
  expert mix and the architecture degenerates.
- **Adding experts without checking utilisation.** `n_experts = 16`
  sounds more expressive than 4; in practice gates collapse and
  12 experts are dead. Measure first, scale second.
- **Comparing PLE to shared-bottom on only one task.** The seesaw
  is a cross-task effect. If dwell improves and CTR silently
  regresses, reporting only dwell is dishonest. Always report
  both.
- **Loss weights left at `1.0` across all tasks.** The CTR loss
  with click rate near 1 % has a very different gradient scale
  than an MSE on dwell seconds. Without weights, the dominant
  task's gradient drowns out the others' learning. Either tune
  weights or adopt GradNorm / uncertainty weighting explicitly.
- **Softmax over experts applied to a scaled input.** `gate(h)`
  should be a plain linear layer; scaling the input to the softmax
  (like temperature) is a tuning choice that should be stated,
  not applied silently.
- **Using the same single backbone checkpoint and re-initialising
  for each head.** For a fair comparison the backbone's initial
  weights should be identical across the three heads. The simplest
  implementation builds the backbone once and swaps heads;
  alternatively seed the backbone separately.
- **Confusing "shared bottom" with "no backbone".** Shared bottom
  means one tower after the shared backbone (vs per-task towers);
  it still has embeddings. "No backbone" is a different, usually
  worse, baseline.
- **Not reporting PLE depth, expert count, or gate activation.**
  These are the three things a reader needs to reproduce; if any
  is missing, the result does not reproduce.

## 6. References

- **MMoE** — Ma, J. et al., "Modeling Task Relationships in
  Multi-task Learning with Multi-gate Mixture-of-Experts", KDD
  2018. <https://research.google/pubs/modeling-task-relationships-in-multi-task-learning-with-multi-gate-mixture-of-experts/>
- **PLE** — Tang, H. et al., "Progressive Layered Extraction
  (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized
  Recommendations", RecSys 2020 (Best Paper).
  <https://dl.acm.org/doi/10.1145/3383313.3412236>
- **Kendall et al.** — "Multi-Task Learning Using Uncertainty to
  Weigh Losses for Scene Geometry and Semantics", CVPR 2018; one
  of the standard loss-weighting references.
  <https://arxiv.org/abs/1705.07115>
- **GradNorm** — Chen, Z. et al., "GradNorm: Gradient
  Normalization for Adaptive Loss Balancing in Deep Multitask
  Networks", ICML 2018.
  <https://arxiv.org/abs/1711.02257>
- **Caruana, R. "Multitask Learning"** — the original multi-task
  learning framing. <https://link.springer.com/article/10.1023/A:1007379606734>
- **Original MoE** — Shazeer, N. et al., "Outrageously Large
  Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer",
  ICLR 2017; the gating-network precursor.
  <https://arxiv.org/abs/1701.06538>
- **OWASP Machine Learning Security Top 10** — ML02 (Data
  Poisoning) applies to any feedback-loop-trained multi-task
  model; the attack surface grows with each co-trained task.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — "Poison Training Data" technique; particularly
  relevant for tasks like share / like that are low-rate and easy
  to flood. <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework** — the Measure function
  frames the per-task metric panel; the Govern function frames
  the per-task-loss-weight decision (whose task gets dropped
  first when the serving cost cap tightens).
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-105 [exercise-01 — DLRM](../exercise-01-dlrm-training-on-criteo-with-torchrec/SOLUTION.md) and [exercise-02 — DCN/DeepFM/xDeepFM](../exercise-02-dcn-v2-vs-deepfm-vs-xdeepfm-ablation/SOLUTION.md) — the single-task baselines this exercise builds on.
- Mod-105 [exercise-05 — ESMM](../exercise-05-esmm-ctr-plus-cvr-joint-model/SOLUTION.md) — a *structural* multi-task approach for CTR+CVR where the task relationship is modelled directly, complementing MMoE/PLE's gated approach.
