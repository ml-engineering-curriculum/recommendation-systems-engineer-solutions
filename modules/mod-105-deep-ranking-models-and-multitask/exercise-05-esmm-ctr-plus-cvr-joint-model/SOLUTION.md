# exercise-05 — ESMM CTR + CVR Joint Model — Reference Solution

## 1. Solution overview

CVR (conversion rate) prediction has a structural data problem:
**conversions are only observed on impressions that were clicked.**
Training a naïve `P(conversion | impression, clicked)` model on
the clicked subset is a textbook example of **sample selection
bias** — the training distribution is not the inference
distribution, and the resulting CVR predictions are systematically
wrong on unclicked impressions (which is the overwhelming majority
of traffic).

**ESMM** (Ma et al., SIGIR 2018) is the canonical fix. The insight:
decompose the end-to-end objective:

```
P(click AND conversion | impression)
    = P(click | impression)          ← pCTR, observed on all impressions
      · P(conversion | click, impression) ← pCVR, observed on clicked only
```

ESMM trains a single network with:

- A **shared embedding + bottom MLP backbone** over user/item/context.
- Two towers: a **CTR tower** producing `p_ctr`, and a **CVR tower**
  producing `p_cvr`. Both towers share the backbone.
- The CVR tower's loss is **not computed directly**; instead the
  model computes `p_ctcvr = p_ctr · p_cvr` and the loss is
  `BCE(y_ctcvr, p_ctcvr) + BCE(y_ctr, p_ctr)`, both over the **full
  impression log**.

The CVR tower learns through the chain `p_ctcvr = p_ctr · p_cvr`,
so it is supervised by `y_ctcvr` *on every impression*. The sample
selection bias is gone because CVR is never conditioned on the
clicked subset at training time.

A reference-quality submission produces:

1. An `ESMM` module with a `SharedBackbone`, two task towers, and
   explicit `p_ctr`, `p_cvr`, `p_ctcvr` outputs.
2. A dataset pipeline that labels **every impression** with both
   `y_ctr ∈ {0,1}` and `y_ctcvr ∈ {0,1}` (and keeps `y_cvr` only
   for post-hoc analysis).
3. A training loop that computes the joint loss over the full
   impression log.
4. An evaluation that reports **CTR AUC, CTCVR AUC, and *inferred*
   CVR AUC on the clicked subset**. Compared against two baselines:
   (a) naive-CVR (train on clicked-only), (b) shared-bottom MTL
   (CTR and CVR heads independent).
5. A short analysis showing that ESMM's CVR predictions on the
   unclicked tail are not just random — the baseline's are (or
   nearly so).

## 2. Implementation

### 2.1 Pipeline shape

```
   impression log (all impressions, not just clicks)
          │
          ▼
   ┌─────────────────────────────┐
   │  user, item, context feats  │
   │    → SharedBackbone         │
   │       → h ∈ ℝ^H              │
   └────────┬────────────┬───────┘
            │            │
            ▼            ▼
      ctr_tower(h)   cvr_tower(h)
            │            │
            ▼            ▼
      logit_ctr      logit_cvr
            │            │
            │            │
            ▼            ▼
     σ → p_ctr      σ → p_cvr
            │            │
            └───── × ────┘
                   │
                   ▼
              p_ctcvr
                   │
                   │       loss = BCE(y_ctr, p_ctr)
                   │              + BCE(y_ctcvr, p_ctcvr)
                   ▼
            backprop over the full log
```

### 2.2 Dataset contract

Every impression has:

```
impression_id     string / int64
user_features     ...
item_features     ...
context_features  ...
y_ctr             int8 ∈ {0, 1}  — did user click?
y_ctcvr           int8 ∈ {0, 1}  — did user click AND convert?
```

Deriving labels:

- `y_ctr = 1` iff the impression was clicked.
- `y_ctcvr = 1` iff the impression was clicked *and* the click
  led to a conversion inside the attribution window. An
  unclicked impression has `y_ctcvr = 0` by construction.
- `y_cvr` (the conditional label) is `y_ctcvr / y_ctr` where
  defined; **it is not used at training time.** Keep it only for
  per-slice analysis on the clicked subset.

The attribution window matters. Public datasets (Ali-CCP, Alibaba
AliExpress) ship fixed windows (e.g., 7 days); state yours.

### 2.3 Model

```python
# esmm.py
import torch
import torch.nn as nn

class Tower(nn.Sequential):
    def __init__(self, in_dim: int, hidden=(256, 128, 64)):
        dims = [in_dim, *hidden, 1]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        super().__init__(*layers)


class ESMM(nn.Module):
    def __init__(self, backbone: nn.Module, backbone_out_dim: int):
        super().__init__()
        self.backbone = backbone
        self.ctr_tower = Tower(backbone_out_dim)
        self.cvr_tower = Tower(backbone_out_dim)

    def forward(self, dense, sparse) -> dict[str, torch.Tensor]:
        h = self.backbone(dense, sparse)                 # [B, H]
        logit_ctr = self.ctr_tower(h).squeeze(-1)        # [B]
        logit_cvr = self.cvr_tower(h).squeeze(-1)        # [B]
        p_ctr = torch.sigmoid(logit_ctr)
        p_cvr = torch.sigmoid(logit_cvr)
        p_ctcvr = p_ctr * p_cvr
        return {
            "logit_ctr": logit_ctr,
            "p_ctr": p_ctr,
            "p_cvr": p_cvr,
            "p_ctcvr": p_ctcvr,
        }
```

Two properties the review will check:

- **The CVR tower's loss is computed via `p_ctcvr`, not `p_cvr`
  directly.** This is the whole point of ESMM; if the code has
  `BCE(y_cvr_on_clicks, p_cvr)`, it is a shared-bottom MTL model,
  not ESMM.
- **Sigmoid applied once per branch, not twice.** `p_ctcvr =
  sigmoid(logit_ctr) * sigmoid(logit_cvr)`, not
  `sigmoid(logit_ctr + logit_cvr)` (that's a different
  decomposition entirely) and not
  `sigmoid(sigmoid(logit_ctr) + sigmoid(logit_cvr))` (double-
  sigmoid, a common bug).

### 2.4 Training loop

```python
# train.py
import torch
import torch.nn.functional as F

def train_step(model, batch, opt, w_ctr: float = 1.0, w_ctcvr: float = 1.0):
    out = model(batch["dense"], batch["sparse"])
    loss_ctr   = F.binary_cross_entropy(out["p_ctr"],   batch["y_ctr"].float())
    loss_ctcvr = F.binary_cross_entropy(out["p_ctcvr"], batch["y_ctcvr"].float())
    loss = w_ctr * loss_ctr + w_ctcvr * loss_ctcvr
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return loss.item(), {"ctr": loss_ctr.item(), "ctcvr": loss_ctcvr.item()}
```

A few subtle points:

- **BCE on probabilities, not logits.** `p_ctcvr` is already a
  probability (product of two sigmoids); use `binary_cross_entropy`
  (unlogit) with `eps` clamping, or write the stable form by hand
  (`-y log p - (1-y) log (1-p)` with `p` clamped to `[1e-7, 1-1e-7]`).
  Using `binary_cross_entropy_with_logits` on `log(p_ctcvr)` is
  wrong — it expects a logit, not a log-probability.
- **No conditioning on clicks in the loss.** Both losses are
  computed over the full batch. If the batch is filtered to
  `y_ctr = 1`, the model is back to the biased baseline.
- **Loss weighting.** Equal weights (`w_ctr = w_ctcvr = 1.0`) is a
  reasonable starting point. The CTCVR task has lower positive
  rate than CTR, so the gradient magnitude is smaller — some
  implementations upweight CTCVR to match. State the choice.

### 2.5 Baselines to compare against

1. **Naive CVR.** Train a model on *clicked impressions only* with
   `y_cvr` as the label. This is the baseline ESMM beats on
   unclicked impressions — its CVR predictions are not
   meaningfully different from random on the full population.
2. **Shared-bottom MTL (CTR + CVR).** Shared backbone, two
   independent towers, CVR tower trained on clicked subset with
   its own BCE loss. Better than naive CVR because it shares
   representations; still biased because CVR training data is the
   clicked subset.
3. **ESMM**.

All three share the backbone architecture, optimiser, batch size,
and schedule. Three seeds each.

### 2.6 Metric panel

Report, per model, per seed:

| Metric | Why it is on the panel |
|---|---|
| CTR AUC (all impressions) | Rank quality of pCTR; sanity check that the shared backbone is learning |
| CTCVR AUC (all impressions) | The composite ranking objective; what the serving stack actually uses |
| CVR AUC (clicked subset) | How well pCVR ranks conversions *given a click* — ESMM's hard case |
| CVR AUC (full impressions, ESMM only) | Validates that ESMM's pCVR is meaningful on unclicked impressions (the baseline can't produce one) |
| pCVR calibration on unclicked tail | Mean pCVR on a random unclicked slice; should match the underlying rate, not be near zero |

The unclicked-tail calibration check is the headline evidence for
ESMM: the baseline's unclicked-tail pCVR is uncalibrated (it never
saw that distribution); ESMM's is reasonable.

### 2.7 The three choices worth defending

1. **Attribution window.** The CTCVR label depends on the
   attribution window. 7 days is the Ali-CCP default; your surface
   may be shorter. A window that is too short under-counts
   genuine conversions; too long inflates variance. State yours.
2. **Backbone sharing depth.** ESMM shares the backbone entirely,
   towers diverge at `h`. If the backbone is shallow (just
   embeddings), the towers absorb most model capacity; if deep,
   the towers are essentially linear. The paper uses 3 shared
   layers then 3 tower layers; a reasonable choice in 2026 is to
   match that.
3. **Loss weighting.** `w_ctr = w_ctcvr = 1.0` is the paper's
   default. Learners who adopt per-task normalisation (e.g.,
   dividing by the positive rate) should state it; those methods
   *are* an active research direction (see multi-task loss
   balancing work).

## 3. Validation steps

1. **Loss is computed over the full impression log.** Grep the
   training loop: there should be no `where(y_ctr == 1)` filter
   before the loss. If the code filters to clicks, ESMM's advantage
   is gone.
2. **`p_ctcvr = p_ctr · p_cvr` is the only path by which the CVR
   tower is supervised.** Assert that `loss` does not reference a
   direct `BCE(p_cvr, y_cvr)` term anywhere.
3. **Baselines exist.** The repo trains naive-CVR and shared-bottom
   MTL on the same data. Without them, the ESMM claim is untested.
4. **Metric panel is complete.** CTR AUC, CTCVR AUC, CVR AUC on the
   clicked subset. The unclicked-tail pCVR calibration check is
   present.
5. **Attribution window is logged.** The run artifact states the
   window; a different window at eval time silently shifts labels.
6. **Numerical stability.** Spot-check that `log(p_ctcvr)` isn't
   `-inf` on a batch of positives with small `p_ctr`. Either use
   stable BCE or clamp.
7. **Reproducibility.** Seeds set, backbone identical across
   baselines, loss weights logged.
8. **No label leakage across the attribution window boundary.** For
   a time-based split, the training set must not include
   conversions from the *future* that would have been attributed
   to past impressions. Point-in-time correctness applies (mod-103
   exercise-04).

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| ESMM: shared backbone + two towers + `p_ctcvr = p_ctr · p_cvr` | Any of the three missing | Missing but close | All present; unit-tested |
| Loss computed over full impression log | Loss filters to clicked | Code claims full but filter upstream | Assertion + logged impression count |
| Baseline 1: naive CVR (trained on clicked) | Missing | Mentioned, not run | Fully trained and compared |
| Baseline 2: shared-bottom MTL | Missing | Partial (missing loss weighting) | Fully trained and compared |
| Attribution window stated and logged | Not stated | Stated in README only | Logged with every run artifact |
| CTR AUC + CTCVR AUC + CVR AUC (clicked) | Only one metric | Two of three | All three; mean ± std over 3 seeds |
| Unclicked-tail pCVR calibration check | Not performed | Numbers reported, no interpretation | Reported + interpreted; ESMM beats baseline here |
| Numerical stability of `BCE(y, p_ctcvr)` | Un-clamped `log(p_ctcvr)` | Clamped only | Stable form (manual or clamped `binary_cross_entropy`) with test |
| Reproducibility | Seeds unset | Seeds set only | Seeds + attribution window + loss weights + backbone identical across baselines |

A reference-quality submission scores **≥ 14/18** with no zero rows.

## 5. Common mistakes

- **Training `p_cvr` directly on `y_cvr` over the clicked subset.**
  This is the baseline ESMM is designed to beat, not ESMM. The
  CVR tower in ESMM is only supervised through `p_ctcvr`.
- **Using `binary_cross_entropy_with_logits` on `p_ctcvr`.** That
  function expects a logit (pre-sigmoid), not a probability.
  `p_ctcvr` is already a probability. Use `binary_cross_entropy`
  with clamping, or write the stable form.
- **Over-counting conversions.** If a user converts twice within
  the attribution window after a single click, is `y_ctcvr` still
  0/1? Pick a policy (impression-level binary label is the ESMM
  convention) and state it; otherwise the CTCVR AUC is not
  comparable across runs.
- **Reporting CVR AUC on the full impression log for the baseline.**
  The naive CVR baseline was never trained on unclicked
  impressions; its pCVR there is near-constant and the AUC is
  degenerate. Either exclude the baseline from the full-log CVR
  AUC or report both AUCs and name the trick.
- **Random split instead of time-based.** The attribution window
  demands a time-based split. A random split means an impression's
  future conversion could appear in the training set for a
  different impression's label.
- **Separate backbones for the two towers.** That is a shared-
  bottom *name only*; the whole point of ESMM is a shared
  representation. State explicitly that the backbone is shared.
- **Not reporting pCVR on the unclicked tail.** This is the one
  number that visually demonstrates the sample selection bias
  fix. Without it, "ESMM is better" is unsubstantiated.
- **Letting `p_ctcvr` floor at 0 during training.** Even a
  single `log(0)` in a batch kills the gradient for the whole
  batch under `BCEWithLogitsLoss`-like numerics. Clamp or use
  stable form.

## 6. References

- **ESMM** — Ma, X. et al., "Entire Space Multi-Task Model: An
  Effective Approach for Estimating Post-Click Conversion Rate",
  SIGIR 2018. <https://arxiv.org/abs/1804.07931>
- **Ali-CCP dataset** — the Alibaba Click-and-Conversion
  Prediction benchmark introduced with ESMM.
  <https://tianchi.aliyun.com/dataset/408>
- **Heckman, J.** — "Sample Selection Bias as a Specification
  Error", Econometrica 1979; the foundational reference for
  the statistical problem ESMM addresses.
  <https://www.jstor.org/stable/1912352>
- **Zadrozny, B.** — "Learning and Evaluating Classifiers under
  Sample Selection Bias", ICML 2004; an older ML framing of the
  same bias. <https://dl.acm.org/doi/10.1145/1015330.1015425>
- **ESM2 and extensions** — Wen, H. et al., 2020; a follow-up
  that extends ESMM with auxiliary prediction tasks.
  <https://arxiv.org/abs/1910.07099>
- **OWASP Machine Learning Security Top 10** — ML02 (Data
  Poisoning) applies to the conversion signal; adversarial
  conversions from compromised accounts are harder to detect
  than clicks and more valuable to shift.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — "Poison Training Data" technique; conversion
  signal is a common downstream target for inventory attacks.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework** — the Measure function
  frames the CTR / CTCVR / tail-calibration metric panel; the
  Govern function frames the attribution-window decision.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-103 [exercise-04 — Feast with Point-in-Time Correctness](../../mod-103-features-feature-stores-and-parity/exercise-04-feast-feature-store-end-to-end-with-point-in-time-correctness/SOLUTION.md) — the PITR contract this exercise's time-based split relies on.
- Mod-105 [exercise-04 — MMoE / PLE](../exercise-04-mmoe-and-ple-multitask-ranking/SOLUTION.md) — the *gating-based* multi-task approach; ESMM is the *structural* complement.
