# exercise-02 — HSTU Architectural Read and Scaling Notes — Reference Solution

## 1. Solution overview

This is a **design / architectural-read** exercise, not a
reproduction. The learner reads **"Actions Speak Louder than
Words: Trillion-Parameter Sequential Transducers for Generative
Recommendations"** (Zhai, Liao, Liu, Wang, Li, Chang, Liu,
Keshavan, Mahmud, Kavukcuoglu, Shi, Bach, Sudderth, Yesilkagit,
Karande, Ramakrishnan, Krishnan, Zhu, Ke, Shao, Liu, Sutton,
Wang, Jin, Chen, Hong, Chi, Zhang; ICML 2024, Meta) and produces
three artefacts:

1. **An architecture summary** that names, in the author's own
   words, the five load-bearing design decisions of HSTU —
   anything shorter than five misses something material.
2. **A scaling writeup** that explains the paper's scaling-law
   result (loss ∝ compute^-α, α matching language-model
   exponents) and what it implies operationally (training-flop
   budget, serving-flop budget, model-family selection).
3. **A scaled-down "playbook"** — not a running HSTU replica,
   but a sized-down block design in PyTorch that compiles,
   runs on a laptop, and reproduces HSTU's shape (point-wise
   gating, no softmax, linearised time-mixing).

A reference-quality submission is a **written design document
with code excerpts** that would let a reader implement a scaled-
down HSTU block without having to reread the paper. If the
submission is a notebook that loads checkpoints and fine-tunes,
it has over-shot the exercise — reproducing a trillion-parameter
model is not asked for and is not feasible on commodity hardware.

HSTU's two theses — and any summary must state both:

- **Sequence length and scale are the signal.** The paper
  shows that a single generative model trained on the
  full action stream (impressions, clicks, purchases,
  dwells, add-to-carts; each tokenised with its context)
  dominates the task-specific stack it replaces at Meta.
- **Standard Transformer blocks do not scale to this domain.**
  Softmax attention is O(N²) in sequence length and
  numerically unfriendly to the catalogue-size vocabularies
  recsys has (billions of items). HSTU redesigns the block
  — not just hyperparameters — to make trillion-parameter
  recsys training feasible.

Related solutions:

- [exercise-01 — TIGER](../exercise-01-tiger-generative-retrieval-reproduction-small-scale/SOLUTION.md)
  is the small-scale predecessor to HSTU: both treat recsys as a
  generative decoder, but TIGER uses standard T5 attention and
  RQ-VAE semantic IDs; HSTU redesigns the attention primitive.
- [mod-106 exercise-05 — PinnerFormer-style long sequences](../../mod-106-sequential-and-session-recsys/exercise-05-pinnerformer-style-long-sequence-at-scale-walkthrough/SOLUTION.md)
  is the Pinterest-side counterpart — long-sequence modelling at
  production scale, using a different set of compromises.
- [mod-111 exercise-* — serving and continuous training](../../mod-111-serving-mlops-and-continuous-training/README.md)
  is where the serving-side consequences of HSTU-class models
  (billion-row prompt tables, per-user sequence caches) are
  discussed.

## 2. Worked architectural read

### 2.1 The five load-bearing design decisions

A valid summary names and defends each. Order is approximately
cost-impact descending.

**1. Sequence formulation: actions, not just items.** HSTU treats
the user's trajectory as a sequence of **(action-type, item,
context)** tokens. A "click on item X in slot 3 of surface Y at
time T" is ONE token, not three parallel features. This is where
the paper's title — "Actions Speak Louder than Words" — lands:
item IDs alone are a projection; the full action stream is the
signal. Implication: the sequence length grows with surface
coverage, not just catalogue size — and sequence lengths of 10k+
per user are routine, which is what forces the next decision.

**2. Pointwise gating in place of softmax attention.** A standard
Transformer block computes `softmax(QK^T / sqrt(d)) V`. HSTU's
"HSTU block" instead applies `silu(U ⊙ V')` — **element-wise**
multiplication (⊙) between two projected streams after a SiLU
non-linearity. No softmax, no `QK^T`, no O(N²) memory at the
attention step. The design is in the spirit of **gated linear
units** (Dauphin, Fan, Auli, Grangier, 2017, *Language Modeling
with Gated Convolutional Networks*) and the **gated attention
unit (GAU)** of Hua, Dai, Liu, Le, 2022, *Transformer Quality in
Linear Time*. The paper reports that at trillion-parameter scale
the pointwise formulation is both a quality win and an efficiency
win.

**3. Linear-complexity time-mixing.** The pointwise block is
composed with a **linear time-mixing** operator (closer in spirit
to the state-space models of Gu, Goel, Ré, 2022, *S4*, or to
Katharopoulos, Vyas, Pappas, Fleuret, 2020, *Transformers are
RNNs: Fast Autoregressive Transformers with Linear Attention*).
Per the paper's cost tables, HSTU is `~O(N)` or `~O(N log N)`
per-sequence instead of `O(N²)` — the exact flop count depends on
exact block choices; the submission should NOT quote a number
without citing a paper table.

**4. Generative multi-task training with action-conditioned
heads.** HSTU is trained as a single generative decoder, but the
loss sums over **action-typed heads**: predicting next click,
next purchase, next add-to-cart are separate per-type decoders
over the shared trunk. This is the natural multi-task formulation
when the tokens themselves are typed — contrast with MMoE /
PLE-style multi-task ranking (mod-105 exercise-04), which shares
a bottom tower and splits at the heads.

**5. Trillion-parameter training stack.** The paper reports the
largest HSTU at 1.5T parameters. That is not a modelling choice,
it is an infrastructure choice — mixed-precision, tensor /
sequence parallelism, and the usual bag of large-model tricks
documented in Narayanan et al. (*Efficient Large-Scale Language
Model Training on GPU Clusters Using Megatron-LM*, SC 2021). The
submission does not need to reimplement this — it needs to state
that HSTU is in the class of models whose feasibility is
infrastructure-bound, not idea-bound.

### 2.2 Implementation: a block definition in PyTorch (laptop scale)

The exact numbers below are **scaled-down** — they are not the
paper's config. They produce a block that trains on a laptop,
exhibits HSTU's shape, and is the smallest thing the submission
can run end-to-end.

```python
# hstu_block.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearTimeMixer(nn.Module):
    """Causal linear 'attention' as a prefix-sum over featurised
    keys/values. See Katharopoulos et al. 2020 for the derivation
    and numerical caveats; HSTU's exact mixer differs — the paper
    is the authoritative description. This is a readable stand-in
    that preserves linear complexity in the sequence dim."""

    def __init__(self, d: int):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)

    def feature_map(self, x):
        # ELU + 1 keeps values positive so partial sums are
        # well-behaved; several linear-attention variants use
        # this trick (Katharopoulos et al.).
        return F.elu(x) + 1.0

    def forward(self, x):
        # x: [B, T, d]
        Q = self.feature_map(self.q_proj(x))
        K = self.feature_map(self.k_proj(x))
        V = self.v_proj(x)
        KV = torch.cumsum(torch.einsum("btd,bte->btde", K, V), dim=1)
        Z = torch.cumsum(K, dim=1)
        num = torch.einsum("btd,btde->bte", Q, KV)
        den = torch.einsum("btd,btd->bt", Q, Z).unsqueeze(-1).clamp_min(1e-6)
        return num / den


class HSTUBlock(nn.Module):
    """A deliberately small, readable HSTU-shaped block.

    The pointwise-gating thesis — silu(U) ⊙ V — is preserved.
    The paper's exact two-branch projection + linear mixer differs
    and should be cross-referenced against §3 of Zhai et al. 2024.
    """

    def __init__(self, d: int = 128, d_ff: int = 256):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        # Two projections — the "U" and "V'" streams.
        self.u_proj = nn.Linear(d, d_ff)
        self.v_proj = nn.Linear(d, d_ff)
        self.mix = LinearTimeMixer(d_ff)
        self.out_proj = nn.Linear(d_ff, d)

    def forward(self, x):
        y = self.ln(x)
        u = self.u_proj(y)
        v = self.v_proj(y)
        v = self.mix(v)                     # linear time mix on V stream
        gated = F.silu(u) * v               # <-- pointwise gating
        return x + self.out_proj(gated)     # residual

    def extra_flop_estimate(self, B: int, T: int, d: int, d_ff: int) -> int:
        """Rough FLOP count per block per step, for a scaling
        writeup. Linear in T — contrast softmax attention's T^2."""
        linear_proj = 3 * 2 * B * T * d * d_ff      # u_proj + v_proj + out_proj
        mixer       = 6 * B * T * d_ff * d_ff       # cumsum einsums, approx
        return linear_proj + mixer
```

Two notes on what this is and is not:

- **This is a shape fit, not a reproduction.** The block exposes
  the two decisions a reviewer most wants to see: (a) pointwise
  gating (`silu(U) * V`), (b) linear-complexity time mixing. The
  real paper's block differs in the projection structure and in
  the exact normalisation; the reviewer should read Zhai et al.
  2024 §3 before reimplementing for production.
- **No softmax, no `QK^T`.** A learner who inserts softmax
  anywhere here has reproduced a Gated-Attention-Unit-flavoured
  Transformer, not HSTU's linear-complexity design.

### 2.3 Scaling summary

HSTU reports a **power-law scaling result**: the eval loss follows
`L = a * C^(-α) + L_∞` as compute `C` grows over several orders
of magnitude. This mirrors the language-model scaling-law
findings of Kaplan et al. (*Scaling Laws for Neural Language
Models*, 2020) and Hoffmann et al. (*Training Compute-Optimal
Large Language Models* — "Chinchilla", NeurIPS 2022).

A valid scaling writeup must cover:

**1. The empirical finding.** HSTU's loss decreases predictably
with compute across the sizes the paper reports. The exponent is
in the same regime as LM scaling — this is a surprise worth
stating, because recsys was widely assumed not to scale this way.

**2. The practical implication.** If the loss curve is a power
law, the cost-optimal model size is the one on the loss / cost
Pareto frontier at your current compute budget. Chinchilla-style
analysis applies: for compute budget `C`, pick model size `N*`
and data budget `D*` on the frontier; do not pick `N` at random
and under-train.

**3. The regime where it stops.** The paper does not claim the
power law extends forever. A production team's planning horizon
is 1–2 orders of magnitude of compute from "today"; extrapolating
further is speculation.

**4. The serving-side cost.** Training-compute scaling says
nothing about serving. HSTU-class models are heavy per-request;
the serving writeup for mod-111 covers the usual compromises
(distillation to a smaller model, early-exit, offline candidate
pre-scoring). A submission that quotes the training scaling law
as a serving cost model has conflated the two.

**5. The data boundary.** HSTU's trillion-parameter run is
trained on a proprietary dataset of user actions. A reproduction
on public data (e.g., ContentWise Impressions, KuaiRec, MIND) is
compute-bound to orders of magnitude smaller models. State the
data regime explicitly — public-data HSTU numbers are not
directly comparable to the paper.

### 2.4 Operational playbook (what to do with the paper)

A submission should include a one-page playbook. Suggested
contents, mapping the paper to the mod-111 production pattern:

| Decision | HSTU paper's answer | Your project's analogue |
|---|---|---|
| What is a token? | Typed user action with context | Decide: impressions in + explicit feedback out? interactions in + any logged event out? |
| Sequence length per user | > 10k at trillion-parameter scale | Measure 95th percentile user-history length; budget serving memory |
| Attention primitive | Pointwise gated + linear time-mix | Prototype with 2-layer HSTU-shaped block vs standard Transformer at matched compute |
| Loss | Multi-head generative over action types | Enumerate action types; verify the training set covers rare ones |
| Training infra | Tensor + sequence parallel, mixed precision | Measure GPU-hour per 1B params for your 32-GPU box, project cost |
| Serving infra | Distilled student / per-user state cache | Specify distillation target; measure p99 of state cache lookup |

The submission does not need to answer every column — it needs to
know which columns are open questions for its own project.

## 3. Validation steps

This is a design exercise; validation is on the writeup and
sized-down code, not on a Recall@K number.

1. **Block fidelity.** Peer-review the `HSTUBlock` definition
   against Zhai et al. 2024 §3. The three must-haves: (a) no
   softmax, (b) pointwise gating of two streams, (c) at least
   one sub-operator with sequence-complexity better than O(N²).
   A reviewer who cannot locate all three in the submission's
   code should mark it insufficient.
2. **Shape sanity.** Run `HSTUBlock(d=128, d_ff=256)` on a
   `[B=8, T=512, d=128]` tensor. Output is `[8, 512, 128]`,
   no NaNs, no OOM on a laptop GPU (< 2 GiB peak).
3. **FLOP accounting.** The submission includes a written FLOP
   estimate as a function of `T` and shows it is `o(T^2)` (i.e.,
   the T² term is absent). A naive learner who re-adds
   `softmax(QK^T)` as a "safety net" ends up at `O(T^2)` and the
   whole scaling thesis falls over — audit for this.
4. **Scaling writeup covers all five sections.** Empirical
   finding, practical implication, regime-of-validity, serving
   cost separate from training cost, and public-data caveat.
   Missing any one is a partial submission.
5. **Multi-task head sketch.** The writeup shows how the single
   trunk emits per-action-type heads, and distinguishes this
   from MMoE / PLE (mod-105 exercise-04). A learner who confuses
   the two should rework the section.
6. **No hallucinated metrics.** The submission does not quote
   absolute HR / NDCG / AUC numbers for HSTU unless citing the
   paper's table. Any public-data number is from the learner's
   own re-run of a sized-down model on public data — and is
   labelled as such.
7. **No hallucinated architecture details.** The paper is the
   source of truth. If the submission describes a design choice
   the paper does not make, it is flagged as a research-pending
   claim in an HTML comment and does not block-auto-merge.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Names the five load-bearing design decisions | Names 1–2 | Names 3–4, miscategorises one | Five decisions, each with the citation that motivates it |
| Pointwise gating explained and coded | Says "it's not softmax" | Code has `silu(U) * V` but no justification | `silu(U) * V` with GLU / GAU citation and numerical justification |
| Linear time mixing explained and coded | Talks about complexity but code is O(T²) | Linear mixer coded, no complexity table | Linear mixer coded + per-block FLOP table + public-data caveat |
| Action-conditioned multi-task formulation | "It's multi-task" | Mentions multiple heads, not typed | Typed action tokens + per-type heads + contrast with MMoE |
| Scaling result discussed correctly | Quotes Chinchilla without HSTU specifics | Covers power law, not regime / data boundary | All five sections of 2.3, with LM-scaling cross-references |
| Scaled-down block runs on a laptop | Doesn't run | Runs but memory grows O(T²) | Runs, peak < 2 GiB at T=512, no NaNs across 100 steps |
| Serving-cost discussion separate from training | Not covered | Mentioned but conflated with training flops | Distinct section; distillation / serving state budgeted |
| Public-data caveat on numbers | Quotes paper numbers as reproducible | Caveats numbers but reports public-data numbers | Labels every number as "paper table X" or "my sized-down run" |
| Operational playbook / table of decisions | Missing | Partial | Six-row table with the learner's own project's answers |
| No invented facts / all claims cited | Several unsupported claims | One or two | Every architectural claim traces to Zhai et al. 2024 or a cited precursor |

A reference-quality submission scores **≥ 14/20** with no zero
rows.

## 5. Common mistakes

- **"HSTU is just a Transformer with more parameters."** This
  misses the attention-primitive redesign. The scaling result
  depends on getting off the O(N²) cost curve — more parameters
  with softmax attention would not reach the paper's compute
  regime on reasonable infra.
- **Treating training-compute scaling as serving-compute
  scaling.** A model that is cost-optimal to train is almost
  certainly too heavy to serve at recsys QPS. The paper's
  serving story is distillation / candidate pre-scoring — not
  "serve the trillion-parameter model directly at the request
  path".
- **Reproducing numbers on public data and calling them HSTU
  numbers.** The paper's reported wins come from the proprietary
  action stream. Public datasets (MovieLens, Amazon, MIND,
  KuaiRec) are missing the action-type variety that HSTU
  exploits; a sized-down reproduction on them is instructive but
  not a benchmark result. Label accordingly.
- **Inserting softmax "as a safety net" into the block.** This
  defeats the entire linear-complexity argument. Any residual
  softmax on the sequence axis invalidates the FLOP table.
- **Describing HSTU as an LLM / chat model.** HSTU is a
  generative *recsys transducer*, not a language model. It is
  trained on action tokens, not words. The confusion is natural
  (both are "generative" and "scale") but is a category error
  that will trip up the operational playbook.
- **Confusing HSTU with TIGER.** Both are "generative recsys".
  TIGER (mod-109 exercise-01) is RQ-VAE semantic IDs + standard
  T5 decoder, retrieval-sized. HSTU is linear-complexity trunk +
  action tokens, trillion-parameter ranking-and-retrieval. Do
  not describe TIGER's RQ-VAE mechanism as if it is HSTU's.
- **Over-citing the Chinchilla result.** Chinchilla is a
  language-model result; HSTU is a recsys result. The *shape* of
  the power-law finding is comparable (and worth citing), but
  the exponents and the data / parameter ratios in Chinchilla
  are not transferable to recsys without measurement.
- **Trying to run a trillion-parameter model.** The exercise is
  a read, not a reproduction. A submission that attempts the
  full model and fails has misunderstood the deliverable.
- **No public code / checkpoints assumption.** As of the
  submission's write time, there is no official public HSTU
  checkpoint. A submission that implies a direct `from_pretrained`
  path is unsubstantiated — any such claim should be flagged as
  a research-pending item for later verification of public HSTU
  checkpoint availability.

## 6. References

- **Zhai, J., Liao, L., Liu, X., Wang, Y., Li, R., Chang, X.,
  Liu, S., Keshavan, R., Mahmud, K., Kavukcuoglu, K., Shi, L.,
  Bach, N., Sudderth, E., Yesilkagit, M., Karande, J.,
  Ramakrishnan, R., Krishnan, A., Zhu, M., Ke, Y., Shao, J.,
  Liu, S., Sutton, C., Wang, L., Jin, R., Chen, Y., Hong, L.,
  Chi, E., Zhang, X.** "Actions Speak Louder than Words:
  Trillion-Parameter Sequential Transducers for Generative
  Recommendations." ICML 2024. The HSTU paper.
  <https://arxiv.org/abs/2402.17152>
- **Dauphin, Y. N., Fan, A., Auli, M., Grangier, D.**
  "Language Modeling with Gated Convolutional Networks." ICML
  2017. The GLU design that pointwise-gating descends from.
  <https://arxiv.org/abs/1612.08083>
- **Hua, W., Dai, Z., Liu, H., Le, Q. V.** "Transformer Quality
  in Linear Time." ICML 2022. The "GAU" gated-attention-unit
  that is a close relative of HSTU's block.
  <https://arxiv.org/abs/2202.10447>
- **Katharopoulos, A., Vyas, A., Pappas, N., Fleuret, F.**
  "Transformers are RNNs: Fast Autoregressive Transformers with
  Linear Attention." ICML 2020. The featurised-attention
  derivation underpinning the laptop-scale mixer code above.
  <https://arxiv.org/abs/2006.16236>
- **Gu, A., Goel, K., Ré, C.** "Efficiently Modeling Long
  Sequences with Structured State Spaces." ICLR 2022. The S4
  family — an alternative sub-O(N²) time mixer often cited
  alongside linear-attention when discussing HSTU-class designs.
  <https://arxiv.org/abs/2111.00396>
- **Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B.,
  Chess, B., Child, R., Gray, S., Radford, A., Wu, J., Amodei,
  D.** "Scaling Laws for Neural Language Models." 2020. The LM
  scaling-law finding HSTU's result is deliberately compared
  against. <https://arxiv.org/abs/2001.08361>
- **Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E.,
  Cai, T., Rutherford, E., de Las Casas, D., Hendricks, L. A.,
  Welbl, J., Clark, A., et al.** "Training Compute-Optimal
  Large Language Models." NeurIPS 2022. The Chinchilla analysis
  the scaling writeup must cite but not conflate.
  <https://arxiv.org/abs/2203.15556>
- **Narayanan, D., Shoeybi, M., Casper, J., LeGresley, P.,
  Patwary, M., Korthikanti, V. A., Vainbrand, D., Kashinkunti,
  P., Bernauer, J., Catanzaro, B., Phanishayee, A., Zaharia,
  M.** "Efficient Large-Scale Language Model Training on GPU
  Clusters Using Megatron-LM." SC 2021. The training stack
  HSTU-class models rely on.
  <https://arxiv.org/abs/2104.04473>
- **Ramesh, A., Pavlov, M., Goh, G., Gray, S., Voss, C.,
  Radford, A., Chen, M., Sutskever, I.** "Zero-Shot Text-to-
  Image Generation." ICML 2021. Cited here for the point that
  generative modelling of discrete token streams at scale
  predates HSTU and informs the design.
  <https://arxiv.org/abs/2102.12092>
- **OWASP Machine Learning Security Top 10.** ML02 (Data
  Poisoning) applies with higher blast radius here than in
  smaller models: a poisoned action in the training stream of a
  trillion-parameter model is still visible in the gradient but
  very hard to detect by eyeballing data lineage.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** "Poison Training Data" (AML.T0020), "Model
  Extraction" (AML.T0045) — the serving-side distilled student
  is a model-extraction surface if the student is exposed with
  high-volume read access. <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** Govern (accountable
  ownership of the trillion-parameter training run) and Map
  (impact assessment) functions are the RMF components most
  relevant to a decision to adopt an HSTU-class model — the
  cost and blast radius both scale with parameter count.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-106 [exercise-05 — PinnerFormer long-sequence at scale](../../mod-106-sequential-and-session-recsys/exercise-05-pinnerformer-style-long-sequence-at-scale-walkthrough/SOLUTION.md) —
  a parallel line of work on long user sequences at production
  scale; useful for contrasting design trade-offs.
- Mod-111 [serving-mlops and continuous training](../../mod-111-serving-mlops-and-continuous-training/README.md) —
  where the serving-cost story of HSTU-class models is picked
  up operationally.
