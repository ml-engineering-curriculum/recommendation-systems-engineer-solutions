# exercise-04 — BERT4Rec Bidirectional MLM Pretraining — Reference Solution

## 1. Solution overview

This exercise asks the learner to implement **BERT4Rec** (Sun et al.,
CIKM 2019, *BERT4Rec: Sequential Recommendation with Bidirectional
Encoder Representations from Transformer*) and evaluate it on the
same sequential-recsys benchmarks as SASRec — typically
**MovieLens-1M**, **Amazon Beauty**, or **Steam**. The deliverable
is HR@10 / NDCG@10 (same protocol as [exercise-03](../exercise-03-sasrec-self-attentive-sequential-recsys/SOLUTION.md))
plus a short writeup on the three choices that define BERT4Rec:
the **Cloze (masked-item) objective**, the **bidirectional
self-attention stack**, and the **inference trick** of appending a
`[mask]` token at the end of the sequence to get a next-item score.

BERT4Rec is SASRec with the attention mask removed and the
loss moved from "predict the next item" to "predict the masked
items". The architecture is otherwise nearly identical: item
embedding + positional embedding + N bidirectional Transformer
blocks + output tied to the item embedding. The paper's claim is
that the Cloze task is a strictly richer pretraining objective
than left-to-right prediction because every position can use
future context, and the resulting embedding is better even when
the final downstream evaluation is still next-item prediction.

A reference-quality submission produces:

1. A dataset preparation step that produces per-user item
   sequences with leave-one-out splits (identical to SASRec).
2. A `BERT4Rec` module: item embedding + learned positional
   embedding + N bidirectional self-attention blocks + MLM head
   tied to the input item embedding.
3. A training loop that masks a fraction `p=0.15` of positions
   (plus a different fraction `p_last` for the last-position
   "simulate next-item" task) and computes a softmax-cross-
   entropy loss over the full item vocabulary at masked
   positions only.
4. An inference path that appends a `[mask]` token to the user's
   history and returns its top-K scored items.
5. Reported **HR@10** and **NDCG@10** under the **same 100-negative
   evaluation protocol as SASRec**, so the comparison is honest.

Related solutions:
[exercise-03 — SASRec](../exercise-03-sasrec-self-attentive-sequential-recsys/SOLUTION.md)
is the unidirectional baseline this exercise compares against;
[exercise-01 — GRU4Rec](../exercise-01-gru4rec-session-recommendation/SOLUTION.md)
is the RNN baseline; [exercise-05 — PinnerFormer](../exercise-05-pinnerformer-style-long-sequence-at-scale-walkthrough/SOLUTION.md)
discusses dense-all-action variants that borrow the same block
design for production deployment.

## 2. Implementation

### 2.1 Pipeline shape

```
user interaction log (user, item, timestamp)
          │
          ▼
┌──────────────────────────────────────────────────────────────┐
│ Preprocessing (identical to SASRec exercise)                 │
│   5-core filter on users and items                           │
│   chronological per-user                                     │
│   leave-one-out: hold out last = test, 2nd-last = val        │
│   item id space: [0=pad, 1..|V|=real items, |V|+1=[mask]]    │
│   left-pad training sequences to T                           │
└────────────────────────────┬─────────────────────────────────┘
                             ▼
┌──────────────────────────────────────────────────────────────┐
│ Training step                                                │
│   For each training sequence:                                │
│     mask each non-pad position with prob p=0.15              │
│     record masked positions and their true item ids          │
│   Model forward (bidirectional, NO causal mask)              │
│   logits = hidden @ item_emb[:V+1].T       (exclude pad)     │
│   loss = CE over the masked positions' logits                │
│                                                              │
│ Inference step                                               │
│   seq_in = [pad..., s_1, s_2, ..., s_n, [mask]]              │
│   score = logits at last position                            │
└────────────────────────────┬─────────────────────────────────┘
                             ▼
             metric: HR@10, NDCG@10 (same protocol as SASRec)
```

### 2.2 Masking recipe

The paper's masking strategy is **not** BERT's 80/10/10 trick
(80 % [mask], 10 % random, 10 % keep). BERT4Rec uses **100 %
[mask]**: a masked position is always replaced with the
`[mask]` id. The 80/10/10 trick was designed to reduce train /
inference mismatch for a BERT model whose downstream task
does not use `[mask]`; BERT4Rec's downstream inference **does**
append `[mask]`, so the mismatch does not exist.

```python
# masking.py
import torch

MASK_ID = None  # set to n_items + 1 at init
PAD_ID = 0

def apply_mask(seq: torch.Tensor, p: float, mask_id: int):
    """seq: [B, T], 0 = pad. Returns (masked_seq, labels, loss_mask).
    loss_mask[b, t] = 1 if position (b, t) was masked (not pad)."""
    not_pad = seq != PAD_ID
    rand = torch.rand_like(seq, dtype=torch.float)
    mask = (rand < p) & not_pad
    # Empty-mask fallback — compute BEFORE building `labels`, because
    # an all-False mask row would produce `labels[row] == -100`
    # everywhere and mean-reduced `CrossEntropyLoss(ignore_index=-100)`
    # returns NaN (0/0), not zero. With p=0.15 and short 5-core
    # histories a whole batch can easily draw zero masked positions.
    # Guarantee: ≥1 masked position per row that has ≥1 non-pad token.
    needs_fallback = (~mask.any(dim=1)) & not_pad.any(dim=1)       # [B]
    if needs_fallback.any():
        # Pick each row's highest-ranked non-pad position. Reusing
        # `rand` keeps the choice deterministic w.r.t. the RNG state
        # — no extra draws, so unit tests stay reproducible.
        pick = (rand.masked_fill(~not_pad, float("-inf"))
                    .argmax(dim=1, keepdim=True))                  # [B, 1]
        forced = torch.zeros_like(mask).scatter_(1, pick, True)
        mask = torch.where(needs_fallback.unsqueeze(1), mask | forced, mask)
    masked_seq = seq.masked_fill(mask, mask_id)
    labels = seq.masked_fill(~mask, -100)                          # CE ignore_index
    return masked_seq, labels, mask
```

Two implementation points:

- **Ensure at least one masked position per sequence.** With
  `p=0.15` and short sequences, random masking sometimes
  produces zero masked positions and the loss is NaN
  (divide-by-zero over empty mask). Fall back to masking one
  random non-pad position if the sampled mask is empty.
- **The final-position mask is a separate training signal.**
  The paper trains a second batch stream where the last real
  position is always masked, mirroring inference. Without this,
  the model has slightly better MLM loss but worse HR@10
  because the last-position distribution is under-represented
  in training.

### 2.3 Model definition

```python
# bert4rec.py
import math
import torch
import torch.nn as nn

class BidirectionalBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=dropout,
                                            batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d_ff), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_ff, d),
            nn.Dropout(dropout))

    def forward(self, x, key_padding_mask):
        # NO attn_mask -> bidirectional
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x),
                          key_padding_mask=key_padding_mask,
                          need_weights=False)
        x = x + a
        x = x + self.ffn(self.ln2(x))
        return x


class BERT4Rec(nn.Module):
    def __init__(self, n_items: int, max_len: int = 200,
                 d: int = 64, n_blocks: int = 2, n_heads: int = 2,
                 d_ff: int = 256, dropout: float = 0.2):
        super().__init__()
        self.max_len = max_len
        self.n_items = n_items
        self.mask_id = n_items + 1
        # [0=pad, 1..n_items, n_items+1=[mask]]
        self.item_emb = nn.Embedding(n_items + 2, d, padding_idx=0)
        self.pos_emb  = nn.Embedding(max_len, d)
        self.dropout  = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            BidirectionalBlock(d, n_heads, d_ff, dropout)
            for _ in range(n_blocks)])
        self.out_ln = nn.LayerNorm(d)

    def forward(self, seq: torch.Tensor):
        """seq: [B, T] -> hidden: [B, T, D]"""
        B, T = seq.shape
        pos = torch.arange(T, device=seq.device).unsqueeze(0).expand(B, T)
        x = self.dropout(self.item_emb(seq) + self.pos_emb(pos))
        key_padding_mask = (seq == 0)
        for blk in self.blocks:
            x = blk(x, key_padding_mask=key_padding_mask)
        return self.out_ln(x)

    def mlm_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """hidden: [B, T, D] -> logits over items [1..V]; [B, T, V]"""
        W = self.item_emb.weight[1:self.n_items + 1]           # exclude pad + [mask]
        return hidden @ W.t()
```

Three properties the review will check:

- **No causal mask.** The attention block does **not** receive
  an upper-triangle mask. Bidirectional context is the whole
  point of BERT4Rec.
- **`[mask]` has its own id.** The embedding table has
  `n_items + 2` rows: pad=0, items=1..|V|, mask=|V|+1. A
  learner who reuses an unused item id for `[mask]` corrupts
  that item's embedding over training.
- **MLM head excludes pad and `[mask]`** from the candidate
  set. Scoring against pad lets the model learn to predict it,
  which inflates HR@10 by ~1–2 % spuriously.

### 2.4 Training loop

```python
# train.py
import torch, torch.nn as nn

def train(model, loader, optimizer, device, p_mask=0.15,
          p_last_mask=0.5, n_epochs=200):
    model.to(device).train()
    ce = nn.CrossEntropyLoss(ignore_index=-100)
    for epoch in range(n_epochs):
        for batch in loader:
            seq = batch["seq"].to(device)                     # [B, T]
            # 50% of batches: standard random mask
            # 50% of batches: force-mask the last real position
            if torch.rand(1).item() < p_last_mask:
                masked, labels, _ = force_last_mask(seq, model.mask_id)
            else:
                masked, labels, _ = apply_mask(seq, p_mask, model.mask_id)
            # Empty-mask guard: `apply_mask` enforces ≥1 masked position
            # per non-pad row, but a batch where every row is all-pad
            # (or a `force_last_mask` edge case) still yields labels
            # that are entirely `-100`. Mean-reduced CrossEntropyLoss
            # with `ignore_index=-100` divides by zero → NaN. Skip the
            # step rather than poisoning the optimizer state.
            if not (labels != -100).any():
                continue
            h = model(masked)                                 # [B, T, D]
            logits = model.mlm_logits(h)                      # [B, T, V]
            labels_shifted = labels - 1                        # items were 1..V
            labels_shifted[labels == -100] = -100
            loss = ce(logits.view(-1, model.n_items),
                       labels_shifted.view(-1))
            optimizer.zero_grad(); loss.backward(); optimizer.step()
```

Why **full softmax, not sampled**:

- BERT4Rec is trained on relatively modest-vocabulary datasets
  (|V| ≈ 3 k–50 k) and the MLM loss benefits from the stable
  gradient signal of the full softmax. For larger catalogues
  the loss can be replaced with sampled softmax or in-batch
  negatives (see [exercise-05 — PinnerFormer](../exercise-05-pinnerformer-style-long-sequence-at-scale-walkthrough/SOLUTION.md)).
- Masked positions are a small fraction of total positions
  (`p=0.15`). The full softmax only runs on those positions in
  the final loss — but the logits tensor is `[B, T, V]` and
  the memory cost is not negligible. Learners with large |V|
  should compute logits only at masked positions by indexing
  `hidden[mask]` first.

### 2.5 Inference

At inference time the task is still **next-item prediction**.
The trick is to *simulate* the training distribution:

```python
# inference.py
import torch

@torch.no_grad()
def next_item_scores(model, user_seq: list[int], mask_id: int, max_len: int):
    """user_seq is the user's chronological history. Return item scores."""
    s = user_seq + [mask_id]
    s = s[-max_len:]
    pad_n = max_len - len(s)
    s = [0] * pad_n + s
    seq = torch.tensor(s).unsqueeze(0)
    h = model(seq)                                     # [1, T, D]
    logits = model.mlm_logits(h[:, -1, :])             # [1, V]
    return logits.squeeze(0)
```

Without this append-`[mask]` step the model is evaluated on a
distribution it never saw during training (no `[mask]` token in
the input); HR@10 drops precipitously.

### 2.6 Three choices worth defending

1. **100 % `[mask]`, not BERT's 80/10/10.** The downstream
   inference path uses `[mask]`, so the train/inference
   distribution matches. BERT's 80/10/10 trick solves a
   problem BERT4Rec does not have.
2. **Mix of random masking and forced-last masking.** A
   training distribution that only masks random positions
   under-represents the "mask is at the end" case that
   inference actually uses; the paper's protocol mixes both.
3. **Full softmax over the item vocabulary.** On the paper's
   benchmarks |V| is small enough that the full softmax is
   fine; for larger catalogues the loss must switch to sampled.

## 3. Validation steps

A reviewer / CI step walks the deliverable with this sequence.

1. **Shapes agree.** `model(seq=[B, T]).shape == [B, T, D]`;
   `mlm_logits(hidden).shape == [B, T, V]`. Assert with a toy
   batch.
2. **No causal mask.** Change position `seq[:, T-1]`; assert
   that `model(seq)[:, 0, :]` **also changes**. A bidirectional
   block means position 0 sees position T-1.
3. **`[mask]` id is used, not reused.** `model.mask_id == n_items + 1`
   and `model.item_emb.weight[0]` is the pad row (all zeros if
   `padding_idx=0` and never updated). Assert that no real item
   id equals the mask id.
4. **Loss over masked positions only.** Two linked properties:
   (a) `apply_mask` guarantees ≥ 1 masked position per non-pad
   row, so random-sampled `p=0.15` on short 5-core histories
   never emits an all-`-100` label tensor; unit-test by calling
   `apply_mask` on a length-2 sequence 1000 times and asserting
   `mask.any(dim=1).all()`. (b) The training loop's empty-batch
   guard skips the optimizer step when every label is `-100`,
   because mean-reduced `CrossEntropyLoss(ignore_index=-100)`
   returns NaN (not zero) on an all-ignored batch — unit-test
   by feeding `labels = torch.full(..., -100)` and asserting the
   step is a no-op on model parameters.
5. **Inference path appends `[mask]`.** Unit test: calling the
   inference function on a sequence of length `L < T` produces a
   `T`-element input where the last real token is `[mask]` and
   the first `T - L - 1` are pad.
6. **Evaluation protocol declared and identical to SASRec.**
   The point of the exercise is the apples-to-apples comparison:
   same split, same negative-sampling procedure, same
   `top-K = 10`. Use the exact function you used for SASRec.
7. **Baseline comparison.** HR@10 and NDCG@10 vs SASRec on the
   same splits. On ML-1M, BERT4Rec reports ~5–10 % relative
   improvement over SASRec in the paper. A flat or negative
   result usually means the forced-last-mask stream is missing
   or the inference path forgets to append `[mask]`.
8. **Determinism.** Seed everything, including the mask RNG.
   Two training steps on the same batch produce bit-identical
   losses.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| BERT4Rec topology: bidirectional blocks + MLM head tied to embedding | Unidirectional / untied | Bidirectional but tied head missing | Bidirectional, tied output, correct vocab arith |
| `[mask]` token is a dedicated id (no reuse) | Reused real item | Separate id but corrupts pad | Separate id outside `[0, V]` |
| Masking protocol: p=0.15 + forced-last stream | Random only | p=0.15 only | p=0.15 + mixed forced-last-mask batches |
| 100 % replace with `[mask]` (not 80/10/10) | 80/10/10 copied from BERT | Not documented | 100 %, choice defended |
| Training loss over masked positions only | Loss over all positions | Partial mask handling | CE with `ignore_index=-100` + mask filter |
| Inference path appends `[mask]` to history | Missing | Documented but not implemented | Implemented + unit-tested |
| Evaluation protocol identical to SASRec exercise | Different protocol | Same metric names, different sampler | Exact same split + sampler + protocol |
| Baseline comparison: SASRec on same splits | None | Numbers from paper | Re-run on same splits + protocol |
| Determinism / reproducibility | Seed missing | Seed only | Seed + mask RNG + reproducible metric numbers |

A reference-quality submission scores **≥ 13/18** with no zero rows.

## 5. Common mistakes

- **Leaving the causal mask in place.** BERT4Rec with a causal
  mask is just SASRec with slightly different training. If the
  submission's HR@10 matches SASRec, this is the first thing to
  check.
- **Copying BERT's 80/10/10 masking trick.** 10 % of positions
  are replaced with a random item, 10 % keep their true item.
  On BERT this bridges the train/inference distribution gap;
  on BERT4Rec it introduces noise without solving any problem.
- **Reusing an item id for `[mask]`.** The embedding for that
  item drifts over training; the item is poisoned as a
  candidate forever.
- **Scoring against `[mask]` and pad at inference.** The MLM
  head should return scores only over `[1..|V|]`. A learner
  who leaves the pad / mask rows in the output sees spurious
  top-1 hits on the pad or mask id.
- **Inference without appending `[mask]`.** The model never saw
  this distribution in training; HR@10 looks catastrophic
  (~uniform random). This is the single biggest "bug" that
  learners ship.
- **Different evaluation protocol from SASRec.** A learner
  publishes BERT4Rec beating SASRec by 20 points. Almost
  always, the two protocols differ (number of negatives,
  excluded items, sampling distribution). The honest
  comparison requires identical protocols — the authors of
  BERT4Rec themselves have been critiqued for this (see
  Petrov & Macdonald, 2022, `arxiv.org/abs/2207.07483`).
- **Missing the forced-last-mask stream.** HR@10 regresses
  ~2–3 % relative. Hard to catch without the ablation.
- **Full softmax on a 10M-item vocabulary.** Memory explodes.
  Switch to sampled softmax or in-batch negatives (see
  [exercise-05 — PinnerFormer](../exercise-05-pinnerformer-style-long-sequence-at-scale-walkthrough/SOLUTION.md)).
- **Reporting HR@10 that beats a paper's number without
  re-running the paper's baseline.** The one-line sentence in
  the writeup: "We ran SASRec on the same split, same
  sampler, same top-K, and report ..." is what makes the
  comparison honest. The follow-up literature
  (Petrov & Macdonald 2022; see §6) covers the reproducibility
  gap.

## 6. References

- **Sun, F. et al. "BERT4Rec: Sequential Recommendation with
  Bidirectional Encoder Representations from Transformer"** —
  CIKM 2019. <https://arxiv.org/abs/1904.06690>
- **Authors' reference implementation (TensorFlow).**
  <https://github.com/FeiSun/BERT4Rec>
- **Petrov, A. and Macdonald, C. "A Systematic Review and
  Replicability Study of BERT4Rec for Sequential
  Recommendation"** — RecSys 2022. Dissects the reproducibility
  of the paper's claimed gains over SASRec.
  <https://arxiv.org/abs/2207.07483>
- **Krichene, W. and Rendle, S. "On Sampled Metrics for Item
  Recommendation"** — KDD 2020. Still required reading for
  anyone publishing HR@K / NDCG@K numbers.
  <https://arxiv.org/abs/2002.10112>
- **MovieLens-1M.** <https://grouplens.org/datasets/movielens/1m/>
- **Amazon Reviews (He & McAuley, 2016; 5-core splits).**
  <https://nijianmo.github.io/amazon/index.html>
- **OWASP Machine Learning Security Top 10** — ML02 (Data
  Poisoning) and ML09 (Output Integrity) apply: adversarial
  sequences can bias masked-item predictions, and the inference
  trick depends on an input distribution a defender must
  validate.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — "Poison Training Data" is the relevant
  technique for sequence-level adversarial attacks.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework** — the Measure function
  frames HR@K / NDCG@K as the drift signal that triggers
  retraining.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-106 [exercise-01 — GRU4Rec](../exercise-01-gru4rec-session-recommendation/SOLUTION.md) — RNN baseline.
- Mod-106 [exercise-03 — SASRec](../exercise-03-sasrec-self-attentive-sequential-recsys/SOLUTION.md) — unidirectional Transformer baseline. The headline comparison.
- Mod-106 [exercise-05 — PinnerFormer](../exercise-05-pinnerformer-style-long-sequence-at-scale-walkthrough/SOLUTION.md) — production-scale long-sequence variant that borrows the BERT4Rec/SASRec block design.
