# exercise-03 — SASRec Self-Attentive Sequential Recsys — Reference Solution

## 1. Solution overview

This exercise asks the learner to implement **SASRec — Self-Attentive
Sequential Recommendation** (Kang & McAuley, ICDM 2018) and evaluate
it on a standard sequential-recsys benchmark — typically
**MovieLens-1M**, **Amazon Beauty**, or **Amazon Games** under the
usual 5-core filtering. The deliverable is **HR@10** and **NDCG@10**
on a leave-one-out split (next-to-last = validation, last = test)
plus a short writeup on the three choices that define SASRec:
**causal (left-to-right) self-attention**, **learned positional
embeddings with a fixed max length**, and **shared input/output
item embeddings with sampled-negative training**.

SASRec is the Transformer answer to GRU4Rec. The input is a
user's item sequence truncated/padded to a fixed length T; a
stack of masked self-attention + feed-forward blocks predicts the
next item at every position. Training uses teacher-forcing with
BCE over one positive and one sampled negative per position.
The paper's claim: self-attention beats GRU4Rec and Caser on all
four of its benchmark datasets with a smaller parameter count.

A reference-quality submission produces:

1. A dataset preparation step that produces per-user integer-ID
   sequences, 5-core filtered, dense-reindexed, leave-one-out
   split.
2. A `SASRec` module: item embedding + learned positional
   embedding + N blocks of (causal self-attention + FFN) +
   output tied to item embedding.
3. A training loop with BCE over `(positive, sampled_negative)`
   at each position; the positive at position `t` is `s_{t+1}`
   and the negative is uniformly sampled per user per step.
4. Reported **HR@10** and **NDCG@10** under the leave-one-out
   split with the **100-negative evaluation protocol** (the item
   is ranked against 100 items sampled by popularity from items
   the user has not interacted with). State which sampling
   protocol is used — it materially affects the numbers.
5. A 200–350-word discussion of the causal mask (why not
   bidirectional — covered in [exercise-04 — BERT4Rec](../exercise-04-bert4rec-bidirectional-mlm-pretraining/SOLUTION.md))
   and why the positional embedding is learned rather than
   sinusoidal.

Related solutions:
[exercise-01 — GRU4Rec](../exercise-01-gru4rec-session-recommendation/SOLUTION.md)
is the RNN baseline SASRec is designed to beat;
[exercise-04 — BERT4Rec](../exercise-04-bert4rec-bidirectional-mlm-pretraining/SOLUTION.md)
flips the objective from next-item to masked-item;
[exercise-05 — PinnerFormer](../exercise-05-pinnerformer-style-long-sequence-at-scale-walkthrough/SOLUTION.md)
takes the same block design to production scale.

## 2. Implementation

### 2.1 Pipeline shape

```
user interaction log (user, item, timestamp)
          │
          ▼
┌──────────────────────────────────────────────────────────────┐
│ Preprocessing (one-shot)                                     │
│   5-core filter on users and items (iterate until stable)    │
│   sort each user's interactions by timestamp                 │
│   leave-one-out: hold out last = test, 2nd-last = val        │
│   training sequence = first n-2 items                        │
│   dense-reindex items to [1..|V|]; 0 = pad                   │
│   truncate to last T=50 (ML-1M) / T=200 (longer datasets)    │
└────────────────────────────┬─────────────────────────────────┘
                             ▼
┌──────────────────────────────────────────────────────────────┐
│ SASRec                                                       │
│   E_t = item_emb(s_t) + pos_emb(t)        [B, T, D]          │
│   repeat N times:                                            │
│     E = LayerNorm(E + CausalSelfAttn(E))                     │
│     E = LayerNorm(E + FFN(E))                                │
│   score(i | s_≤t) = E_t · item_emb(i)                        │
└────────────────────────────┬─────────────────────────────────┘
                             ▼
     BCE over (pos=s_{t+1}, neg=sampled) at each t ∈ [1..T-1]
                      metric: HR@10, NDCG@10
```

### 2.2 Dataset contract

After preprocessing:

```
user_id            int64   dense-reindexed; only needed for logging
seq_in   [B, T]    int64   padded to T; 0 = pad; chronological, LEFT-padded
seq_pos  [B, T]    int64   next-item targets (seq_in shifted left by 1)
seq_neg  [B, T]    int64   sampled negatives per position per user
seq_mask [B, T]    bool    1 for real positions, 0 for pad
```

Reference rules (paper §3.1 / §4.1):

- **5-core filtering.** Published 5-core files for MovieLens and
  Amazon splits are fine to use directly; the submission should
  state which file (e.g., "Amazon Beauty 5-core, 2014 release").
- **Left-padding for the last-position prediction.** If the user
  has only 3 interactions and T = 50, pad 47 positions at the
  **front** and keep real items at the right. `seq_in[:, -1]` is
  always a real position (except for users with `|s| = 1`, who
  should be dropped by 5-core).
- **Negative sampling.** Uniform negative per `(user, position)`,
  drawn from the complement of the user's **full history**
  (train + val + test). This is the paper's protocol and matters
  for honest HR@K — sampling from "unseen in train" leaks test
  items into negatives.
- **Max length T.** Paper uses T=50 on ML-1M (median user length
  ~100 but short training saves memory) and T=200 on Steam.
  State T explicitly.

### 2.3 Model definition

```python
# sasrec.py
import math
import torch
import torch.nn as nn

class CausalSelfAttentionBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=dropout,
                                            batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(d, d),
            nn.Dropout(dropout))

    def forward(self, x, key_padding_mask, attn_mask):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x),
                          key_padding_mask=key_padding_mask,
                          attn_mask=attn_mask, need_weights=False)
        x = x + a
        x = x + self.ffn(self.ln2(x))
        return x


class SASRec(nn.Module):
    def __init__(self, n_items: int, max_len: int = 50,
                 d: int = 64, n_blocks: int = 2, n_heads: int = 1,
                 dropout: float = 0.2):
        super().__init__()
        self.max_len = max_len
        self.item_emb = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.pos_emb  = nn.Embedding(max_len, d)
        self.dropout  = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            CausalSelfAttentionBlock(d, n_heads, dropout)
            for _ in range(n_blocks)])
        self.out_ln = nn.LayerNorm(d)
        self.register_buffer("causal_mask", torch.triu(
            torch.full((max_len, max_len), float("-inf")), diagonal=1))

    def _embed(self, seq):
        B, T = seq.shape
        pos = torch.arange(T, device=seq.device).unsqueeze(0).expand(B, T)
        x = self.item_emb(seq) + self.pos_emb(pos)
        return self.dropout(x)

    def forward_seq(self, seq):
        """Return hidden state at every position: [B, T, D]."""
        x = self._embed(seq)
        key_padding_mask = (seq == 0)                        # True = pad
        for blk in self.blocks:
            x = blk(x, key_padding_mask=key_padding_mask,
                      attn_mask=self.causal_mask[:seq.size(1), :seq.size(1)])
        return self.out_ln(x)

    def score(self, hidden, cand_ids):
        """hidden: [B, D]; cand_ids: [B, K] -> [B, K]"""
        v = self.item_emb(cand_ids)
        return torch.einsum("bd,bkd->bk", hidden, v)
```

Three properties the review will check:

- **Causal mask is applied.** Without it, position `t` can
  attend to position `t+1` and the task collapses to "copy the
  next token"; validation HR@10 becomes ~1.0 and the model is
  useless. Unit-test it.
- **Positional embedding is per-position, not per-item-in-
  sequence.** `pos` is `[0, 1, ..., T-1]`, independent of the
  item ids. Mixing this up causes left-padding and
  right-padding to yield different outputs.
- **Output tied to input item embedding.** `score` uses
  `self.item_emb(cand_ids)`. Untied outputs double the
  parameter count; the paper uses tied. State the choice.

### 2.4 Training loop

```python
# train.py
import torch, torch.nn as nn

def train(model, loader, optimizer, device, n_epochs=200):
    model.to(device).train()
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for epoch in range(n_epochs):
        for batch in loader:
            seq_in  = batch["seq_in"].to(device)             # [B, T]
            seq_pos = batch["seq_pos"].to(device)            # [B, T]
            seq_neg = batch["seq_neg"].to(device)            # [B, T]
            mask    = batch["seq_mask"].to(device)           # [B, T] bool

            h = model.forward_seq(seq_in)                    # [B, T, D]
            pos_v = model.item_emb(seq_pos)                  # [B, T, D]
            neg_v = model.item_emb(seq_neg)                  # [B, T, D]
            pos_logit = (h * pos_v).sum(-1)                  # [B, T]
            neg_logit = (h * neg_v).sum(-1)                  # [B, T]

            loss_pos = bce(pos_logit, torch.ones_like(pos_logit))
            loss_neg = bce(neg_logit, torch.zeros_like(neg_logit))
            loss = ((loss_pos + loss_neg) * mask.float()).sum() / mask.float().sum().clamp_min(1)

            optimizer.zero_grad(); loss.backward(); optimizer.step()
```

Why BCE with one negative per position:

- SASRec is trained with pointwise loss, not sampled softmax.
  The paper's rationale: at each position the model only needs
  to rank the one true next item above a sampled distractor —
  a stronger loss (softmax over many negatives) does not help
  on the paper's benchmarks and is more expensive.
- The two positive/negative BCE terms are weighted equally; a
  class-balance reweighting is unnecessary because every
  position contributes exactly one of each.

### 2.5 Evaluation protocol

The number-you-report depends heavily on the evaluation protocol.
State it. The paper's protocol:

```python
# eval.py
import torch

@torch.no_grad()
def evaluate(model, users, train_seq, val_item, test_item, n_items,
              n_neg=100, pop_weights=None, device="cuda"):
    model.eval()
    hr = 0.0; ndcg = 0.0; n = 0
    for u in users:
        # Under the leave-one-out split, `train_seq[u]` contains only the
        # first n-2 items, `val_item[u]` is s_{n-1}, `test_item[u]` is s_n.
        # Test evaluation must condition on `s_1..s_{n-1}` — i.e. append
        # the validation interaction — otherwise we predict s_n from a
        # history missing its immediately preceding event.
        hist = list(train_seq[u]) + [val_item[u]]
        seq = pad_left(hist, model.max_len).unsqueeze(0).to(device)
        h = model.forward_seq(seq)[:, -1, :]                 # [1, D]
        pos = torch.tensor([test_item[u]], device=device)
        full_hist = set(train_seq[u]) | {val_item[u], test_item[u]}  # exclude from negs
        negs = sample_negatives(n_neg, n_items, exclude=full_hist,
                                 pop_weights=pop_weights)
        cand = torch.cat([pos, negs]).unsqueeze(0).to(device) # [1, 101]
        scores = (h * model.item_emb(cand)).sum(-1).squeeze(0)
        rank = (scores >= scores[0]).sum().item() - 1         # rank of positive
        if rank < 10:
            hr += 1.0
            ndcg += 1.0 / torch.log2(torch.tensor(rank + 2.0)).item()
        n += 1
    return hr / n, ndcg / n
```

- **100 sampled negatives per user, per Krichene & Rendle (KDD
  2020, *On Sampled Metrics for Item Recommendation*)** —
  sampled metrics are **noisy proxies** for full-ranking
  metrics. SASRec's paper uses them; so can a submission; but
  the writeup should acknowledge the Krichene & Rendle result
  and note that a reproducible benchmark compares two models
  under the **same** sampling protocol.
- **Popularity-weighted sampling** is the paper's default
  (negatives drawn proportional to item popularity in the
  training set). Uniform sampling inflates HR@10 because
  unpopular distractors are easy to beat.

### 2.6 Three choices worth defending

1. **Causal (left-to-right) mask.** Without the causal mask,
   position `t` sees `t+1`; the model learns a copy operation.
   This is why BERT4Rec (next exercise) replaces the causal
   objective with masked-item: it **wants** bidirectional
   context, so it has to hide the positive differently.
2. **Learned positional embedding, max length T.** Learned is
   faster to train than sinusoidal on fixed T. The max-length
   cap is a hard architectural constraint — longer users get
   truncated from the left, which discards the oldest signal.
   Pick T based on dataset median length and state it.
3. **Two blocks, one head, d=64, dropout 0.2.** The paper's
   default on MovieLens-1M. Bigger stacks (4 blocks, d=128)
   help on Steam but overfit on ML-1M. State the config used.

## 3. Validation steps

A reviewer / CI step walks the deliverable with this sequence.

1. **Shapes agree.** `forward_seq(seq=[B, T]).shape == [B, T, D]`;
   `score(hidden=[B, D], cand=[B, K]).shape == [B, K]`. Assert in
   a toy-batch unit test.
2. **Causal mask works.** With all positions real, change
   `seq_in[:, t+1]` and assert that `forward_seq(seq_in)[:, t, :]`
   is unchanged. A diff means the causal mask is leaking.
3. **Pad does not attend.** With `seq_in[:, 0] = 0` (pad) and all
   other positions real, output at non-pad positions should match
   output when the pad slot is replaced with a different pad id —
   i.e., `key_padding_mask` is doing its job.
4. **Left-padding, not right-padding.** The last position (`[:, -1]`)
   is the one evaluated at inference time. Users with `|s| < T`
   should have their real items on the **right**, pads on the
   **left**. Assert this in the loader.
5. **Leave-one-out split integrity.** For every user, the test
   item does not appear in the training sequence. The training
   sequence ends at `s_{n-2}`.
6. **Evaluation protocol declared.** The writeup states: (a)
   number of negatives per user (100); (b) sampling distribution
   (popularity-weighted); (c) whether the full user history is
   excluded from negatives. Changing any of these moves HR@10
   by 5–15 points.
7. **Baseline comparison.** HR@10 and NDCG@10 against GRU4Rec on
   the same split and the same evaluation protocol. On ML-1M,
   SASRec typically improves HR@10 by 5–15 % relative over
   GRU4Rec; a flat result usually means the causal mask is
   wrong or the negative sampler is drawing items the user
   already saw.
8. **Determinism.** Seed everything; two forward passes on the
   same batch produce bit-identical outputs. Note that
   `nn.MultiheadAttention` with dropout has a non-determinism
   source — set dropout to 0 for the determinism unit test.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Causal self-attention + FFN block, stacked | Rolled plain Transformer | Blocks present, mask unclear | N × (Masked Attn + FFN) with residual + LN |
| Causal mask applied | Missing | Applied inconsistently | `triu` mask + per-step unit test |
| Learned positional embedding, left-padding | Positional missing | Sinusoidal or right-pad | Learned + left-pad, both documented |
| Preprocessing: 5-core + chrono order + leave-one-out | Random split | Partial | 5-core + chrono + LOO with val/test |
| Loss: BCE over `(pos, neg)` at each position | Full softmax, undocumented | BCE but single-pos | Per-position BCE, mask-aware mean |
| Evaluation: HR@10, NDCG@10, 100-neg protocol | HR@10 only | HR + NDCG, protocol unclear | Both metrics + protocol stated + popularity-weighted negs |
| Negative sampling excludes full user history | Sample over `[1..V]` | Excludes train only | Excludes train + val + test |
| Baseline: GRU4Rec on same splits | None | Numbers from the paper | Re-trained on same splits/protocol |
| Determinism / reproducibility | Seed missing | Seed only | Seed + protocol + metric numbers |

A reference-quality submission scores **≥ 13/18** with no zero rows.

## 5. Common mistakes

- **No causal mask (or wrong mask shape).** Model trains to
  near-perfect loss by cheating; HR@10 at inference is also
  high because the leave-one-out test item appears in the
  input sequence at position `T-1`. Easy to catch: a
  position-shift unit test.
- **Right-padding instead of left-padding.** The model's last-
  position output is now a pad embedding; HR@10 drops by 30+
  points. Learners often default to the HuggingFace right-pad
  convention.
- **Negative sampling from "unseen in train".** Items in the
  val/test set are drawn as negatives; the model trains to
  push them down. Reported HR@10 looks low; the real metric
  is further corrupted because the test item is also in the
  negative-sample pool.
- **Reporting HR@10 without stating the sampling protocol.**
  Different papers use 100, 1000, or full-ranking protocols
  and the numbers are not comparable. The Krichene & Rendle
  (KDD 2020) critique applies.
- **Dropping users with short sequences silently.** A 5-core
  filter already excludes `|s| < 5` users; aggressive extra
  filtering (`|s| < 20`) makes HR@10 look better but changes
  the task. State the filter.
- **Mismatched output and input embeddings.** Tied input/output
  embeddings are the paper's default; a learner who adds a
  separate output table doubles parameters and introduces a
  new source of divergence between train and eval.
- **Comparing SASRec to GRU4Rec with different T.** GRU4Rec
  does not have a fixed context length; SASRec does. Use the
  same preprocessing pipeline for both to make the comparison
  honest.
- **Evaluating on the training sequence.** Another silent bug:
  `seq_in` at eval time must be the user's history up to but
  not including the held-out item.

## 6. References

- **Kang, W.-C. and McAuley, J. "Self-Attentive Sequential
  Recommendation"** — ICDM 2018. The SASRec paper.
  <https://arxiv.org/abs/1808.09781>
- **Authors' reference implementation (TensorFlow).**
  <https://github.com/kang205/SASRec>
- **PyTorch reimplementation (community).**
  <https://github.com/pmixer/SASRec.pytorch>
- **Krichene, W. and Rendle, S. "On Sampled Metrics for Item
  Recommendation"** — KDD 2020. Required reading for anyone
  publishing HR@K / NDCG@K numbers from a sampled protocol.
  <https://arxiv.org/abs/2002.10112>
- **MovieLens-1M dataset.** <https://grouplens.org/datasets/movielens/1m/>
- **Amazon Reviews dataset (He & McAuley, 2016; 5-core splits).**
  <https://nijianmo.github.io/amazon/index.html>
- **OWASP Machine Learning Security Top 10** — ML02 (Data
  Poisoning) applies: adversarial interaction sequences can
  bias next-item predictions. ML06 (AI Supply Chain Attacks)
  applies if the submission ships a pretrained model artifact.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — "Poison Training Data" is the relevant
  technique when discussing adversarial sequence injection.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework** — the Measure function
  frames the HR@K / NDCG@K panel reported here; drift of these
  metrics is the retraining trigger in mod-111.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-106 [exercise-01 — GRU4Rec](../exercise-01-gru4rec-session-recommendation/SOLUTION.md) — the RNN baseline SASRec is designed to beat.
- Mod-106 [exercise-04 — BERT4Rec](../exercise-04-bert4rec-bidirectional-mlm-pretraining/SOLUTION.md) — same backbone, bidirectional objective.
- Mod-106 [exercise-05 — PinnerFormer](../exercise-05-pinnerformer-style-long-sequence-at-scale-walkthrough/SOLUTION.md) — SASRec-style blocks at production scale.
