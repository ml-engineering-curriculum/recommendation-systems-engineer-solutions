# exercise-01 — GRU4Rec Session Recommendation — Reference Solution

## 1. Solution overview

This exercise asks the learner to implement **GRU4Rec**
(Hidasi et al., ICLR 2016, *Session-based Recommendations with
Recurrent Neural Networks*) and evaluate it on a public session
dataset — typically the **RecSys 2015 YooChoose** click logs or
the **Diginetica** session dataset. The deliverable is Recall@20 /
MRR@20 on a time-split held-out slice plus a short writeup on the
three choices that make GRU4Rec different from a stock sequence
classifier: **session-parallel mini-batches**, **sampled output
loss (TOP1 / BPR-max)**, and **length-aware state handling**.

GRU4Rec is the canonical "no user ID, just the current session"
model. Each session is a sequence of item IDs `(i_1, i_2, ..., i_T)`;
the task at step `t` is next-item prediction `P(i_{t+1} | i_{≤t})`.
A single-layer GRU over item embeddings is enough to beat the
item-kNN and markov-chain baselines the paper reports against,
provided the three training tricks above are implemented honestly.
The reference paper is `arxiv.org/abs/1511.06939`; the authors'
reference implementation is `github.com/hidasib/GRU4Rec` (Theano)
and `github.com/hidasib/GRU4Rec_PyTorch_Official`.

A reference-quality submission produces:

1. A dataset preparation step that converts raw session logs into
   per-session integer-ID sequences, with a strict **time-based**
   split (last N days as test).
2. A `SessionRNN` module: item embedding → GRU → output projection
   (tied with the embedding for memory savings).
3. A training loop that uses **session-parallel mini-batches** and
   either **TOP1-max** or **BPR-max** loss with negative sampling
   from a popularity-based distribution.
4. Reported **Recall@20** and **MRR@20** on the time-based held-out
   set, broken down by **session length** (short ≤ 5, medium 6–20,
   long > 20) — the one slice that exposes whether the GRU is
   actually using history.
5. A 150–300-word discussion of the three training tricks and what
   breaks if each is removed.

Related solutions:
[exercise-03 — SASRec](../exercise-03-sasrec-self-attentive-sequential-recsys/SOLUTION.md)
replaces the GRU with a causal self-attention stack on the same
sequential setup; [exercise-04 — BERT4Rec](../exercise-04-bert4rec-bidirectional-mlm-pretraining/SOLUTION.md)
switches the objective from next-item to masked-item.

## 2. Implementation

### 2.1 Pipeline shape

```
raw session log (session_id, timestamp, item_id)
          │
          ▼
┌─────────────────────────────────────────────────────────────┐
│ Preprocessing (one-shot)                                    │
│   drop sessions of length 1                                 │
│   drop items with support < 5                               │
│   re-drop sessions that fall under length 2 after that      │
│   split by session end-time: last 1 day = test              │
│   dense-reindex items to [1..|V|]   (0 = pad)               │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│ Session-parallel mini-batch generator                       │
│   B parallel "lanes" each holding one active session;       │
│   when a lane's session ends, replace it with the next one  │
│   and reset that row of the GRU hidden state                │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│ SessionRNN                                                  │
│   embed(i_t) → GRU(h_{t-1}) → h_t                           │
│   score = h_t · E_candidates^T          (sampled negatives) │
│   loss  = TOP1-max or BPR-max                               │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
       Recall@20 / MRR@20 on the time-based test slice
```

### 2.2 Dataset contract

Fields after preprocessing:

```
session_id   int64   dense-reindexed to a contiguous range
timestamp    int64   seconds since epoch, strictly increasing within a session
item_id      int64   dense-reindexed to [1, |V|]; 0 is reserved for pad
```

Reference preprocessing rules (match the original paper so the
baseline numbers are comparable):

- **Minimum support = 5.** Items with fewer than 5 training
  occurrences are dropped and so is any session that then drops
  below length 2. This keeps the softmax candidate pool from
  collapsing to a long tail of unlearnable singletons.
- **Length-1 sessions are dropped before and after support
  filtering.** A length-1 session has no next-item target.
- **Time-based split.** On YooChoose RSC15, use the training file
  only; take the **last 1 day of sessions** as test. Random splits
  over sessions inflate Recall@20 because popular items present on
  both sides of the split dominate.
- **Dense-reindex, keep 0 for pad.** `nn.Embedding` with
  `padding_idx=0` is the cleanest way to handle the variable-length
  tail of each session without leaking a trainable "pad" vector
  into the softmax.

### 2.3 Model definition

```python
# model.py
import torch
import torch.nn as nn

class SessionRNN(nn.Module):
    def __init__(self, n_items: int, emb_dim: int = 100,
                 hidden: int = 100, dropout: float = 0.2,
                 tie_weights: bool = True):
        super().__init__()
        self.n_items = n_items
        # +1 for pad=0; index [1..n_items] are the real items
        self.embed = nn.Embedding(n_items + 1, emb_dim, padding_idx=0)
        self.gru = nn.GRU(emb_dim, hidden, batch_first=True,
                           dropout=0.0)  # single layer; dropout = inter-layer only
        self.out_drop = nn.Dropout(dropout)
        if tie_weights:
            assert emb_dim == hidden, "tying needs emb_dim == hidden"
            self.out_weight = self.embed.weight             # share storage
        else:
            self.out_weight = nn.Parameter(
                torch.randn(n_items + 1, hidden) * 0.01)

    def forward(self, seq: torch.Tensor,
                h0: torch.Tensor | None = None,
                candidates: torch.Tensor | None = None):
        # seq: [B, T], h0: [1, B, H]
        x = self.embed(seq)                 # [B, T, E]
        y, h = self.gru(x, h0)              # [B, T, H], [1, B, H]
        y = self.out_drop(y)
        if candidates is None:
            # full softmax (only for small |V| / debug)
            logits = y @ self.out_weight.t()
            return logits, h
        # sampled: candidates [B, T, K] or [K] shared across batch
        cand_vec = self.out_weight[candidates]              # [B,T,K,H] or [K,H]
        if cand_vec.dim() == 2:
            logits = torch.einsum("bth,kh->btk", y, cand_vec)
        else:
            logits = torch.einsum("bth,btkh->btk", y, cand_vec)
        return logits, h
```

Three properties the review will check:

- **Single-layer GRU.** The paper is explicit: a single hidden
  layer (100 units on RSC15) is the configuration that the sampled
  loss is tuned against. A two-layer GRU without careful
  reinitialisation of `h` when a session resets will leak hidden
  state across sessions in the same batch lane.
- **Weight tying is optional but reasonable.** The paper uses an
  untied output; tying halves the parameter count and removes a
  common source of divergence between softmax and sampled losses.
  Either is fine — state the choice.
- **`padding_idx=0` and `candidates != 0`.** Negative samples must
  not include pad; a pad vector that drifts through gradient
  updates will contaminate the softmax over time.

### 2.4 Session-parallel mini-batches

This is the one GRU4Rec implementation detail that most learner
submissions get wrong. The naïve approach — pad every session to
max length and run a BiLSTM-style batch — is slow and wastes most
of the compute on pad positions. The paper instead keeps `B`
"lanes", each pointed at one active session:

```python
# batcher.py
import numpy as np

class SessionParallelBatcher:
    """Hidasi et al.'s session-parallel batcher. One lane per batch row;
    when a session finishes, that lane advances to the next session and
    the GRU hidden state for that row is reset."""

    def __init__(self, sessions: list[list[int]], batch_size: int):
        self.sessions = sessions                 # list of item-id lists
        self.B = batch_size
        self.order = np.arange(len(sessions))
        np.random.shuffle(self.order)

    def __iter__(self):
        lanes = [None] * self.B
        offsets = [0] * self.B
        active = [False] * self.B
        cursor = 0
        # seed lanes
        for b in range(self.B):
            lanes[b] = self.order[cursor]
            cursor += 1
            active[b] = True

        while True:
            x = np.zeros(self.B, dtype=np.int64)
            y = np.zeros(self.B, dtype=np.int64)
            reset_mask = np.zeros(self.B, dtype=bool)
            active_mask = np.zeros(self.B, dtype=bool)
            for b in range(self.B):
                if not active[b]:
                    continue
                s = self.sessions[lanes[b]]
                t = offsets[b]
                if t + 1 >= len(s):
                    # session ended: advance lane
                    if cursor >= len(self.order):
                        # no replacement session: retire this lane
                        active[b] = False
                        continue
                    lanes[b] = self.order[cursor]
                    cursor += 1
                    offsets[b] = 0
                    reset_mask[b] = True
                    s = self.sessions[lanes[b]]
                    t = 0
                x[b] = s[t]
                y[b] = s[t + 1]
                offsets[b] += 1
                active_mask[b] = True
            if not active_mask.any():
                return
            yield x, y, reset_mask, active_mask
```

In the training loop, `reset_mask[b] = True` means the hidden
state for batch row `b` must be zeroed **before** the next GRU
step. If you skip this, the hidden state from session A leaks
into session B and the model learns a corrupted long-range prior.
`active_mask[b] = False` means lane `b` is exhausted (no more
sessions to draw from); that row's `(x, y)` is pad and must be
excluded from both the loss and the in-batch negative pool —
otherwise pad becomes a positive target for the retired lane and
a negative for every active one, violating the sampled-softmax
contract.

### 2.5 Loss: TOP1-max vs BPR-max

The paper introduces two losses (the `-max` variants were added
in the 2018 follow-up, *Recurrent Neural Networks with Top-k
Gains for Session-based Recommendations*, Hidasi & Karatzoglou,
CIKM 2018):

```python
# losses.py
import torch
import torch.nn.functional as F

def top1_max(scores: torch.Tensor, pos_idx: int = 0) -> torch.Tensor:
    """TOP1-max from Hidasi & Karatzoglou 2018.
    scores: [B, K] where column `pos_idx` is the positive.
    Softmax-weighted average of sigmoid(s_j - s_+) + sigmoid(s_j^2).
    """
    pos = scores[:, pos_idx:pos_idx + 1]
    neg = torch.cat([scores[:, :pos_idx], scores[:, pos_idx + 1:]], dim=1)
    w = torch.softmax(neg, dim=1)
    return (w * (torch.sigmoid(neg - pos) + torch.sigmoid(neg ** 2))).sum(1).mean()

def bpr_max(scores: torch.Tensor, pos_idx: int = 0,
            bpr_reg: float = 1.0) -> torch.Tensor:
    pos = scores[:, pos_idx:pos_idx + 1]
    neg = torch.cat([scores[:, :pos_idx], scores[:, pos_idx + 1:]], dim=1)
    w = torch.softmax(neg, dim=1)
    pair = -torch.log((w * torch.sigmoid(pos - neg)).sum(1) + 1e-12)
    reg = bpr_reg * (w * neg.pow(2)).sum(1)
    return (pair + reg).mean()
```

Why these over cross-entropy on a full |V|-way softmax:

- **Cost.** |V| for RSC15 is ~37 k; for larger catalogues it is
  ~10^6. A full softmax at every timestep is linear in |V| per
  token. Sampled losses are O(K).
- **Gradient quality.** Uniformly sampled negatives give a
  near-zero gradient once the model is calibrated against the
  positive (almost all negatives are already "obvious"). The
  `-max` variants weight the negatives by their softmax score,
  which concentrates gradient on the **hardest** sampled
  negative and keeps training moving after the easy phase.
- **Popularity sampling.** Hidasi et al. sample negatives from the
  **minibatch's own positives** (the negatives for one lane are
  the positives of the other B−1 lanes at the same step). This is
  implicit popularity sampling — popular items appear more often
  as positives, and therefore more often as everyone else's
  negatives. State this trick explicitly.

### 2.6 Training loop

```python
# train.py
import torch

def train(model, batcher, optimizer, device,
           loss_fn=top1_max, n_epochs=10):
    model.to(device).train()
    for epoch in range(n_epochs):
        h = torch.zeros(1, batcher.B, model.gru.hidden_size, device=device)
        for x, y, reset, active in batcher:
            if reset.any():
                h = h.clone()
                h[:, reset, :] = 0.0
            # Drop exhausted lanes: they carry pad `(x, y) = 0` which,
            # if left in, becomes a positive for the retired lane and
            # a negative for every active lane — both invalid.
            act = torch.from_numpy(active).to(device)             # [B] bool
            xi = torch.from_numpy(x).unsqueeze(1).to(device)[act] # [B', 1]
            yi = torch.from_numpy(y).to(device)[act]              # [B']
            if xi.size(0) < 2:
                continue  # need ≥ 2 active lanes for in-batch negatives
            # Post-filter invariants: no pad reaches the loss or the
            # in-batch candidate pool. Catches the case where the
            # batcher's active_mask is accidentally dropped on the way
            # in — the symptom (pad-as-positive) is otherwise silent.
            assert (xi != 0).all() and (yi != 0).all(), \
                "exhausted lanes leaked into loss / candidate pool"
            h_act = h[:, act, :]
            # In-batch negatives: positives from the other active lanes
            # at the same step. SessionRNN.forward supports shared [K]
            # candidates — pass `yi` directly (shape [B']) and the model
            # scores every row against every column via the `bth,kh`
            # einsum branch. Column `b` is lane b's positive.
            logits, h_new = model(xi, h0=h_act.detach(),
                                    candidates=yi)               # [B',1,B']
            logits = logits.squeeze(1)                             # [B', B']
            # Reorder columns so column 0 is the positive for every row.
            # torch.roll by -b aligns the diagonal entry to column 0.
            Bp = xi.size(0)
            idx = (torch.arange(Bp, device=device).unsqueeze(1)
                   + torch.arange(Bp, device=device).unsqueeze(0)) % Bp
            scores = torch.gather(logits, 1, idx)                 # [B', B']
            loss = loss_fn(scores, pos_idx=0)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            # Scatter the updated hidden state back into the full-B tensor.
            h = h.clone()
            h[:, act, :] = h_new.detach()
```

The `torch.gather` above is the concrete form of the positive-column
reordering the paper sketches. A unit test should check:
`loss(scores_with_pos_at_col_0) == loss(permuted_scores)` after
reordering, and that the exhausted-lane branch leaves the final
mini-batch empty rather than zero-padded.

### 2.7 Three choices worth defending

1. **Loss function (TOP1-max / BPR-max / cross-entropy).** The
   2018 paper shows the `-max` losses beat the original TOP1/BPR
   by 10–20 % on Recall@20 on RSC15. If the submission uses
   plain cross-entropy over the full vocabulary, it should at
   least compare against one of the sampled losses.
2. **Hidden size (= embedding size for tied weights).** 100 on
   RSC15 is the paper's default. Bigger hiddens (300) help on
   larger-catalogue datasets but regress on RSC15 due to
   over-fitting. State which fixture is being used.
3. **Negative sample source (in-batch vs popularity table).**
   In-batch negatives are free and give popularity-weighted
   sampling for free. A separate popularity table is marginally
   better on long-tail items but needs maintenance. Pick one.

## 3. Validation steps

A reviewer / CI step walks the deliverable with this sequence.

1. **Shapes agree.** `model(seq=[B,T]).logits.shape == [B, T, K]`
   for sampled candidates and `[B, T, |V|+1]` for full softmax.
   Add a unit test that asserts this on a 2-row toy input.
2. **Hidden-state reset works.** Run the batcher one step past
   the end of session A; assert that the row corresponding to A's
   lane in `h` is exactly zero right before the first step of the
   next session. A missing reset is silent — the loss number
   looks fine, but Recall@20 on the first position of each
   session is unusually high because the lane is re-using state.
3. **Time-based split actually time-based.** Assert
   `max(train.timestamp) < min(test.timestamp)`. On RSC15 the
   training file is already temporally ordered; a learner who
   does `train, test = train_test_split(df, test_size=0.1)`
   corrupts this.
4. **Metrics reported: Recall@20 and MRR@20.** On RSC15 /
   YooChoose, GRU4Rec with TOP1 loss lands around Recall@20 ≈
   0.60 and MRR@20 ≈ 0.24 in the original paper; BPR-max /
   TOP1-max push these to roughly Recall@20 ≈ 0.70, MRR@20 ≈
   0.30. These numbers depend on the exact filtering rules and
   are best-effort baselines, not targets — state the filter
   choices so a reviewer can compare apples to apples.
5. **Metrics by session length bucket.** Report Recall@20 for
   short (≤ 5), medium (6–20), long (> 20) sessions. If the
   long-session number is not meaningfully higher than the
   short-session number, either the GRU is not actually using
   history or the filtering has removed the long tail.
6. **Candidate set includes only in-training items.** At test
   time, score `h_t` against every item in the training
   vocabulary; items that appear in test but not train must be
   dropped from the evaluation (they are unscoreable). Log the
   count of dropped test rows.
7. **No pad in candidates.** Assert that item id 0 never appears
   in the candidate set at either train or eval time.
8. **Exhausted-lane exclusion.** Construct a tiny fixture with
   `B = 2` and `len(sessions) = 2` so one lane retires first.
   Step the batcher until exactly one `active_mask[b]` is `False`;
   assert that the training step's filtered `xi` / `yi` tensors
   have row dimension `1` and contain no pad id. A learner who
   skips the `active_mask` filter puts a `(0, 0)` pair into the
   in-batch candidate pool — silently correct loss number, wrong
   gradient.
9. **Determinism.** Seed everything; two forward passes on the
   same batch produce bit-identical outputs. Use
   `torch.use_deterministic_algorithms(True)`.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| GRU4Rec topology: item embedding + single GRU + sampled output | Rolled a stock BiLSTM / two-layer stack | GRU present, output unclear | Single-layer GRU, output tied or justified |
| Session-parallel mini-batching | Pad-then-batch | Lane concept present, no hidden-state reset | Lanes + per-lane hidden-state reset on session change |
| Loss function | Full cross-entropy with no justification | TOP1 / BPR (original) | TOP1-max or BPR-max with in-batch negatives |
| Preprocessing: min-support, length filter, time split | Random split | Some filters | All three; matches paper rules |
| Metrics: Recall@20, MRR@20, by-length slice | None | One global metric | Both metrics + length-bucket breakdown |
| Vocabulary artifact: dense re-index with pad=0 | Raw IDs | Reindexed, pad ambiguous | Reindexed, pad=0, OOV handled at eval |
| Training trick defence | None | One tricked explained | All three (parallel batches, sampled loss, reset) explained |
| Determinism / reproducibility | Seed missing | Seed only | Seed + deterministic flags + reproducible metric numbers |

A reference-quality submission scores **≥ 12/16** with no zero rows.

## 5. Common mistakes

- **Padding sessions instead of session-parallel batching.** The
  model still trains, but 70–90 % of positions are pad for long
  sessions, and loss averaged over pad positions is a corrupted
  signal. Recall@20 drops 10–20 points.
- **Forgetting to reset hidden state at session boundaries.**
  Silent bug — training loss looks fine, but the GRU treats the
  first item of session B as the continuation of session A.
  Over-reported Recall@20 at position 1 of each session is the
  tell.
- **Random split instead of time-based split.** Popular items
  dominate both halves; Recall@20 is inflated by 15–25 points.
  The comparison to the paper's numbers is meaningless.
- **Negative sampling includes the pad id.** Pad vector gets
  gradient updates and the softmax slowly skews toward it.
  Hard to catch — one unit test.
- **Reporting only Recall@20.** Recall is permissive; MRR@20
  rewards putting the positive high in the list and is the
  metric that moves when the architecture actually improves.
- **Mis-reading the paper's hidden size.** 100 hidden units on
  RSC15 — a learner who uses 512 will overfit and claim the
  model does not work.
- **Not filtering items with support < 5.** Items seen once in
  training generate noisy embeddings; Recall@20 looks worse
  than it should and the rubric item "matches the paper" fails.
- **Reporting a score against the paper's number without stating
  filter settings.** The paper's Recall@20 ≈ 0.60 on RSC15
  depends on specific preprocessing. State yours so a reviewer
  can tell whether a gap is a real regression or a filter
  mismatch.

## 6. References

- **Hidasi, B. et al. "Session-based Recommendations with
  Recurrent Neural Networks"** — ICLR 2016. The original
  GRU4Rec paper. <https://arxiv.org/abs/1511.06939>
- **Hidasi, B. and Karatzoglou, A. "Recurrent Neural Networks
  with Top-k Gains for Session-based Recommendations"** —
  CIKM 2018. Introduces TOP1-max and BPR-max.
  <https://arxiv.org/abs/1706.03847>
- **Authors' reference implementations.**
  <https://github.com/hidasib/GRU4Rec> (Theano),
  <https://github.com/hidasib/GRU4Rec_PyTorch_Official> (PyTorch).
- **RecSys 2015 YooChoose Challenge dataset.**
  <https://recsys.acm.org/recsys15/challenge/>
- **Diginetica dataset.**
  <https://competitions.codalab.org/competitions/11161>
- **OWASP Machine Learning Security Top 10** — ML02 (Data
  Poisoning) applies directly: session logs are user-generated
  and a poisoning actor can inject adversarial sessions to
  bias the next-item distribution.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — "Poison Training Data" is the relevant
  technique when discussing adversarial clicks against a
  session recommender. <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework** — the Measure function
  frames the Recall@K / MRR@K panel reported here; drift of
  those metrics is the retraining trigger in mod-111.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-104 [exercise-01 — Two-Tower Retrieval](../../mod-104-candidate-generation-and-ann-retrieval/exercise-01-two-tower-retrieval-with-tfrs-and-sampled-softmax/SOLUTION.md) — the sampled-softmax trick shows up in retrieval too; this exercise is the sequential cousin.
- Mod-106 [exercise-03 — SASRec](../exercise-03-sasrec-self-attentive-sequential-recsys/SOLUTION.md) — same task, Transformer backbone.
- Mod-106 [exercise-04 — BERT4Rec](../exercise-04-bert4rec-bidirectional-mlm-pretraining/SOLUTION.md) — switches from next-item to masked-item.
