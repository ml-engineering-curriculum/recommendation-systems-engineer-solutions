# exercise-02 — DIN Behaviour-Attention on Amazon Reviews — Reference Solution

## 1. Solution overview

This exercise asks the learner to implement **DIN — Deep Interest
Network** (Zhou et al., KDD 2018, Alibaba) on the **Amazon Reviews**
public dataset — typically the *Electronics* or *Books* subset.
The deliverable is AUC on a time-based held-out slice, plus a short
writeup on the three choices that define DIN: the **local activation
unit (behaviour attention)**, the **Dice activation function**, and
**mini-batch aware L2 regularisation**.

DIN is the canonical "ranking model with a user history input".
Instead of pooling a user's past-purchase sequence into a single
average embedding, DIN treats the sequence as a set and computes an
**attention-weighted pool conditioned on the candidate item**: items
in the user history that are similar to the candidate contribute
more than items that are not. The paper's core argument is that a
fixed user embedding is too coarse — Taylor the cookbook cannot be
collapsed into the same vector as Taylor the Taylor Swift album —
and attention over user history is how to let the model pick the
relevant part of a user's profile on demand.

A reference-quality submission produces:

1. A dataset preparation step that converts raw Amazon Reviews
   JSONL into `(user, candidate_item, history_items, label)` rows
   with a time-based split.
2. A `DIN` module that implements the local activation unit over
   the user history, a Dice activation in the top MLP, and
   mini-batch aware regularisation on embeddings.
3. A training loop that reports AUC on the held-out slice and a
   **three-way comparison** with (a) sum-pool over history (b)
   mean-pool over history (c) DIN attention over history. The
   paper's point is that attention beats pooling — the submission
   should reproduce that gap.
4. A 200–350-word discussion of why the local activation unit
   outputs **unnormalised** weights (no softmax) and what breaks
   if a softmax is inserted.

Related solutions:
[exercise-01 — GRU4Rec](../exercise-01-gru4rec-session-recommendation/SOLUTION.md)
also consumes a user sequence, but as an ordered next-item task;
DIN uses the sequence as unordered attention context for a CTR
prediction task.

## 2. Implementation

### 2.1 Pipeline shape

```
Amazon Reviews raw JSONL (user, item, category, timestamp, rating)
          │
          ▼
┌──────────────────────────────────────────────────────────────┐
│ Preprocessing (one-shot)                                     │
│   drop users/items with < 5 interactions                     │
│   per-user chronological order                               │
│   leave-one-out: last item is positive candidate             │
│   sample 1 random negative (not in user's history)           │
│   history = up to T=100 most recent prior items              │
│   time-based cut: examples with ts ≥ 90th-pct ts as test     │
└────────────────────────────┬─────────────────────────────────┘
                             ▼
┌──────────────────────────────────────────────────────────────┐
│ DIN                                                          │
│   embed(user), embed(cand), embed(hist_items), embed(hist_cat)│
│   local activation unit:                                     │
│     for each h_j in hist:                                    │
│       w_j = MLP([h_j, cand, h_j - cand, h_j ⊙ cand])          │
│     v_user = Σ_j w_j · h_j         (NO softmax)              │
│   top MLP([user, cand, v_user, dense_ctx]) with Dice         │
│   → logit                                                    │
└────────────────────────────┬─────────────────────────────────┘
                             ▼
             BCE loss; mini-batch aware L2 on embeddings
                      metric: val AUC
```

### 2.2 Dataset contract

After preprocessing:

```
user_id       int64   dense-reindexed
candidate_id  int64   dense-reindexed; the item whose click is predicted
candidate_cat int64   candidate's category id
hist_ids      int64 [T]   padded; 0 is pad
hist_cats     int64 [T]   padded; 0 is pad
hist_len      int32       true length ∈ [1, T]
label         int8        1 = genuine next action, 0 = sampled negative
timestamp     int64       used only to define the time split
```

Reference rules:

- **5-core filtering.** Drop users with < 5 interactions and items
  with < 5 interactions, repeat until stable. The Amazon Reviews
  "5-core" splits are published pre-filtered; using the 5-core
  file directly is fine.
- **Chronological order inside each user.** Random shuffling of a
  user's history defeats the premise of the exercise — the "most
  recent 100" window is meaningless if history is unordered.
- **Negative sampling: 1 random negative per positive**, uniform
  over items not in the user's full history. DIN's loss is BCE
  on `(positive, negative)` pairs; 1:1 is the ratio reported in
  the paper. Larger ratios (1:4) help AUC marginally.
- **History truncation at T=100 most recent prior items.** The
  paper truncates to the last 100 items. Shorter windows (T=20)
  reduce memory at the cost of coverage; the attention is what
  makes a larger T affordable.
- **Time-based split by timestamp, not by user id.** Compute a
  global timestamp threshold `t*` (e.g., the 90th percentile of
  review timestamps across all examples) and route every example
  with `ts ≥ t*` to test, the rest to train. Do **not** take
  "the last 10 % of users" — dense-reindexed user ids need not
  be ordered by the timestamp of their last review, so a
  user-position split silently lets test examples be older than
  train examples. The invariant that validation step 4 asserts —
  every test timestamp strictly greater than the latest training
  timestamp — only holds when the split is on timestamp itself.

### 2.3 Local activation unit

```python
# din.py
import torch
import torch.nn as nn

class LocalActivationUnit(nn.Module):
    """Candidate-conditioned attention over user history.
    IMPORTANT: no softmax. The weights are real-valued; the sum is
    an unnormalised weighted pool."""

    def __init__(self, emb_dim: int, hidden=(80, 40)):
        super().__init__()
        in_dim = 4 * emb_dim          # [h, cand, h-cand, h*cand]
        dims = [in_dim, *hidden, 1]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.PReLU())  # paper uses PReLU here
        self.mlp = nn.Sequential(*layers)

    def forward(self, cand: torch.Tensor, hist: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        # cand: [B, D]; hist: [B, T, D]; mask: [B, T] (1 for real, 0 for pad)
        B, T, D = hist.shape
        cand_e = cand.unsqueeze(1).expand(B, T, D)
        feat = torch.cat([hist, cand_e, hist - cand_e, hist * cand_e], dim=-1)
        w = self.mlp(feat).squeeze(-1)                       # [B, T]
        w = w.masked_fill(mask == 0, 0.0)                    # pad contributes 0
        pooled = (w.unsqueeze(-1) * hist).sum(dim=1)         # [B, D]
        return pooled
```

Why **no softmax**: a softmax normaliser forces the weights to sum
to 1, which implicitly asserts "there is one relevant item in the
history". For a user whose history is 50 items that are all
irrelevant to the candidate, the normaliser still allocates a full
unit of attention somewhere — inflating noise. Unnormalised
weights let "all history is irrelevant" produce a near-zero pooled
vector, which the top MLP can then interpret as "no useful user
prior". The paper calls this out explicitly in §4.3.

### 2.4 Dice activation

Dice is a data-dependent generalisation of PReLU:

```python
class Dice(nn.Module):
    """From Zhou et al., KDD 2018, §4.4. Dice generalises PReLU by
    adaptively rescaling the activation gate per-channel using
    batch statistics."""

    def __init__(self, num_features: int, eps: float = 1e-8):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(num_features))
        self.bn = nn.BatchNorm1d(num_features, affine=False,
                                  track_running_stats=True)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # p = sigmoid(BN(x)) acts as a soft gate around the running mean
        p = torch.sigmoid(self.bn(x))
        return p * x + (1 - p) * self.alpha * x
```

Why Dice over ReLU:

- The "corner" of a ReLU sits at 0; Dice's corner moves with the
  running mean of the input distribution, so the non-linearity
  adapts to post-BN shifts in the top MLP.
- Dice slightly outperforms PReLU in the paper's ablation (table
  3, +0.3 % AUC on Amazon Electronics). It is not a huge win but
  it is the paper's recommended choice.

### 2.5 Mini-batch aware regularisation

A plain L2 on the entire embedding table is wasteful: most
embeddings in a sparse table have no gradient in a given batch,
and applying L2 to them anyway drags them toward zero regardless
of whether they are useful. **Mini-batch aware regularisation**
(paper §4.1) computes L2 only for the rows that were looked up in
the current batch, weighted by their frequency in that batch:

```python
def mba_l2(embedding: nn.Embedding, ids: torch.Tensor,
           lam: float) -> torch.Tensor:
    """Mini-batch aware L2 on embedding rows actually used this batch."""
    unique, counts = torch.unique(ids, return_counts=True)
    vecs = embedding.weight[unique]                         # [U, D]
    norms2 = (vecs ** 2).sum(dim=1)                          # [U]
    return lam * (counts.float() * norms2).sum() / ids.size(0)
```

Why this matters at Alibaba scale:

- The production item vocabulary is 10^8. Applying L2 to all rows
  every step is both expensive and wrong: rare items get pushed
  to zero before they ever receive a gradient from positives.
- MBA-L2 regularises only what is in use, with frequency weighting
  so popular rows (which are updated more often) get stronger
  regularisation. On Amazon Reviews it adds 0.5–1.0 % AUC over
  no regularisation or over plain L2.

### 2.6 Full DIN module

```python
class DIN(nn.Module):
    def __init__(self, n_users: int, n_items: int, n_cats: int,
                 d_item: int = 16, d_cat: int = 16,
                 d_user: int = 16, dense_dim: int = 0,
                 top_mlp=(200, 80, 1)):
        super().__init__()
        self.item_emb = nn.Embedding(n_items + 1, d_item, padding_idx=0)
        self.cat_emb  = nn.Embedding(n_cats  + 1, d_cat,  padding_idx=0)
        self.user_emb = nn.Embedding(n_users + 1, d_user, padding_idx=0)
        D = d_item + d_cat
        self.lau = LocalActivationUnit(D)
        in_dim = d_user + D + D + dense_dim   # user, cand, pooled, dense_ctx
        dims = [in_dim, *top_mlp]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(Dice(dims[i + 1]))
        self.mlp = nn.Sequential(*layers)

    def forward(self, user_id, cand_item, cand_cat,
                hist_items, hist_cats, hist_mask, dense_ctx=None):
        cand = torch.cat([self.item_emb(cand_item),
                           self.cat_emb(cand_cat)], dim=-1)   # [B, D]
        hist = torch.cat([self.item_emb(hist_items),
                           self.cat_emb(hist_cats)], dim=-1)   # [B, T, D]
        pooled = self.lau(cand, hist, hist_mask)              # [B, D]
        u = self.user_emb(user_id)
        parts = [u, cand, pooled]
        if dense_ctx is not None:
            parts.append(dense_ctx)
        x = torch.cat(parts, dim=-1)
        return self.mlp(x).squeeze(-1)
```

### 2.7 Training loop

```python
# train.py
import torch, torch.nn as nn

def train(model, loader, optimizer, device, lam=1e-4, n_epochs=5):
    model.to(device).train()
    bce = nn.BCEWithLogitsLoss()
    for epoch in range(n_epochs):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logit = model(batch["user_id"], batch["cand_item"],
                          batch["cand_cat"], batch["hist_items"],
                          batch["hist_cats"], batch["hist_mask"])
            loss = bce(logit, batch["label"].float())
            # MBA-L2 on item + cat embeddings used this batch
            loss = loss + mba_l2(model.item_emb, batch["cand_item"], lam) \
                       + mba_l2(model.item_emb, batch["hist_items"].reshape(-1), lam) \
                       + mba_l2(model.cat_emb,  batch["cand_cat"],  lam) \
                       + mba_l2(model.cat_emb,  batch["hist_cats"].reshape(-1),  lam)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
```

### 2.8 Three choices worth defending

1. **Unnormalised attention weights.** The soft-pool is the
   point. A softmax here hurts AUC because it forces attention
   mass even when the history is irrelevant. State the choice;
   if the submission uses softmax, it should include an
   ablation showing the AUC regression.
2. **Candidate-aware history feature `[h, c, h-c, h*c]`.** The
   paper shows the element-wise product is the most important
   term; dropping it regresses AUC by ~0.5 %. This is the DIN
   equivalent of DCN's cross interaction.
3. **MBA-L2 vs plain L2 vs no L2.** On Amazon Reviews with
   ~10^6 items the paper reports MBA-L2 > no-reg > plain-L2
   (plain L2 over-regularises rare items). The submission
   should at least compare MBA-L2 against no regularisation.

## 3. Validation steps

A reviewer / CI step walks the deliverable with this sequence.

1. **Shapes agree.** For a batch of size B with history length T:
   `user_id: [B]`, `cand_item: [B]`, `hist_items: [B, T]`,
   `hist_mask: [B, T] ∈ {0,1}`, output logit `[B]`.
   Assert these in a toy-batch unit test.
2. **Pad is masked.** With `hist_len = 0`, the local activation
   unit output is the zero vector. With `hist_len = T` but one
   position masked out, the output changes. A pad vector that
   contributes non-zero to the pool is a bug.
3. **No softmax in the local activation unit.** Assert that the
   sum of attention weights over the T positions can exceed 1 or
   be negative; a `ValueError` here means someone added a softmax.
4. **Time-based split actually time-based.** Assert that every
   test timestamp is strictly greater than the latest training
   timestamp. The 5-core Amazon Reviews file is sorted by review
   time within each user — use that, not a random split.
5. **AUC baseline ordering.** On Amazon Electronics 5-core,
   DIN typically lands around AUC 0.72–0.75; sum-pool / mean-pool
   land around 0.70–0.72. The specific numbers depend on the
   embedding dim, history length, and vocab rebuild — do not
   publish a point estimate without stating all three.
6. **Three-way comparison.** Sum-pool, mean-pool, DIN-attention
   on the same splits. DIN should beat both; if it does not, the
   candidate-item is not actually being fed to the attention MLP
   (a common bug).
7. **Determinism.** Seed everything (`torch.manual_seed`,
   `np.random.seed`, `torch.use_deterministic_algorithms(True)`).
   Two forward passes on the same batch produce bit-identical
   outputs.
8. **MBA-L2 does what it claims.** Unit test: with a batch that
   touches rows {5, 5, 7}, MBA-L2 reduces to
   `(2*||e_5||^2 + 1*||e_7||^2) * lam / batch_size`. A full L2
   over the whole table gives a different number.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| DIN topology: embed + local activation unit + Dice top MLP | Rolled a plain pooled DNN | LAU present, wrong feature shape | LAU with `[h, c, h-c, h*c]` + Dice + top MLP |
| Attention is unnormalised | Softmax used without discussion | Softmax used, ablated | No softmax, choice defended |
| Candidate-aware feature construction | `[h, c]` only | `[h, c, h-c]` | All four: `[h, c, h-c, h*c]` |
| Mini-batch aware regularisation | None | Plain L2 everywhere | MBA-L2 on touched rows only |
| Preprocessing: 5-core filtering + chrono order + time split | Random split | Some filters | All three; matches paper rules |
| History truncation at T | No cap | Cap, not documented | T=100 (or justified alt) with mask |
| Metrics: AUC + three-way pool comparison | AUC only | AUC + one baseline | AUC + sum-pool + mean-pool + DIN |
| Dice vs ReLU / PReLU | ReLU without comment | PReLU | Dice with the running-stats implementation |
| Determinism / reproducibility | Seed missing | Seed only | Seed + deterministic flags + metric numbers |

A reference-quality submission scores **≥ 13/18** with no zero rows.

## 5. Common mistakes

- **Softmaxing the attention weights.** Everything still runs; AUC
  regresses 0.5–1.0 %. The one-line fix is to remove the softmax
  and read the paper's §4.3 again.
- **Feeding only `[h, c]` to the local activation unit.** The
  element-wise product is doing most of the lifting. Without it,
  DIN is a slightly fancier pooled DNN.
- **Ignoring pad in the pool.** `(w * hist).sum()` with a pad row
  contributes whatever weight the MLP decided to give it — which
  depends on the embedding of the pad id drifting over training.
  Mask the weights to 0 at pad positions **before** the pool.
- **Random split over `(user, item)` rows.** This leaks future
  user state into the training set and over-reports AUC by 3–5
  points. Time-based split by review timestamp is the paper's
  rule.
- **Plain L2 on the full embedding table.** Over-regularises rare
  items; AUC regresses. If MBA-L2 is too much engineering, better
  to have no L2 than plain L2.
- **Comparing to a DIN baseline without checking which "DIN"**.
  Several follow-ups (DIEN, DSIN, BST) share the name "DIN-like".
  State the paper: Zhou et al., KDD 2018. DIEN adds a GRU over
  attention outputs and is a different model.
- **Using a BatchNorm-less Dice on a tiny batch.** Dice relies on
  `BatchNorm1d` running statistics; with batch size 32 and 4-GPU
  training the stats are noisy. State the batch size and consider
  SyncBatchNorm.
- **Reporting AUC without session-length bucket.** AUC on short
  histories is easy — it's effectively a CTR model with no
  personalisation. The interesting slice is the long-history
  bucket, where attention earns its keep.

## 6. References

- **Zhou, G. et al. "Deep Interest Network for Click-Through Rate
  Prediction"** — KDD 2018, Alibaba. The original DIN paper.
  <https://arxiv.org/abs/1706.06978>
- **Authors' reference implementation.**
  <https://github.com/zhougr1993/DeepInterestNetwork>
- **Amazon Reviews dataset (He & McAuley, 2016; 5-core splits).**
  <https://nijianmo.github.io/amazon/index.html>
- **OWASP Machine Learning Security Top 10** — ML02 (Data
  Poisoning) applies directly: adversarial review histories can
  bias the attention weights for a target item.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — "Poison Training Data" is the relevant
  technique when discussing adversarial reviews against the
  recommendation attention mechanism.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework** — the Measure function
  frames AUC + per-bucket AUC as the monitoring panel; DIN is a
  CTR ranking model and the retraining trigger lives in mod-111.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-105 [exercise-01 — DLRM / TorchRec](../../mod-105-deep-ranking-models-and-multitask/exercise-01-dlrm-training-on-criteo-with-torchrec/SOLUTION.md) — DLRM is the "no user-history" ranking baseline that DIN improves on by adding attention over past purchases.
- Mod-106 [exercise-01 — GRU4Rec](../exercise-01-gru4rec-session-recommendation/SOLUTION.md) — GRU4Rec uses the sequence as an ordered next-item task; DIN uses it as an unordered attention context for a CTR task.
- Mod-106 [exercise-03 — SASRec](../exercise-03-sasrec-self-attentive-sequential-recsys/SOLUTION.md) — SASRec applies the self-attention idea to the sequential next-item task.
