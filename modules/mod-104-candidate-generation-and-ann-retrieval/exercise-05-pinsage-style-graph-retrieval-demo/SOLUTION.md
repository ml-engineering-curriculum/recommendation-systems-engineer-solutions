# exercise-05 — PinSage-Style Graph Retrieval Demo — Reference Solution

## 1. Solution overview

Two-tower retrieval (exercise-01) learns one embedding per user
and one per item. **Graph neural network (GNN) retrieval** goes a
step further: an item's embedding is a function of its
*neighbourhood in the interaction graph* — the users who
interacted with it, and the items those users also interacted
with. On interaction-dense catalogues (Pinterest's pin-board
graph, Amazon's co-purchase graph, YouTube's co-watch graph),
GNN-aggregated embeddings have historically produced better
candidate quality than pure id-and-content towers.

The canonical published example is **PinSage** (Ying, He, Chen,
Eksombatchai, Hamilton, Leskovec — KDD 2018), which is itself an
engineering-driven adaptation of **GraphSAGE** (Hamilton, Ying,
Leskovec — NeurIPS 2017). The paper's two load-bearing choices
make it tractable at web scale:

- **Random-walk neighbour sampling** (rather than exhaustive
  neighbourhood expansion), which bounds per-example compute.
- **MapReduce / batch inference** that writes the whole catalogue
  of embeddings to disk, so retrieval is still an ANN query at
  serving time.

This exercise asks the learner to build a **small-scale
demonstration** of the same shape — construct a bipartite user⇄item
graph, implement a two-layer GraphSAGE-style aggregator with
weighted neighbour sampling, train it on a margin-ranking loss,
and evaluate top-K retrieval against the two-tower baseline from
exercise-01.

A reference-quality submission produces:

1. A graph-construction step that takes an interaction table and
   emits two adjacency structures (user→items, item→users) plus a
   weight for each edge (count or dwell).
2. A sampling routine that, for a given node, returns a fixed-size
   bag of neighbours (either uniform or random-walk-weighted).
3. A two-layer GNN aggregator — mean / attention / LSTM aggregator
   is acceptable; the reference uses weighted-mean because PinSage
   does and because it keeps the demo short.
4. A training loop with a margin-ranking loss over triples
   `(user, positive_item, negative_item)` and hard-negative
   construction via random walks ("close but not positive").
5. An eval harness comparing Recall@K and NDCG@K against the
   exercise-01 two-tower baseline on the same held-out set.
6. A short writeup of scope: what the demo *is* (a didactic
   reconstruction) and what it *is not* (a web-scale system).

## 2. Implementation

### 2.1 Pipeline shape

```
   interactions table
   (user_id, item_id, weight, ts)
          │
          ▼
   ┌─────────────────────────────┐
   │ Graph builder (this step)   │
   │   adj_u2i : user → [item_j] │
   │   adj_i2u : item → [user_k] │
   │   edge weights              │
   └──────────────┬──────────────┘
                  │
                  ▼
   ┌─────────────────────────────┐
   │ Sampler                     │
   │ sample(node, depth=2, k=10) │
   │ via random walks or uniform │
   └──────────────┬──────────────┘
                  │
                  ▼
   ┌─────────────────────────────┐
   │ GraphSAGE aggregator (2 L)  │
   │ h^(l+1) = σ(W · [h^(l), MEAN_{v in N(u)} (w_uv · h_v^(l))]) │
   │ final:  item embedding ∈ ℝ^d │
   └──────────────┬──────────────┘
                  │
                  ▼
   ┌─────────────────────────────┐
   │ Margin ranking loss         │
   │ max(0, m - s(u, pos) + s(u, neg))                            │
   │ with neg mined from the graph (hard) and uniform (easy)       │
   └──────────────┬──────────────┘
                  │
      ─── offline ─────── online ───
                  ▼
   whole-catalogue inference →
   item embeddings → ANN index → retrieval endpoint
```

### 2.2 Graph construction

```python
# graph.py
from collections import defaultdict
import numpy as np

def build_bipartite(interactions):
    """interactions: iterable of (user_id, item_id, weight)."""
    u2i = defaultdict(list)   # user_id -> list[(item_id, weight)]
    i2u = defaultdict(list)   # item_id -> list[(user_id, weight)]
    for u, i, w in interactions:
        u2i[u].append((i, w))
        i2u[i].append((u, w))
    return dict(u2i), dict(i2u)

def normalise(adj):
    """Return the same adjacency with each row's weights normalised to a
    probability distribution — used for random-walk transition probabilities."""
    out = {}
    for n, neigh in adj.items():
        total = sum(w for _, w in neigh) or 1.0
        out[n] = [(x, w / total) for x, w in neigh]
    return out
```

Two correctness properties:

- **Each edge appears once.** A streaming build that double-counts
  on every interaction gives correct weights only if the weight
  column is defined additively (e.g., click count). If the weight
  is "dwell time on the last session", a `groupBy((u, i)).max` is
  the right aggregate.
- **Weights are positive.** A negative or NaN weight in a random
  walk is a silent sampler bug (it will crash on
  `np.random.choice` with `p=`); assert positivity at build.

### 2.3 Neighbour sampling: random-walks and uniform

PinSage uses short random walks rooted at the node whose embedding
is being computed and collects *visit counts* of neighbours as
the sampling distribution. The didactic equivalent at demo scale:

```python
# sampler.py
def random_walks(node, length, num_walks, adj_a, adj_b, rng):
    """Alternating random walks on a bipartite graph starting at `node`
    (assumed in side-a). adj_a: a→b transitions; adj_b: b→a transitions.
    Returns a list of side-a nodes visited (excluding the start)."""
    visited = []
    for _ in range(num_walks):
        cur = node
        side = "a"
        for _ in range(length):
            tbl = adj_a if side == "a" else adj_b
            if cur not in tbl: break
            neigh = tbl[cur]
            nodes, probs = zip(*neigh)
            cur = rng.choice(nodes, p=probs)
            side = "b" if side == "a" else "a"
            if side == "a":
                visited.append(cur)
    return visited

def topk_neighbours_by_walks(node, k, adj_a, adj_b, rng, length=4, num_walks=50):
    from collections import Counter
    visits = random_walks(node, length, num_walks, adj_a, adj_b, rng)
    counter = Counter(visits)
    top = counter.most_common(k)
    total = sum(w for _, w in top) or 1.0
    return [(n, w / total) for n, w in top]

def uniform_neighbours(node, k, adj, rng):
    if node not in adj: return []
    neigh = adj[node]
    idx = rng.choice(len(neigh), size=min(k, len(neigh)), replace=False)
    return [neigh[i] for i in idx]
```

Properties worth defending:

- **Random walks concentrate the sample on *influential*
  neighbours**, not uniform ones. For a popular item, uniform
  sampling across tens of thousands of co-clicking users is noisy;
  visit counts from short walks surface users who both interacted
  with the item *and* with similar items, which is what the
  embedding should be pulled toward.
- **Walk length `L = 2–6` and `num_walks = 10–200` are the knobs
  PinSage names.** Longer walks pull in more distant signal but
  also dilute it. The reference uses `L = 4, num_walks = 50` as a
  demo-scale default and reports Recall@K sensitivity to them in
  §2.7.

### 2.4 Aggregator (GraphSAGE — weighted mean + MLP)

```python
# agg.py
import torch
from torch import nn

class WeightedMeanAggregator(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin = nn.Linear(2 * in_dim, out_dim)

    def forward(self, h_self, h_neigh, w_neigh):
        """h_self: [B, in_dim]; h_neigh: [B, K, in_dim];
        w_neigh: [B, K] (normalised to sum ≤ 1 per row)."""
        pooled = (h_neigh * w_neigh.unsqueeze(-1)).sum(dim=1)   # [B, in_dim]
        h = torch.cat([h_self, pooled], dim=-1)                 # [B, 2·in_dim]
        return torch.relu(self.lin(h))

class PinSageLike(nn.Module):
    def __init__(self, num_items, num_content_feats, dim=64):
        super().__init__()
        self.id_emb = nn.Embedding(num_items + 1, dim)
        self.content_proj = nn.Linear(num_content_feats, dim)
        self.agg1 = WeightedMeanAggregator(dim, dim)
        self.agg2 = WeightedMeanAggregator(dim, dim)

    def base(self, ids, content):
        return torch.nn.functional.normalize(
            self.id_emb(ids) + self.content_proj(content), dim=-1)

    def forward(self, batch):
        # batch comes pre-sampled: for each target item, L=2 hops of
        # neighbours with weights. See §2.5 for the batch shape.
        h0_self   = self.base(batch["self_ids"],   batch["self_feat"])
        h0_n1     = self.base(batch["n1_ids"],     batch["n1_feat"])
        h0_n2     = self.base(batch["n2_ids"],     batch["n2_feat"])
        # Layer 1: aggregate 2-hop into 1-hop representation.
        h1_n1 = self.agg1(h0_n1, h0_n2, batch["n2_weights"])
        # Layer 2: aggregate 1-hop into self representation.
        h2    = self.agg2(h0_self, h1_n1, batch["n1_weights"])
        return torch.nn.functional.normalize(h2, dim=-1)
```

Three design notes:

- **Two layers are usually enough.** Deeper GNNs over-smooth
  (every node's embedding converges toward a corpus centroid).
  PinSage ships with two convolution layers; the demo copies that.
- **Normalise the final output.** Downstream ANN (exercise-03,
  exercise-04) is cosine; the training loss below is a margin on
  dot products; both work better with unit-norm.
- **ID embedding + content projection as the base.** Pure ID
  embeddings cannot generalise to cold items; the content
  projection is the escape hatch, exactly as in the two-tower
  candidate tower.

### 2.5 Batch shape (pre-sampled)

```
batch = {
  "self_ids":    [B]      int64
  "self_feat":   [B, F]   float32
  "n1_ids":      [B, K1]  int64        K1 = fan-out at layer 1
  "n1_feat":     [B, K1, F]
  "n1_weights":  [B, K1]  float32      per-row ∈ [0, 1], sum ≤ 1
  "n2_ids":      [B, K1, K2]  int64    K2 = fan-out at layer 2
  "n2_feat":     [B, K1, K2, F]
  "n2_weights":  [B, K1, K2]
}
```

Pre-sampling (outside the GPU step) is what makes PinSage
tractable: the sampler is a producer, the trainer is a consumer,
and the training step never calls into the graph structure at all.

### 2.6 Training: margin-ranking loss with mixed negatives

```python
# train.py
import torch

def margin_loss(s_pos, s_neg, margin=0.1):
    return torch.clamp(margin - s_pos + s_neg, min=0).mean()

def step(model, user_tower, batch, opt, m=0.1):
    v_pos = model(batch["pos"])     # [B, d]
    v_neg = model(batch["neg"])     # [B, d]
    q     = user_tower(batch["user"])  # see note below
    s_pos = (q * v_pos).sum(-1)
    s_neg = (q * v_neg).sum(-1)
    loss  = margin_loss(s_pos, s_neg, margin=m)
    opt.zero_grad(); loss.backward(); opt.step()
    return float(loss)
```

Two training-time choices worth defending:

- **Mixed negatives.** Half the negatives per step are uniform
  catalogue items (easy); half are random-walk-mined from the
  user's graph neighbourhood but marked *not-positive* for this
  user (hard). The PinSage paper calls these "curriculum
  negatives" — too many hard negatives early slows convergence,
  too few hard negatives late plateaus NDCG@10. The reference
  starts easy-heavy and shifts toward hard across epochs.
- **A user tower is still required at demo scale.** The
  demonstration focuses on *item* embeddings produced by the
  GNN; the user side can be a simple id-embedding tower or the
  mean of the user's most recent item embeddings (query-by-history).
  The reference uses the latter because it ties the demo to the
  session-recommender shape in mod-106.

### 2.7 Evaluation

Compare GNN-item-embeddings against the exercise-01 two-tower
baseline on the **same held-out interactions** and **the same
exact baseline** (brute-force cosine). The reference reports:

| Model | Recall@10 | Recall@50 | NDCG@10 | Tail Recall@100 |
|---|---|---|---|---|
| Two-tower (exercise-01) | baseline | baseline | baseline | baseline |
| Two-tower + popcorr (exercise-02) | — | — | — | — |
| PinSage-like (this demo) | — | — | — | — |

Expected directional result (not a quoted number):

- **Head Recall@10:** two-tower and GNN roughly comparable on
  MovieLens-sized data; the graph does not add much on top of what
  explicit user-item embeddings already capture at that scale.
- **NDCG@10:** small-to-moderate GNN win on interaction-dense
  slices (users with many ratings).
- **Tail Recall@100 / cold items:** GNN meaningfully better when
  the item has a content profile and sits near interaction-dense
  items — because the aggregator pulls in signal from those
  neighbours even though the item itself is cold.
- **Latency:** irrelevant at serving time because, like two-tower,
  retrieval is a precomputed-embedding ANN query. Training and
  offline inference cost more than two-tower.

### 2.8 Scope note (explicit)

The reference implementation is **a didactic reconstruction**, not
a web-scale system. The paper's engineering contributions —
distributed walk generation, MapReduce inference pipeline, GPU
pipelining with producer-consumer queues, Pixie's online random
walks — are all out of scope here. Learners who want to go deeper
should read the paper and the official PyG and DGL implementations
of GraphSAGE and PinSage as references.

## 3. Validation steps

1. **Graph integrity.** `sum(len(v) for v in u2i.values()) ==
   sum(len(v) for v in i2u.values()) == num_edges`. No orphaned
   nodes if the dataset is dense; if it is sparse, log the orphan
   count and skip them in training.
2. **Weight normalisation.** For every row in the sampler input,
   `abs(sum(probs) - 1) < 1e-6`. Non-normalised weights lead
   to `np.random.choice` errors or, worse, silent bias.
3. **Sampler determinism under seed.** Re-run the sampler twice
   with the same RNG seed; the batches must be identical.
   Non-reproducible sampling is a debugging trap.
4. **Aggregator shape.** `model(batch).shape == (B, d)` for every
   batch; `torch.norm(out, dim=-1)` is ~1 if the final layer
   normalises.
5. **Loss decreases and Recall@K rises together.** If loss falls
   and Recall@K is flat, the eval split is leaking (random
   splits of time-ordered data) or the metric is being computed
   over the wrong slice.
6. **Cold-item behaviour.** Hold out 1 % of items from training
   entirely; ensure they have non-zero embeddings after inference
   (they go through the `content_proj` path) and that their
   Recall@K is non-zero when they are the ground truth.
7. **Fair comparison to the two-tower baseline.** Same split, same
   held-out users, same K, same exact baseline. A "PinSage beats
   two-tower" conclusion from different splits is not a
   comparison.
8. **Ship-scope disclaimer in the writeup.** The deliverable is a
   demo; the writeup must say so. Quoting the demo's Recall@K as
   "how PinSage performs" is a category error.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Graph construction correct and tested | No tests | Built but weights unverified | Positive weights, dedup, sum invariants asserted |
| Neighbour sampler implements random-walk-weighted sampling | Uniform only | Walks implemented, no weights | Walks + visit-count sampling with cite to paper |
| Aggregator is 2-layer with self-feature injection | Single-layer | 2-layer, no self-skip | 2-layer, `[h_self, pooled]` concat, normalised output |
| Training uses mixed negatives (easy + hard) | Uniform only | Mixed, no curriculum | Mixed with documented schedule |
| Same held-out split as exercise-01 baseline | Different | Same slice, different K | Same slice, same K, same exact baseline |
| Metric panel spans head and tail | Only Recall@10 | Recall@K | Recall@{10,50,100}, NDCG@10, tail Recall@100 |
| Cold-item slice evaluated | Not tested | Mentioned | 1 %-held-out items evaluated; non-zero recall reported |
| Ship-scope disclaimer | None | Mentioned | Explicit; names paper engineering contributions as out-of-scope |

A reference-quality submission scores **≥ 12/16** with no zero rows.

## 5. Common mistakes

- **Treating this as a production-ready PinSage.** The paper is a
  distributed systems paper as much as a modelling paper. A
  single-GPU demo is directionally informative; it does not
  predict catalogue-scale behaviour.
- **Uniform neighbour sampling claimed as "random walks".** The
  two are different distributions; the paper's contribution is
  the random walks. Say which one is implemented.
- **Over-smoothing from too-deep GNN.** More than two to three
  convolution layers on a bipartite graph collapses most
  embeddings toward the mean. Two layers is the right default for
  the demo.
- **Hard negatives from the current model's top-K without a
  filter.** If a hard negative is actually a positive for the
  same user that just has not been labelled, training is pulling
  the embedding in the wrong direction. Filter hard negatives
  against the user's known positives.
- **Different eval split from the exercise-01 baseline.** Even a
  small split difference is enough to flip the comparison. Share
  the held-out set and random seed with the baseline.
- **No cold-item evaluation.** A GNN's main *qualitative* win over
  a vanilla two-tower is cold-item generalisation. Reporting head
  Recall@10 only misses the point.
- **Attribute PinSage numbers to the demo.** The paper reports
  numbers on Pinterest's catalogue; the demo reports numbers on
  MovieLens. These are not comparable. Do not write "PinSage gets
  X%" — write "our demo reproduces the shape with Y% on MovieLens".
- **Skipping the random-walk visit-count trick.** Uniform sampling
  from degree-skewed graphs dilutes signal from the most
  informative neighbours. PinSage's walks are a cheap importance
  sampler; dropping them loses the method's main efficiency win.

## 6. References

- **Ying, R., He, R., Chen, K., Eksombatchai, P., Hamilton, W. L.,
  Leskovec, J. "Graph Convolutional Neural Networks for Web-Scale
  Recommender Systems"** — KDD 2018, the PinSage paper.
  <https://arxiv.org/abs/1806.01973>
- **Hamilton, W. L., Ying, R., Leskovec, J. "Inductive
  Representation Learning on Large Graphs"** — NeurIPS 2017, the
  GraphSAGE paper that PinSage builds on.
  <https://arxiv.org/abs/1706.02216>
- **PyTorch Geometric (PyG)** — reference implementation of
  GraphSAGE and many related GNN layers.
  <https://pytorch-geometric.readthedocs.io/>
- **Deep Graph Library (DGL)** — alternative reference with
  PinSage examples in the tutorial zoo.
  <https://docs.dgl.ai/>
- **NIST AI RMF — Measure function** — cold-item / tail evaluation
  as a coverage dimension beyond head accuracy.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02 Data Poisoning Attack** — graph-based
  retrieval models inherit the event-log poisoning risk two-tower
  models have, *and* the additional graph-structure risk (edges
  added by adversarial sessions warp neighbour distributions).
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS — ML Attack Staging — Poison Training Data** —
  applicable tactic for the graph-poisoning risk above.
  <https://atlas.mitre.org/>
- Mod-104 [exercise-01 — Two-Tower Retrieval](../exercise-01-two-tower-retrieval-with-tfrs-and-sampled-softmax/SOLUTION.md) — the baseline this demo compares against.
- Mod-104 [exercise-02 — Negatives Strategy Ablation](../exercise-02-negatives-strategy-ablation-in-batch-vs-mixed-vs-popularity-corrected/SOLUTION.md) — the mixed-negative scheme here extends the "mixed" and "hard" arms from that ablation.
- Mod-104 [exercise-03 — ANN Sweep](../exercise-03-faiss-scann-hnsw-annoy-recall-latency-sweep/SOLUTION.md) — the item embeddings produced by this demo feed the same ANN serving path.
