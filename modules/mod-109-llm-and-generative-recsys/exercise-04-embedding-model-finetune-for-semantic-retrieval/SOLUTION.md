# exercise-04 — Embedding Model Fine-Tune for Semantic Retrieval — Reference Solution

## 1. Solution overview

This exercise asks the learner to **fine-tune a text embedding
model on in-domain user/item pairs** so that an ANN index built
from those embeddings beats both (a) the off-the-shelf
pretrained encoder and (b) a well-tuned matrix-factorisation /
two-tower baseline for first-stage candidate generation.

The deliverable has four parts:

1. A **training set** of `(anchor, positive, hard_negative)`
   triples (or `(anchor, positive)` pairs mined from clickstream
   data) built from a public recsys dataset.
2. A **fine-tuned bi-encoder** — typically a sentence-
   transformer (`all-MiniLM-L6-v2`, `mpnet-base-v2`, `bge-small`,
   or similar) fine-tuned with **Multiple-Negatives Ranking
   Loss (MNR)** or **InfoNCE** (Oord, Li, Vinyals,
   *Representation Learning with Contrastive Predictive Coding*,
   2018; aka "contrastive loss" in modern embedding work).
3. An **ANN index** (FAISS flat and HNSW) over the fine-tuned
   item embeddings, used for first-stage retrieval over the
   full catalogue.
4. A **side-by-side evaluation** of (i) the off-the-shelf
   encoder, (ii) the fine-tuned encoder, and (iii) a classical
   two-tower baseline — Recall@100 and Recall@1000 on a
   held-out set.

The lesson behind the exercise: for recsys **retrieval**, a
semantic encoder trained with the right loss on
in-domain pairs is competitive with a classical two-tower
retriever and **excels at cold-start / zero-shot items** — items
with text metadata but no interaction history. For re-ranking,
LLM-style embedding models usually lose to a learned ranker
(covered in exercise-05 and mod-105 broadly).

Related solutions:

- [mod-104 exercise-01 — Two-tower retrieval with TFRS](../../mod-104-candidate-generation-and-ann-retrieval/exercise-01-two-tower-retrieval-with-tfrs-and-sampled-softmax/SOLUTION.md)
  is the classical baseline this exercise must beat (or
  explicably lose to) at retrieval.
- [mod-104 exercise-02 — Negatives strategy ablation](../../mod-104-candidate-generation-and-ann-retrieval/exercise-02-negatives-strategy-ablation-in-batch-vs-mixed-vs-popularity-corrected/SOLUTION.md)
  covers in-batch vs mixed-popularity sampling — reuse its
  negatives recipe here, since the contrastive loss is
  essentially the same.
- [mod-104 exercise-03 — FAISS / ScaNN / HNSW / Annoy sweep](../../mod-104-candidate-generation-and-ann-retrieval/exercise-03-faiss-scann-hnsw-annoy-recall-latency-sweep/SOLUTION.md)
  is where the ANN indexing is benchmarked in more depth. This
  exercise picks ONE index (HNSW is a defensible default) and
  reuses the recall/latency protocol.
- [exercise-05 — Hybrid pipeline](../exercise-05-hybrid-llm-feature-plus-classical-ranker-pipeline/SOLUTION.md)
  is the downstream consumer — the fine-tuned embeddings
  become a *feature* for the classical ranker.

## 2. Implementation

### 2.1 Pipeline shape

```
Public dataset
(MIND / Amazon Reviews / Goodreads / MovieLens)
        │
        ▼
┌───────────────────────────────────────────────┐
│ Pair / triplet construction                   │
│                                               │
│   anchor   = user history joined into text    │
│              OR a clicked item                │
│   positive = next-clicked / co-clicked item   │
│   hard_neg = popularity-matched non-clicked   │
│              OR mined via bi-encoder step 2   │
└──────────────────┬────────────────────────────┘
                   ▼
┌───────────────────────────────────────────────┐
│ Bi-encoder fine-tune                          │
│   backbone: sentence-transformers/all-MiniLM-L6-v2 │
│   loss    : MultipleNegativesRankingLoss      │
│             (InfoNCE across in-batch negatives)│
│   epochs  : 1–3                               │
│   lr      : 2e-5                              │
└──────────────────┬────────────────────────────┘
                   ▼
┌───────────────────────────────────────────────┐
│ Embed catalogue once                          │
│ Build ANN index (FAISS HNSW)                  │
└──────────────────┬────────────────────────────┘
                   ▼
    Retrieval @ held-out users
    Recall@K at K ∈ {10, 100, 1000}
    (same protocol as mod-104 exercises)
```

### 2.2 Dataset contract

**Pick a dataset with real item text.** The fine-tuning only pays
off when there is text to encode. Three defensible choices:

- **MIND (Microsoft News Dataset).** Each item has headline +
  abstract + category. Strong text signal, large catalogue,
  realistic user sessions. A research-grade standard for
  content-based retrieval; the original dataset paper is Wu et
  al., *MIND: A Large-scale Dataset for News Recommendation*,
  ACL 2020.
- **Amazon Reviews 5-core.** Title + categories + brand +
  description. Same split protocol as elsewhere in this module.
- **Goodreads** (Wan & McAuley, *Item Recommendation on
  Monotonic Behavior Chains*, RecSys 2018). Book title +
  description.

**Avoid pure-ID datasets** (MovieLens-1M if used as IDs only).
Fine-tuning a text encoder on `movie_42 movie_17` as "text" is a
negative example to show in the writeup, not the baseline.

**Pair / triplet construction.** Two standard recipes; the
submission should pick one and justify.

**Recipe A — session-based co-click pairs.** For each user
session, every consecutive pair `(item_t, item_{t+1})` becomes a
positive. Random items drawn from the catalogue are **negatives
in-batch** (MNR loss treats the other positives in the batch as
negatives for free). This is the Sentence-Transformers "symmetric
pair" protocol.

**Recipe B — anchor = history text, positive = next item.**
Serialise the last H items of the user's history into a short
string (e.g., `title_1 ; title_2 ; ... ; title_H`) and the
positive is the next item's text. This matches the "history
→ item" retrieval shape and is what a session-level recsys
actually serves at inference time.

```python
# pairs.py
from sentence_transformers import InputExample


def build_history_to_item_pairs(sessions, titles, H=5):
    """sessions: list[list[item_id]], titles: {item_id: str}."""
    out = []
    for seq in sessions:
        if len(seq) < 2:
            continue
        for i in range(1, len(seq)):
            hist = seq[max(0, i - H):i]
            anchor = " ; ".join(titles[j] for j in hist)
            positive = titles[seq[i]]
            out.append(InputExample(texts=[anchor, positive]))
    return out
```

### 2.3 Hard-negative mining (second-stage training)

In-batch negatives are weak — most are easy. For state-of-the-art
retrieval numbers, run a **second-stage fine-tune with mined hard
negatives**:

1. After an initial fine-tune on in-batch negatives, embed every
   item in the catalogue.
2. For each `(anchor, positive)` training pair, find the top-32
   nearest items in the catalogue using the current embeddings.
3. Filter: drop the positive itself; drop items the user has
   already interacted with (would leak test positives).
4. Sample one of the remaining top-K (K ≈ 20) as the hard
   negative for the next training round.

This is the **ColBERTv2 / E5 / BGE** recipe (Santhanam et al.
*ColBERTv2: Effective and Efficient Retrieval via Lightweight Late
Interaction*, NAACL 2022; Wang et al. *Text Embeddings by
Weakly-Supervised Contrastive Pre-training*, 2022 — the E5 paper;
Xiao et al. *C-Pack: Packaged Resources To Advance General
Chinese Embedding*, 2023 — the BGE paper). In ablations: hard
negatives lift Recall@10 by 3–6 points on dense retrieval tasks.

A learner who skips hard-negative mining can still deliver a
reference-quality submission — but must state the gap vs the
state of the art and justify (e.g., "we are training-flop
constrained, hard negatives doubled training wall clock").

### 2.4 Model & loss

```python
# train_embed.py
from sentence_transformers import SentenceTransformer, losses
from torch.utils.data import DataLoader


model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

train_loader = DataLoader(train_examples, batch_size=64, shuffle=True)
loss = losses.MultipleNegativesRankingLoss(model)

model.fit(train_objectives=[(train_loader, loss)],
          epochs=2,
          warmup_steps=int(0.1 * len(train_loader)),
          optimizer_params={"lr": 2e-5},
          show_progress_bar=True,
          output_path="./finetuned")
```

`MultipleNegativesRankingLoss` is the sentence-transformers
implementation of the symmetric InfoNCE objective: for a batch of
N positive pairs `(a_i, p_i)`, every other `p_j` for `j ≠ i`
serves as a negative for anchor `a_i`. The gradient-cheap thing
about this loss is that no explicit negatives are loaded — the
batch itself supplies them.

**Model choice.** All three defensible picks:

| Model | Params | d | Strength |
|---|---|---|---|
| `all-MiniLM-L6-v2` | 22M | 384 | Laptop fine-tune, baseline |
| `all-mpnet-base-v2` | 110M | 768 | Best English retrieval off-the-shelf |
| `BAAI/bge-small-en-v1.5` | 33M | 384 | Strong SOTA-ish, instruction-tuned |

Instruction-tuned models (BGE, E5) expect a prefix like
`"query: "` / `"passage: "`. If you use one, prepend the prefix
in both training and inference, or you lose 5+ Recall points.

### 2.5 Indexing and retrieval

Embed the catalogue once post-training, L2-normalise, build FAISS
HNSW.

```python
# build_index.py
import faiss
import numpy as np


def build_hnsw(item_embeddings: np.ndarray, m: int = 32,
               ef_construction: int = 200):
    item_embeddings = item_embeddings.astype("float32")
    faiss.normalize_L2(item_embeddings)
    d = item_embeddings.shape[1]
    index = faiss.IndexHNSWFlat(d, m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.add(item_embeddings)
    return index


def retrieve(index, user_text: str, encoder, k: int = 100,
             ef_search: int = 100):
    q = encoder.encode([user_text], normalize_embeddings=True)
    index.hnsw.efSearch = ef_search
    return index.search(q.astype("float32"), k)
```

**Metric.** Inner product with L2-normalised vectors ≡ cosine
similarity. Dot-product without normalisation makes the magnitude
of the query embedding dominate on some encoders — document that
in the writeup.

**Index parameters.** `M = 32, efConstruction = 200, efSearch =
100` are safe defaults that beat the brute-force Recall by < 1
point at 10–50x speedup. Full sweep is covered in
[mod-104 exercise-03](../../mod-104-candidate-generation-and-ann-retrieval/exercise-03-faiss-scann-hnsw-annoy-recall-latency-sweep/SOLUTION.md).

### 2.6 Evaluation

Leave-one-out per user (last item = test). For each test case:

1. Build `anchor` from the user's history (same template as
   training).
2. Retrieve top-K items by ANN.
3. Count a hit if the held-out item is in the top-K.

Metrics:

- **Recall@K** at K ∈ {10, 100, 1000}.
- **NDCG@10** for fine-grained ranking quality.
- **Coverage@K** — how many distinct catalogue items appear
  across all users' top-K retrievals (anti-popularity-collapse
  diagnostic).

Report all three for all three models:

| Model | Recall@10 | Recall@100 | Recall@1000 | NDCG@10 | Coverage@100 |
|---|---|---|---|---|---|
| Off-the-shelf MiniLM | ... | ... | ... | ... | ... |
| Fine-tuned MiniLM | ... | ... | ... | ... | ... |
| Two-tower (mod-104) | ... | ... | ... | ... | ... |

**Cold-start slice.** The main place a fine-tuned text encoder
pays off: items with `< 5` training interactions. Report the
table above sliced to the cold-start subset. The fine-tuned
encoder's lead is typically largest here.

## 3. Validation steps

1. **Positives are real co-clicks, not leaks.** Dump 20 random
   `(anchor, positive)` training pairs and inspect. Positive
   must NOT be the held-out test item for that user — or you
   are training on the test set.
2. **No test items in in-batch negatives.** Verify that the
   batch sampler cannot draw a user's test item as an in-batch
   positive (which would make it a negative for another user
   whose test item is the same). Low-probability on big
   catalogues, but always audit for small datasets.
3. **Normalisation parity.** The encoder's output at training
   time, at indexing time, and at query time must be normalised
   consistently. `normalize_embeddings=True` on BOTH `fit`'s
   dataloader output AND the `encode` call used for indexing.
   An unnormalised side silently halves Recall.
4. **Instruction prefix parity (BGE / E5).** If you use an
   instruction-tuned backbone, the prefix must be applied both
   in training examples and in inference. A diff of the first
   training batch's string vs the first query at eval time
   should match template.
5. **Recall@1000 is the ANN ceiling.** Compute Recall@1000 with
   FAISS brute-force and with HNSW. HNSW should be within
   1 point at `efSearch=100`. If it is not, the index is
   mis-configured or the embeddings are not normalised.
6. **Out-of-vocabulary / UTF-8.** Spot-check items with non-
   ASCII text. The tokenizer should produce non-empty tokens
   for them. Items with empty tokens are embedded to the
   same vector and will collide at retrieval; drop them or fix
   the text.
7. **Comparison on the same split.** Same leave-one-out split
   as the two-tower baseline. Same metrics. Same seed. Diff
   the data splits by file hash — do not trust that two
   pipelines constructed splits identically.
8. **Cold-start slice reported.** Separate table / plot for the
   `< 5 interactions` slice. If the fine-tuned encoder does NOT
   win here, something is wrong with the pair construction
   (likely: only hot-item users have pairs in the training
   set).
9. **Latency and cost.** Per-query encode-then-ANN latency at
   p50 / p99. Embedding cost at index build. These matter for
   mod-111 planning.
10. **Determinism within numerical noise.** Two fine-tune runs
    with the same seed give Recall@10 within `0.3 points`.
    MNR with in-batch negatives is noisy — if the drift is
    larger than that, you have not seeded the data loader.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Dataset has real item text | IDs only | Title only | Title + categories + description (or MIND abstract) |
| Pair construction documented and leak-free | Random pairs | Clickstream pairs, leak risk unchecked | Session-chained pairs, test items excluded |
| Hard-negative mining | None | Random "harder" negatives | Second-stage mined top-K negatives, ablation |
| Loss / backbone justified | Picks one without explanation | Backbone named, loss not justified | Backbone + loss + instruction-prefix decision all justified |
| Index built and tuned | Brute-force only | HNSW with defaults | HNSW with M / ef parameters stated; brute-force reference |
| Full-catalogue Recall@K reported | Sampled-100 | Full-catalogue K=100 only | Full-catalogue K=10/100/1000 across all three models |
| Two-tower comparison on same split | Different split | Same split, different eval | Same split, same leave-one-out, same metrics |
| Cold-start slice | Not reported | Cold-start Recall@100 only | Cold-start Recall@10/100 + lift vs two-tower |
| Normalisation parity audit | Not done | Done once at eval | Verified at train, index, query — all consistent |
| Latency / cost measured | Not measured | p50 only | p50 + p99 + per-request cost estimate |

A reference-quality submission scores **≥ 14/20** with no zero
rows.

## 5. Common mistakes

- **Using the dataset's title field only, ignoring category
  and description.** The encoder has very little to learn from
  titles alone — many Amazon items share a near-identical title
  (SKU variants). The encoder collapses them to the same
  vector; Recall@10 looks random.
- **Random negatives at training, brute-force at eval, then
  claiming a Recall win.** The in-batch random negatives are
  weak; most positives beat them trivially, inflating training
  signal. Hard negatives are what makes the encoder
  discriminative.
- **Normalisation only at eval.** The encoder may be trained
  with un-normalised embeddings and then evaluated with
  normalised — the loss is not even approximately the inner-
  product it looks like. Normalise at BOTH ends.
- **Comparing fine-tuned encoder to two-tower on different
  splits.** The two numbers are then noise.
- **Using the pretrained encoder's eval numbers as published
  by the author's benchmark.** Those benchmarks (MTEB, BEIR)
  are generic-retrieval benchmarks, not recsys retrieval. A
  high MTEB score does not imply a high recsys Recall@K;
  measure on your dataset.
- **Not deduplicating training pairs.** Users with long
  sessions produce many redundant `(item_t, item_{t+1})`
  pairs; the resulting training set over-weights heavy users
  and pulls the encoder toward their taste. Dedup or
  subsample.
- **Ignoring the ANN index at eval.** Reporting brute-force
  Recall and pretending it is served Recall. The serving
  index is HNSW / IVF-PQ in reality; measure both.
- **Treating the fine-tuned embedding as a replacement for a
  ranker.** This exercise is about retrieval. Ranking a 10-
  candidate slate by cosine similarity is not the ranker
  story — see mod-105 (deep ranking) and exercise-05 (hybrid
  LLM-feature ranker).
- **Fine-tuning on positives that are actually user
  impressions, not clicks.** If your data source has
  impression / click signals, use clicks. Otherwise the
  positive is "the system served it" — tautological.
- **Treating instruction-tuned backbones like plain
  backbones.** BGE / E5 expect `"query: "` / `"passage: "` or
  similar prefixes. Dropping the prefix silently drops 5+
  Recall points and the bug is invisible in the training
  loss.

## 6. References

- **Reimers, N., Gurevych, I.** "Sentence-BERT: Sentence
  Embeddings using Siamese BERT-Networks." EMNLP-IJCNLP 2019.
  The bi-encoder pretraining recipe the sentence-transformers
  library is built on. <https://arxiv.org/abs/1908.10084>
- **Oord, A. v. d., Li, Y., Vinyals, O.** "Representation
  Learning with Contrastive Predictive Coding." 2018. The
  InfoNCE / NT-Xent loss family.
  <https://arxiv.org/abs/1807.03748>
- **Henderson, M., Al-Rfou, R., Strope, B., Sung, Y.-H.,
  Lukács, L., Guo, R., Kumar, S., Miklos, B., Kurzweil, R.**
  "Efficient Natural Language Response Suggestion for Smart
  Reply." 2017. The original "in-batch negatives for
  retrieval" pattern that sentence-transformers' MNR
  implements. <https://arxiv.org/abs/1705.00652>
- **Karpukhin, V., Oğuz, B., Min, S., Lewis, P., Wu, L.,
  Edunov, S., Chen, D., Yih, W.-t.** "Dense Passage Retrieval
  for Open-Domain Question Answering." EMNLP 2020. The DPR
  paper — hard negatives + in-batch pattern that recsys
  retrieval borrows directly.
  <https://arxiv.org/abs/2004.04906>
- **Santhanam, K., Khattab, O., Saad-Falcon, J., Potts, C.,
  Zaharia, M.** "ColBERTv2: Effective and Efficient Retrieval
  via Lightweight Late Interaction." NAACL 2022. Hard-negative
  mining + distillation pattern.
  <https://arxiv.org/abs/2112.01488>
- **Wang, L., Yang, N., Huang, X., Yang, L., Majumder, R.,
  Wei, F.** "Text Embeddings by Weakly-Supervised Contrastive
  Pre-training." 2022. The E5 training recipe.
  <https://arxiv.org/abs/2212.03533>
- **Xiao, S., Liu, Z., Zhang, P., Muennighoff, N.** "C-Pack:
  Packaged Resources To Advance General Chinese Embedding."
  2023. The BGE family — public SOTA bi-encoders used as
  backbone candidates. <https://arxiv.org/abs/2309.07597>
- **Johnson, J., Douze, M., Jégou, H.** "Billion-scale
  similarity search with GPUs." IEEE Transactions on Big Data,
  2019. FAISS. <https://arxiv.org/abs/1702.08734>
- **Malkov, Y. A., Yashunin, D. A.** "Efficient and robust
  approximate nearest neighbor search using Hierarchical
  Navigable Small World graphs." IEEE TPAMI, 2018. HNSW.
  <https://arxiv.org/abs/1603.09320>
- **Wu, F., Qiao, Y., Chen, J.-H., Wu, C., Qi, T., Lian, J.,
  Liu, D., Xie, X., Gao, J., Wu, W., Zhou, M.** "MIND: A
  Large-scale Dataset for News Recommendation." ACL 2020.
  Reference dataset for content-based retrieval.
  <https://aclanthology.org/2020.acl-main.331/>
- **Thakur, N., Reimers, N., Rücklé, A., Srivastava, A.,
  Gurevych, I.** "BEIR: A Heterogeneous Benchmark for Zero-
  shot Evaluation of Information Retrieval Models." NeurIPS
  2021. Benchmark used to pre-rank off-the-shelf encoder
  candidates. <https://arxiv.org/abs/2104.08663>
- **Muennighoff, N., Tazi, N., Magne, L., Reimers, N.**
  "MTEB: Massive Text Embedding Benchmark." EACL 2023. For
  picking a backbone — but remember MTEB numbers don't
  transfer 1:1 to recsys retrieval.
  <https://arxiv.org/abs/2210.07316>
- **OWASP Machine Learning Security Top 10.** ML01 (Input
  Manipulation) — malicious item descriptions can poison the
  text that feeds the encoder; ML02 (Data Poisoning) — the
  pair-construction step is downstream of any poisoned data.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** "Poison Training Data" (AML.T0020)
  applies: an attacker who can insert items with crafted
  descriptions can steer retrieval results toward them.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** Measure —
  recall-at-K must be measured against the deployed index, not
  only brute-force; Govern — ownership of the embedding
  retraining cadence sits with the retrieval team and must
  have a documented rollback path.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-104 [exercise-01 — Two-tower retrieval](../../mod-104-candidate-generation-and-ann-retrieval/exercise-01-two-tower-retrieval-with-tfrs-and-sampled-softmax/SOLUTION.md) —
  non-LLM retrieval baseline this exercise must match on same
  split.
- Mod-104 [exercise-03 — FAISS / HNSW sweep](../../mod-104-candidate-generation-and-ann-retrieval/exercise-03-faiss-scann-hnsw-annoy-recall-latency-sweep/SOLUTION.md) —
  deeper ANN index tuning; reuse its recall/latency protocol.
- Mod-109 [exercise-05 — hybrid LLM-feature ranker](../exercise-05-hybrid-llm-feature-plus-classical-ranker-pipeline/SOLUTION.md) —
  the downstream ranker that consumes these embeddings as a
  feature.
