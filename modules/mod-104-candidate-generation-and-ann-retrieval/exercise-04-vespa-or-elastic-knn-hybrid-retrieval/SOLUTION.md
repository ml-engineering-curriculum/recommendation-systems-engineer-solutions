# exercise-04 — Vespa or Elasticsearch kNN — Hybrid Lexical + Semantic Retrieval — Reference Solution

## 1. Solution overview

Standalone ANN libraries (exercise-03) index embeddings and
nothing else. **Production retrieval often needs filters, lexical
match, business rules, and semantic similarity in the same query**:
"items in the user's country, in-stock, matching `wireless
headphones noise cancelling`, semantically similar to the user's
recent interests." That composition is what
[**Vespa**](https://vespa.ai/) and
[**Elasticsearch kNN**](https://www.elastic.co/guide/en/elasticsearch/reference/current/knn-search.html)
exist for.

This exercise asks the learner to stand up one of those engines,
ingest items with both a lexical field and a dense embedding,
and produce a **hybrid retrieval endpoint** that fuses lexical
and semantic scores. The deliverable is a runnable demo and a
writeup that defends the fusion formula.

Either platform satisfies the exercise. The reference uses
**Vespa** as the detailed walkthrough because its hybrid-ranking
model is first-class (ranking expressions, phased ranking), and
calls out **Elasticsearch kNN** parity in §2.6 so a learner can
map any step across.

A reference-quality submission produces:

1. An item schema (lexical fields + a dense-vector field with HNSW
   index parameters).
2. An ingestion script that loads a public dataset (e.g.,
   [MS MARCO passages](https://microsoft.github.io/msmarco/) or
   MovieLens titles and embeddings from exercise-01).
3. A hybrid query that returns top-K candidates via **a documented
   fusion rule** (weighted sum, reciprocal-rank fusion, or a
   two-phase ranker with the embedding score as a feature).
4. An eval harness that reports Recall@K and NDCG@K against a
   lexical-only and a semantic-only baseline on the same queries.
5. A writeup defending the fusion weights and listing the three
   failure modes the author would monitor in production.

## 2. Implementation

### 2.1 Pipeline shape

```
   catalog.jsonl (id, title, body, category, country, in_stock,
                  embedding[d=64])
            │
            ▼
   ┌────────────────────────────────────────────┐
   │ Vespa / Elasticsearch index                │
   │   lexical fields → BM25 (positional index) │
   │   embedding      → HNSW ANN index          │
   │   filter fields  → attribute/column store  │
   └────────────────────────────────────────────┘
            │
            ▼
   query(text, user_embedding, country, in_stock=true):
       stage 1 (coarse):  (BM25 OR nearestNeighbor(embedding))
                          AND country==X AND in_stock
       stage 2 (fuse):    score = α·bm25 + β·cosine
                          (or RRF across two candidate lists)
       stage 3 (rerank):  ranker from mod-105 (out of scope here)
```

### 2.2 Vespa schema

```text
# schemas/item.sd
schema item {
    document item {
        field id          type string { indexing: attribute | summary }
        field title       type string { indexing: index | summary
                                       index: enable-bm25 }
        field body        type string { indexing: index | summary
                                       index: enable-bm25 }
        field category    type string { indexing: attribute | summary }
        field country     type string { indexing: attribute | summary }
        field in_stock    type bool   { indexing: attribute | summary }
        field embedding   type tensor<float>(x[64]) {
            indexing: attribute | index
            attribute {
                distance-metric: angular
            }
            index {
                hnsw {
                    max-links-per-node: 16
                    neighbors-to-explore-at-insert: 200
                }
            }
        }
    }

    fieldset default { fields: title, body }

    rank-profile hybrid inherits default {
        inputs {
            query(qvec)    tensor<float>(x[64])
            query(alpha)   double
            query(beta)    double
        }
        first-phase {
            expression: query(alpha) * bm25(title) + query(alpha) * 0.5 * bm25(body)
                        + query(beta) * closeness(field, embedding)
        }
        match-features {
            bm25(title)
            bm25(body)
            closeness(field, embedding)
        }
    }

    rank-profile semantic_only inherits default {
        inputs { query(qvec) tensor<float>(x[64]) }
        first-phase { expression: closeness(field, embedding) }
    }

    rank-profile lexical_only inherits default {
        first-phase { expression: bm25(title) + 0.5 * bm25(body) }
    }
}
```

Three things the review checks:

- **The embedding field is both `attribute` and `index`.** Without
  `index`, Vespa does exact scans; with the HNSW index declaration
  above, the ANN graph is built automatically.
- **`distance-metric: angular`** is cosine on L2-normalised
  vectors. If the embeddings from exercise-01 are not normalised,
  use `innerproduct` instead, or normalise at ingestion time.
- **BM25 is wired per-field, then summed with weights.** `title`
  carries more signal than `body`; the 2:1 default is a defensible
  starting point and gets tuned per corpus.

### 2.3 Query (YQL) — hybrid retrieval with filters

```json
{
  "yql": "select * from item where ( {targetHits: 1000} nearestNeighbor(embedding, qvec) OR userQuery() ) and country contains @country and in_stock = true",
  "query": "wireless headphones noise cancelling",
  "country": "US",
  "input.query(qvec)": "[... 64 floats ...]",
  "input.query(alpha)": 1.0,
  "input.query(beta)": 1.5,
  "ranking.profile": "hybrid",
  "hits": 100
}
```

What this query does:

1. **Coarse retrieval (OR).** Vespa's `nearestNeighbor` returns up
   to `targetHits` candidates by ANN distance; `userQuery()`
   returns candidates by BM25. The `OR` means the final candidate
   set is their union — a lexically-exact match that is
   semantically distant is still eligible.
2. **Filters applied at retrieval time, not post-hoc.**
   `country contains @country and in_stock = true` is enforced on
   the attribute store so the ANN graph only emits items that pass
   the filter. This is a core reason to use Vespa over a standalone
   ANN index: *filtered* ANN at scale without recall collapse.
3. **Ranking expression computes the fused score.** The
   `rank-profile hybrid` above is `α·bm25 + β·closeness`, with
   `closeness` = `1 / (1 + distance)`. Weights come in as query
   parameters so the fusion rule can be tuned per surface without
   re-deploying the schema.
4. **`match-features` logs the component scores** on each returned
   hit. That log is what the writeup (and the parity audit from
   mod-103 ex-05) uses to debug why one item ranked above another.

### 2.4 Fusion rules — three options with tradeoffs

| Rule | Formula | When to prefer |
|---|---|---|
| **Weighted sum** | `score = α · bm25 + β · cosine` | Scores comparable after per-component normalisation; most interpretable; easiest to tune |
| **Reciprocal Rank Fusion (RRF)** | `score = Σ_i 1 / (k + rank_i)` over lists | Component scores are *not* comparable (different scales, different domains); no tuning needed; robust |
| **Learned ranker (two-phase)** | stage-1 retrieves union; stage-2 `rank` uses BM25, cosine, filters, business features as inputs | When a labelled training set exists; what mod-105 covers in depth |

The reference uses **weighted sum with per-corpus-tuned
`α, β`** as the starting point: it is one line in the schema, one
Python script to sweep, and the writeup can reason about it
without a model artifact. RRF is the recommended fallback when the
score distributions of BM25 and cosine diverge enough that
weighted-sum feels brittle (e.g., cold-start corpora where BM25
scores are near-zero for most queries).

### 2.5 Tuning `α, β` with a held-out set

```python
# tune_fusion.py
import itertools, numpy as np, requests

queries = load_held_out_queries()        # list of {q_text, q_vec, relevant_ids}
grid = [(a, b) for a, b in itertools.product([0.5, 1.0, 1.5, 2.0], repeat=2)]

def recall_at_k(hits_ids, relevant, k):
    return len(set(hits_ids[:k]) & set(relevant)) / max(1, len(relevant))

results = []
for a, b in grid:
    rs = []
    for q in queries:
        resp = requests.post("http://vespa:8080/search/", json={
            "yql":   "select * from item where ...",
            "query": q["q_text"],
            "input.query(qvec)":  q["q_vec"],
            "input.query(alpha)": a,
            "input.query(beta)":  b,
            "ranking.profile":    "hybrid",
            "hits": 100,
        }).json()
        hits = [h["fields"]["id"] for h in resp["root"]["children"]]
        rs.append(recall_at_k(hits, q["relevant_ids"], k=100))
    results.append({"alpha": a, "beta": b, "recall_at_100": float(np.mean(rs))})
```

Report the Recall@K surface over `α, β`; the typical shape is a
ridge that lifts hybrid above either baseline, with diminishing
returns above `β / α ≈ 1.5–2.0` on text corpora. **Numbers vary by
embedding quality and corpus; the learner reports their actual
surface.**

### 2.6 Elasticsearch parity

An Elasticsearch learner implements the same pipeline with:

- A `dense_vector` mapping with `index: true` and
  `similarity: "cosine"` (ES 8.x+).
- A `knn` search clause combined with a `bool` filter clause.
- Hybrid ranking via **Reciprocal Rank Fusion** (ES 8.9+ ships
  RRF as a first-class query) or a `script_score` rank combining
  BM25 and `cosineSimilarity(...)` in a single expression.

Example (ES 8.11+ RRF):

```json
POST items/_search
{
  "retriever": {
    "rrf": {
      "retrievers": [
        { "standard": { "query": { "bool": {
            "must":   [ { "match": { "title": "wireless headphones noise cancelling" } } ],
            "filter": [ { "term": { "country": "US" } },
                        { "term": { "in_stock": true } } ] } } } },
        { "knn": { "field": "embedding", "query_vector": [ ... ], "k": 100, "num_candidates": 500,
                   "filter": [ { "term": { "country": "US" } },
                               { "term": { "in_stock": true } } ] } }
      ],
      "rank_window_size": 100,
      "rank_constant": 60
    }
  },
  "size": 100
}
```

The schema ergonomics differ, but the three load-bearing choices
(HNSW index parameters, filter-at-retrieval, fusion rule) are the
same. See the Elastic docs on
[dense_vector field mapping](https://www.elastic.co/guide/en/elasticsearch/reference/current/dense-vector.html),
[kNN search](https://www.elastic.co/guide/en/elasticsearch/reference/current/knn-search.html),
and [RRF](https://www.elastic.co/guide/en/elasticsearch/reference/current/rrf.html)
for canonical references.

### 2.7 The three choices worth defending

1. **HNSW parameters chosen once, named.** On both engines the
   HNSW defaults are reasonable but not optimal; cite the chosen
   `max-links-per-node` / `M` and
   `neighbors-to-explore-at-insert` / `ef_construction` along with
   the recall-vs-latency datapoint from exercise-03 that justified
   the choice.
2. **Filters at retrieval, not post-filter.** Applying country /
   in-stock as a post-filter over a top-K ANN result silently
   drops recall when the filter is selective (most items are
   out-of-stock, say). Both engines support
   filter-during-search; use it, and say so.
3. **Fusion rule stated with a tuning protocol.** Not "we blended
   BM25 and cosine" — the specific formula, the specific grid, the
   specific metric optimised, and the measured ridge.

### 2.8 Production failure modes to monitor

The writeup names at least three:

- **Embedding-model drift.** The query-side and the index-side
  embeddings must come from the same model version. Shipping a
  new query encoder without reindexing is the single most common
  silent recall collapse.
- **Attribute store / ANN graph drift.** In Vespa, deleting a
  document removes it from the attribute store but may linger in
  the HNSW graph until compaction. Monitor "items in ANN graph not
  in attribute store" as a parity metric.
- **Query mix shift.** If 95 % of queries are empty-text (session
  recommendations), the BM25 side contributes zero and the fusion
  degenerates to semantic-only; `α` should fall out of the mix.
  Monitor the distribution of fused scores and the share of
  queries where `bm25 = 0`.

## 3. Validation steps

1. **Document count.** `GET /document/v1/.../?...&recursive=true`
   (Vespa) or `_count` (ES) returns the expected number of items;
   assert no silent ingestion drops.
2. **Field-by-field sanity.** Fetch a known document and confirm
   `title`, `body`, `country`, and `embedding` are all populated.
3. **Embedding dim matches the query encoder.** Query the schema;
   assert `tensor<float>(x[d])` matches the two-tower `d` from
   exercise-01. A mismatch returns HTTP 400 at query time but is
   easier to catch on startup.
4. **Filter correctness.** A query with `country=XX` (a value no
   item carries) must return zero hits. A common bug is applying
   filters only post-ANN; this test catches it.
5. **Hybrid vs semantic vs lexical on the same queries.** Report
   Recall@{10, 50, 100} and NDCG@10 for all three ranking
   profiles; hybrid should match or exceed both baselines on
   mixed-intent queries.
6. **α=0 and β=0 sanity.** The hybrid profile with `α=0` must
   produce the same top-K as `semantic_only` (modulo tie-breaks).
   `β=0` → `lexical_only`. If not, the ranking expression is
   wrong.
7. **Latency under filtered retrieval.** Measure p95 for both
   `country=US, in_stock=true` and the unfiltered query. If the
   filtered variant is significantly slower, the filter is being
   applied post-ANN (misconfigured) and the index parameters need
   revisiting.
8. **Artifact separation.** The schema, ingestion script, and
   query template live in version control; the Vespa / ES cluster
   configuration is reproducible. A "manually tuned on the live
   cluster" submission fails this row.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Schema has lexical fields + dense vector with HNSW index | Dense only or lexical only | Both present, HNSW defaults | Both, with HNSW parameters chosen and defended |
| Ingestion loads a public dataset reproducibly | Ad-hoc | Loads but not reproducible | Scripted; dataset citation in writeup |
| Filters applied at retrieval, not post-hoc | Post-filter | Filter at retrieval but untested | Filter at retrieval; test with selective filter |
| Fusion rule stated and tuned | "Blended somehow" | Rule stated, no tuning | Rule stated, grid-tuned, ridge reported |
| Baselines (semantic-only, lexical-only) compared on same queries | None | One baseline | Both baselines on the same held-out set |
| Metric panel spans Recall@K and NDCG | One metric | Two | Recall@{10, 50, 100} + NDCG@10 |
| Three production failure modes documented | None | One | Embedding drift, graph/attribute drift, query-mix shift |
| Design rationale on the three choices | Unstated | One stated | HNSW params, filter-at-retrieval, fusion rule each defended |

A reference-quality submission scores **≥ 12/16** with no zero rows.

## 5. Common mistakes

- **Mismatched embedding spaces between index and query.** The
  index was built from `v1` embeddings; the query encoder shipped
  to `v2`. Recall collapses silently because the vectors are no
  longer in the same metric space. Pin the embedding model version
  on both sides of the pipeline.
- **Post-filter, not filter-at-retrieval.** The ANN step returns
  top-1000; the filter drops 950 of them; the final result set is
  effectively top-50 at much lower recall. Both engines support
  filtered search — use it.
- **Non-normalised vectors with cosine metric.** Vespa's `angular`
  and ES's `"cosine"` similarity expect unit-norm vectors.
  Un-normalised inputs still return results, just the wrong ones.
- **Fusing raw scores without per-component normalisation.** BM25
  scores for long queries are much larger than for short queries;
  cosine scores are in `[-1, 1]`. Weighted sum without a per-query
  normalisation step rewards whichever component has the larger
  numeric scale on that query. Normalise (z-score, min-max, or
  rank-based) before summing, or use RRF.
- **Fusion weights copied from a blog post.** The blog corpus is
  not your corpus. Tune `α, β` on your data and record the ridge.
- **No filter-selectivity test.** Everything looks fine until a
  rare filter value shows up in production (`country=NZ` with 0.1 %
  of the catalogue); recall then craters because the ANN found
  1000 candidates but 999 were filtered out. Test with a selective
  filter up front.
- **"We RRFed it" without picking `k` / `rank_constant`.** RRF has
  one knob; pick it and say why. ES 8.x's default `rank_constant`
  is 60 — a defensible starting point; tune downward for small
  candidate lists.
- **Ignoring the attribute-vs-graph drift mode.** Documents live
  in two places inside both engines; they go out of sync under
  bulk deletes. The writeup should mention it even if the demo
  does not reproduce it.

## 6. References

- **Vespa** — documentation hub; especially the
  [dense-vector search tutorial](https://docs.vespa.ai/en/tutorials/dense-vector-search.html),
  [HNSW index](https://docs.vespa.ai/en/approximate-nn-hnsw.html),
  and [ranking expressions](https://docs.vespa.ai/en/ranking-expressions-features.html).
  <https://vespa.ai/>
- **Elasticsearch kNN search** — official docs and the dense-vector
  field reference.
  <https://www.elastic.co/guide/en/elasticsearch/reference/current/knn-search.html>
  and <https://www.elastic.co/guide/en/elasticsearch/reference/current/dense-vector.html>
- **Elasticsearch RRF** — first-class reciprocal-rank fusion
  support. <https://www.elastic.co/guide/en/elasticsearch/reference/current/rrf.html>
- **BM25** — Robertson & Zaragoza, "The Probabilistic Relevance
  Framework: BM25 and Beyond" (2009); the lexical score Vespa and
  ES both implement. The engines' own docs link to the canonical
  references.
- **HNSW** — Malkov & Yashunin (2018); the graph index both engines
  use under the hood. Published on arXiv: <https://arxiv.org/abs/1603.09320>
- **NIST AI RMF — Govern function** — the "production failure
  modes to monitor" section is where the Govern function's logging
  and incident-response controls operationalise.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML06 AI Supply Chain Attacks** — the
  embedding-model drift failure mode is a supply-chain integrity
  concern; model-version pinning is the mitigation.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS — Initial Access: ML-Enabled Product or Service** —
  the hybrid retrieval endpoint is an attack surface; threat
  modelling belongs in the writeup. <https://atlas.mitre.org/>
- Mod-104 [exercise-01 — Two-Tower Retrieval](../exercise-01-two-tower-retrieval-with-tfrs-and-sampled-softmax/SOLUTION.md) — produces the item and query embeddings used here.
- Mod-104 [exercise-03 — ANN Sweep](../exercise-03-faiss-scann-hnsw-annoy-recall-latency-sweep/SOLUTION.md) — justifies the HNSW parameters chosen in the schema.
- Mod-103 [exercise-05 — Parity Audit](../../mod-103-features-feature-stores-and-parity/exercise-05-online-offline-parity-audit-tooling/SOLUTION.md) — the parity invariants this hybrid endpoint has to honour.
