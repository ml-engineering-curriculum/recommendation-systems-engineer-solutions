# exercise-01 — TIGER Generative Retrieval Reproduction, Small Scale — Reference Solution

## 1. Solution overview

This exercise asks the learner to reproduce **TIGER — Recommender
Systems with Generative Retrieval** (Rajput, Mehta, Singh,
Keshavan, Vardhan, Heldt, Hulikal Keshavan, Sathiamoorthy,
Khawand, Tofan, Yi, Hong, Chi; NeurIPS 2023) at small scale on a
public Amazon Reviews 5-core subset (Beauty, Sports and Outdoors,
or Toys and Games — the three datasets the paper benchmarks on).

TIGER has three load-bearing ideas and the submission must exhibit
all three — a reproduction that only shows the sequence model is
indistinguishable from BERT4Rec / SASRec:

1. **Semantic IDs via RQ-VAE.** Each item is embedded once from
   its content (title + category + brand description) using a
   frozen text encoder (the paper uses Sentence-T5-Base). A
   **Residual-Quantized VAE** then maps that embedding to a
   tuple of codebook indices `(c₁, c₂, …, c_L)` — the "semantic
   ID". RQ-VAE is the component from Zeghidour et al.
   (*SoundStream*, 2022) and Lee et al. (*Autoregressive Image
   Generation using Residual Quantization*, CVPR 2022) that
   makes this discrete code hierarchical: `c₁` carries the
   coarsest cluster, each subsequent code refines the residual.
   The paper uses `L = 4` codebooks of size `K = 256` each.
2. **Generative retrieval as seq-to-seq.** A user's interaction
   history is flattened to a sequence of semantic-ID codes
   `[c₁⁽¹⁾, c₂⁽¹⁾, …, c_L⁽¹⁾, c₁⁽²⁾, …]` and an **encoder-decoder
   Transformer** (T5-style, trained from scratch — not a pretrained
   LM) autoregressively generates the next item's `(c₁, …, c_L)`
   tuple. Retrieval at serve time is **constrained beam search**
   that only emits valid semantic-ID prefixes.
3. **Collision handling.** RQ-VAE is lossy — two different items
   can map to the same semantic ID. TIGER appends a **user-
   invariant disambiguation token** (literally "a_0", "a_1", …
   indexed by the order items with that code tuple appeared in
   the corpus) so the final ID tuple `(c₁, …, c_L, a)` is unique.
   Without this, beam search cannot produce a specific item — only
   a cluster.

The deliverable is a Python implementation that trains an RQ-VAE
on item-content embeddings, assigns semantic IDs, trains a small
encoder-decoder Transformer on user sequences of those IDs, and
reports **Recall@10** and **NDCG@10** on leave-one-out splits.
A submission that produces only a sequence model over raw item IDs
has not reproduced TIGER — it has reproduced SASRec with an
encoder-decoder head.

Related solutions:

- [mod-106 exercise-03 — SASRec](../../mod-106-sequential-and-session-recsys/exercise-03-sasrec-self-attentive-sequential-recsys/SOLUTION.md)
  is the standard self-attention sequential baseline TIGER
  compares against on the same Amazon splits.
- [mod-106 exercise-04 — BERT4Rec](../../mod-106-sequential-and-session-recsys/exercise-04-bert4rec-bidirectional-mlm-pretraining/SOLUTION.md)
  is the other sequential baseline from the TIGER paper.
- [exercise-02 — HSTU architectural read](../exercise-02-hstu-architectural-read-and-scaling-notes/SOLUTION.md)
  takes the "generative recsys" thesis to trillion-parameter
  scale with a different attention primitive.

## 2. Implementation

### 2.1 Pipeline shape

```
item_content (title, categories, brand, description)
        │
        ▼
 ┌──────────────────────────────────────────────┐
 │ Frozen text encoder (Sentence-T5-Base)       │
 │   content_text  ->  content_emb ∈ R^768      │
 └───────────────┬──────────────────────────────┘
                 ▼
 ┌──────────────────────────────────────────────┐
 │ RQ-VAE  (train once per dataset)             │
 │   encoder   : R^768 -> R^d (d=32 in paper)   │
 │   L=4 residual codebooks, each K=256 entries │
 │   decoder   : R^d  -> R^768                  │
 │   loss      : recon + β * commitment         │
 └───────────────┬──────────────────────────────┘
                 ▼
 semantic_id(item) = (c1, c2, c3, c4, a)
        │
        ▼
 user interaction log -> per-user sequence of semantic IDs
        │
        ▼
 ┌──────────────────────────────────────────────┐
 │ Encoder-decoder Transformer (from scratch)   │
 │   input  = flattened codes of history        │
 │   output = autoregressive next-item codes    │
 │   loss   = cross-entropy over code vocab     │
 └───────────────┬──────────────────────────────┘
                 ▼
 Constrained beam search @ serve
        │
        ▼
 top-K items by whole-tuple probability
```

### 2.2 Dataset contract

Public 5-core Amazon Reviews files (McAuley lab, 2014 and 2018
releases). State which release you used — the 2018 files have
different filtering and the numbers are not comparable across
releases.

```
reviews.jsonl          one row per rating event
  reviewerID (user), asin (item), unixReviewTime (ts),
  overall (ignored by TIGER — implicit feedback only)

meta.jsonl             one row per item
  asin, title, category (list), brand, description (list)
```

Preprocessing:

1. **5-core filter** on users and items, iterated to a fixed
   point.
2. **Sort each user's reviews by timestamp.** TIGER is causal.
3. **Leave-one-out split.** Last item = test, next-to-last =
   validation, earlier items = training sequence. This is the
   SASRec / BERT4Rec protocol — TIGER reuses it.
4. **Build item-content text.** Concatenate title, categories
   joined by "; ", brand, and the first sentence of description.
   State the exact template — numbers move materially with this
   choice (an item with an empty description is not the same
   item in a Sentence-T5 embedding as an item with a long one).

### 2.3 Content embeddings

```python
# content_embed.py
from sentence_transformers import SentenceTransformer

def embed_items(meta_rows, device="cuda"):
    """Embed each item's content text ONCE.
    Paper uses sentence-t5-base; MPNet / MiniLM are valid swaps
    if you state the swap."""
    model = SentenceTransformer("sentence-transformers/sentence-t5-base",
                                device=device)
    texts = [item_text(row) for row in meta_rows]
    return model.encode(texts, batch_size=64,
                        show_progress_bar=True,
                        convert_to_numpy=True,
                        normalize_embeddings=False)


def item_text(row):
    title = row.get("title", "").strip()
    cats = "; ".join(row.get("category", []) or [])
    brand = row.get("brand", "").strip()
    desc = (row.get("description") or [""])[0]
    desc = desc.split(". ")[0] if desc else ""
    return f"Title: {title}. Categories: {cats}. Brand: {brand}. {desc}"
```

Two things to pin down and state in the writeup:

- **The template.** The paper does not mandate one; a reviewer
  needs to know yours to reproduce you.
- **Normalisation.** TIGER feeds *un-normalised* embeddings into
  the RQ-VAE. L2-normalising at this step collapses the magnitude
  information the RQ-VAE wants to encode in the first codebook.

### 2.4 RQ-VAE

Residual-Quantized VAE (van den Oord et al.
*Neural Discrete Representation Learning*, NeurIPS 2017 for VQ-VAE;
Lee et al. CVPR 2022 for the residual-quantization variant).

```python
# rqvae.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class Codebook(nn.Module):
    """One codebook: K entries of dim d."""

    def __init__(self, K: int, d: int):
        super().__init__()
        self.embedding = nn.Embedding(K, d)
        nn.init.uniform_(self.embedding.weight, -1.0 / K, 1.0 / K)

    def forward(self, residual: torch.Tensor):
        # residual: [B, d]; find nearest codebook entry per row.
        # Straight-through estimator for the gradient.
        dists = (residual.pow(2).sum(dim=-1, keepdim=True)
                 - 2 * residual @ self.embedding.weight.T
                 + self.embedding.weight.pow(2).sum(dim=-1))
        idx = dists.argmin(dim=-1)                 # [B]
        quant = self.embedding(idx)                # [B, d]
        # commitment loss — pull input toward quantized vector
        commit_loss = F.mse_loss(residual, quant.detach())
        # codebook loss — pull quantized vector toward input
        code_loss = F.mse_loss(quant, residual.detach())
        quant = residual + (quant - residual).detach()   # STE
        return quant, idx, commit_loss + code_loss


class RQVAE(nn.Module):
    """L residual codebooks + MLP encoder/decoder."""

    def __init__(self, in_dim: int = 768, hidden: int = 256,
                 code_dim: int = 32, L: int = 4, K: int = 256,
                 beta: float = 0.25):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, code_dim))
        self.decoder = nn.Sequential(
            nn.Linear(code_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, in_dim))
        self.codebooks = nn.ModuleList([Codebook(K, code_dim)
                                         for _ in range(L)])
        self.beta = beta
        self.L = L

    def forward(self, x):
        # x: [B, in_dim]
        z = self.encoder(x)
        residual = z
        quants, codes, losses = [], [], []
        for cb in self.codebooks:
            q, idx, loss = cb(residual)
            quants.append(q)
            codes.append(idx)
            losses.append(loss)
            # Detach when forming the next residual. Codebook.forward
            # returns an STE-wrapped quant whose derivative w.r.t.
            # ``residual`` is the identity; subtracting it without
            # detaching would zero out d(next_residual)/d(encoder),
            # so commitment losses from levels 2..L could no longer
            # update the encoder — a silent change to the RQ training
            # objective.
            residual = residual - q.detach()
        z_q = torch.stack(quants, dim=0).sum(dim=0)
        x_hat = self.decoder(z_q)
        recon_loss = F.mse_loss(x_hat, x)
        commit_loss = torch.stack(losses).sum()
        return x_hat, codes, recon_loss + self.beta * commit_loss
```

Training details the paper calls out and a reviewer should check:

- **Code dim 32, hidden 256, L=4, K=256** for the Amazon datasets.
  These are the paper's settings; deviating is fine if you
  justify (more codebooks → longer sequences at the transformer;
  fewer codebooks → more collisions).
- **β (commitment weight) = 0.25.** Standard VQ-VAE default.
- **Train for ~20k steps** at batch 1024 with Adam (lr 1e-3,
  paper's hyperparameter). Longer training mostly moves
  reconstruction MSE and does not change downstream HR much.
- **Kill-and-restart dead codebooks.** Many RQ-VAE codes go unused
  — the paper and its follow-ups replace entries with no assigned
  input in the last N batches by a perturbation of the nearest
  used entry. Dead-code ratio should be `< 20 %` by the end of
  training; a 60 %-dead codebook destroys downstream model
  capacity because semantic IDs stop being informative.

### 2.5 Collision handling

After training, run every item through the encoder and emit its
`(c₁, …, c_L)` tuple. Count how many distinct items collide onto
the same tuple. Typical numbers on Beauty (|V| ≈ 12k) with
L=4, K=256 are `≈ 40 %` of tuples are singletons, the rest are
collisions of 2–5 items.

```python
# disambiguate.py
from collections import defaultdict

def assign_semantic_ids(codes):
    """codes: [N, L] int array. Returns [N, L+1] with per-collision
    disambiguation suffix a_i. Deterministic by item order."""
    bucket = defaultdict(list)
    for i, c in enumerate(codes):
        bucket[tuple(c.tolist())].append(i)
    out = codes.new_zeros((len(codes), codes.shape[1] + 1))
    out[:, :-1] = codes
    for tup, items in bucket.items():
        for rank, i in enumerate(items):
            out[i, -1] = rank
    return out
```

Two warnings:

- **Determinism.** The suffix depends on *order* of items. Fix the
  order (lexicographic by `asin`) and record it — a non-
  deterministic suffix destroys reproducibility between training
  and eval.
- **Suffix vocabulary.** The suffix vocab size = max collision
  depth. On Beauty that is typically `~8`; on larger corpora the
  tail is much longer. The paper caps the suffix vocab at a fixed
  size and bucketises overflow — state your cap.

### 2.6 Encoder-decoder Transformer

A small T5-style model trained from scratch on code sequences.
The paper uses **4 encoder layers + 4 decoder layers, d_model = 128,
heads = 6, d_ff = 1024** at small scale. HuggingFace
`T5ForConditionalGeneration` with `T5Config` works out of the box.

```python
# tiger_model.py
import torch
from transformers import T5Config, T5ForConditionalGeneration


SPECIALS = 2  # 0 = pad, 1 = eos; reserved below every semantic slice


def build_tiger(K: int, L: int, max_suffix: int,
                extra_specials: int = SPECIALS):
    """Vocab layout, low → high:
      [0, extra_specials)                      — reserved specials
      [extra_specials + l*K, extra_specials + (l+1)*K) — codebook l
      [extra_specials + L*K, + max_suffix)     — collision suffixes
    K = codebook size, L = number of codebooks."""
    vocab_size = extra_specials + L * K + max_suffix
    cfg = T5Config(
        vocab_size=vocab_size,
        d_model=128, d_ff=1024,
        num_layers=4, num_decoder_layers=4,
        num_heads=6, d_kv=128 // 6,
        dropout_rate=0.1,
        decoder_start_token_id=0,
        pad_token_id=0, eos_token_id=1,
    )
    return T5ForConditionalGeneration(cfg)
```

Two bookkeeping choices to get right:

- **Code offsets, with specials reserved first.** Pad (0) and EOS (1)
  must occupy the low end of the vocab. Semantic codes live ABOVE
  that reservation: codebook `l` emits IDs in
  `[extra_specials + l*K, extra_specials + (l+1)*K)`. A naive
  "codebook `l` emits IDs in `[l*K, (l+1)*K)`" layout aliases
  codebook-0 code 1 onto the EOS token — for any item whose first
  code is 1, constrained decoding terminates on the first step and
  the full `(c₁, …, c_L, a)` tuple is unreachable. Merely widening
  `vocab_size` by `extra_specials` without shifting the codes does
  not fix this; the shift has to happen at ID-assignment time.
  Codebook-level offsets also preserve what codebook position each
  token belongs to — code 17 from codebook 1 vs code 17 from
  codebook 2 are distinct tokens, as they must be.
- **History length.** Flatten the user's history to the last
  `H ≤ 20` items, each contributing `L+1 = 5` codes, so the
  encoder sees ≤ 100 tokens. Trimming at 20 items is the paper's
  default; longer histories do not meaningfully help on these
  datasets and slow training.

Training:

```python
# train_tiger.py (fragment)
for batch in loader:
    # batch.encoder_input_ids: [B, H*(L+1)]
    # batch.decoder_input_ids: [B, L+1]   (shifted-right target)
    # batch.labels          : [B, L+1]
    out = model(input_ids=batch.encoder_input_ids,
                attention_mask=batch.encoder_attention_mask,
                labels=batch.labels)
    out.loss.backward()
    opt.step(); opt.zero_grad()
```

Loss is cross-entropy over the token vocabulary at each decoder
position. There is no sampled negative — unlike SASRec, TIGER is a
*generative* model over a small discrete code space, not a
retrieval model over `|V|` items.

### 2.7 Inference: constrained beam search

A brute-force beam search over the code vocabulary can emit
*invalid* tuples (a `(c₁, c₂)` prefix that no real item realises).
TIGER constrains decoding to tuples that exist in the corpus.
Build a trie once, pass a `prefix_allowed_tokens_fn` to
HuggingFace's `generate`:

```python
# constrained_beam.py
from collections import defaultdict

def build_trie(semantic_ids):
    """semantic_ids: [N, L+1] int. Returns trie node dict."""
    root = {}
    for sid in semantic_ids:
        node = root
        for tok in sid.tolist():
            node = node.setdefault(tok, {})
        node[None] = True                # end marker
    return root


def allowed_fn(trie):
    def fn(batch_idx, input_ids):
        node = trie
        # Walk the generated tokens so far (skipping decoder start)
        for t in input_ids[1:].tolist():
            if t not in node:
                return []
            node = node[t]
        return [k for k in node.keys() if k is not None]
    return fn


# usage
gen = model.generate(input_ids=enc_input,
                     num_beams=50,
                     num_return_sequences=10,
                     prefix_allowed_tokens_fn=allowed_fn(trie),
                     max_length=L + 1 + 1)
```

Beam width `B = 50`, return top `K = 10`. Report `Recall@10` as
the fraction of test cases where the held-out item's semantic ID
is in the top-10 returned tuples.

### 2.8 Hyperparameters that matter

| Knob | Paper value | Direction if you move it |
|---|---|---|
| L (codebooks) | 4 | More L → fewer collisions, longer decode, slower |
| K (codebook size) | 256 | Larger K → fewer collisions, harder to train |
| code_dim | 32 | Larger → better recon, less compression |
| encoder/decoder layers | 4 + 4 | Fewer → underfits Beauty; more → overfits |
| d_model | 128 | 64 underfits; 256 is overkill at Beauty scale |
| history length H | ≤ 20 items | Much longer rarely helps on 5-core Amazon |
| beam width B | 50 | 10 drops Recall@10 by 2–4 points; 100 plateaus |

## 3. Validation steps

1. **RQ-VAE reconstruction MSE sanity.** On a 10 % held-out
   split of item embeddings, reconstruction MSE should be
   `< 0.02` (embeddings normalised by their RMS to ≈ unit scale).
   Higher MSE means the codes are not carrying the content —
   downstream the sequence model will underperform SASRec on
   the same embedding.
2. **Codebook utilisation.** For each of the L codebooks,
   `(codes == k).sum()` for `k = 0 … K-1` is non-zero for at
   least 80 % of the K codes after training. If a codebook has
   > 50 % dead entries, the exercise's "hierarchical semantic
   ID" claim is false — rerun with dead-code revival enabled.
3. **Collision statistics.** Compute, after assigning IDs:
   - Fraction of items that are singletons (unique
     `(c₁, …, c_L)` tuple).
   - Max collision depth (largest bucket).
   - Mean suffix index assigned.
   Report all three. Paper's Beauty numbers sit around singleton
   fraction ≈ 40 %, max depth ≈ 5–10, mean suffix ≈ 1.
4. **End-to-end retrieval.** On Amazon Beauty 5-core:
   - TIGER should match or exceed SASRec on Recall@10 and
     NDCG@10. The paper reports 5–10 % relative improvement; a
     reproduction within `±3 %` of that delta is reference
     quality.
   - TIGER's gain is much larger on **cold-start items** (items
     with fewer than 5 training interactions). Report cold-start
     Recall@10 separately — this is where the semantic-ID prior
     pays off.
5. **Constrained vs unconstrained decoding.** Report Recall@10
   under constrained beam search AND unconstrained beam search.
   Unconstrained should be strictly worse — unconstrained beams
   waste probability on tuples that correspond to no item. If
   unconstrained is better, something is wrong with the trie
   (likely: wrong offsets on codebook IDs).
6. **Determinism.** Rerun the whole pipeline (RQ-VAE training,
   ID assignment, sequence training, eval) with a fixed seed.
   Recall@10 is identical to within numerical noise
   (`< 1e-4` absolute) across two runs.
7. **Ablation: raw item IDs.** Train the same encoder-decoder
   model with `|V|` raw item token IDs (one per item, no
   semantic structure). Expect Recall@10 to drop materially
   — this is the ablation that proves the semantic ID carries
   the signal, not the decoder.
8. **Ablation: no suffix / collision disambiguation.** Train and
   evaluate without the suffix token; the model cannot choose
   between colliding items and must return a bucket. Recall@10
   under "correct if any item in the bucket is the test item"
   lets you isolate the collision loss.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Content embedding pipeline | Uses item IDs or random vectors | Embeds titles only | Full template (title + category + brand + desc), template stated |
| RQ-VAE implementation | Only one codebook / plain VQ-VAE | L=4 but no STE / commitment loss | Faithful RQ-VAE with STE, commitment β, dead-code revival |
| Codebook utilisation reported | Not reported | Reported, > 50 % dead | < 20 % dead, per-codebook histogram shown |
| Collision handling | No suffix / items can't be distinguished | Suffix assigned but non-deterministic | Deterministic suffix, collision stats reported |
| Sequence model (encoder-decoder, offsets) | Decoder-only on raw IDs | Encoder-decoder but no codebook offsets | T5-style enc-dec with per-codebook token offsets |
| Constrained beam search at inference | Unconstrained generate() | Tree constraint but trie built lazily | Precomputed trie, constrained generate with ablation vs unconstrained |
| Evaluation protocol | Random negatives / not leave-one-out | Leave-one-out, no cold-start split | Leave-one-out + cold-start-item slice + CI across seeds |
| Baseline comparison | No baseline | SASRec baseline, same split | SASRec and BERT4Rec baselines, same split and protocol |
| Reproducibility | No seed / undeclared release of Amazon data | Seed fixed, release stated | Seed + release + template + env file; two runs match to 1e-4 |
| Writeup: what semantic IDs buy you | "It works better" | Discusses collisions | Hierarchy, cold-start, constrained decoding — each tied to a number |

A reference-quality submission scores **≥ 14/20** with no zero
rows. Hitting the TIGER paper's absolute HR / NDCG numbers to the
decimal is NOT a grading criterion — the relative improvement over
SASRec on the same split, and the three load-bearing ideas being
visibly present, is what is graded.

## 5. Common mistakes

- **L2-normalising content embeddings before the RQ-VAE.** The
  RQ-VAE's first codebook typically encodes magnitude /
  category-level information; stripping it means the first code
  is approximately noise and the "hierarchical semantic ID"
  claim collapses.
- **Reusing the sentence encoder's `encode` cache across releases
  of the Amazon dataset.** The 2014 and 2018 metadata files have
  different text for the same `asin`; mixing them silently
  produces different semantic IDs for the same item depending on
  the split.
- **Training the RQ-VAE on just the training-set items.** The
  paper trains on the full catalogue. Items only in the test set
  never see the RQ-VAE encoder → their semantic ID is undefined
  at eval. Either train on all items (TIGER's choice) or run the
  encoder on test items at eval time; do not pretend that only
  training items exist.
- **Dead codes.** Without revival, up to 60 % of K can be unused.
  The model then generates from a much smaller effective vocab
  and underperforms its parameter count.
- **No codebook offsets at the sequence vocab.** If codebook 1
  and codebook 2 both emit tokens `0..K-1`, the transformer
  cannot tell which codebook position it is predicting. This is
  a silent bug — training loss looks fine, Recall@10 looks awful.
- **Unconstrained beam search.** Easy to produce "better" beams
  that correspond to no item. Always validate constrained
  decoding coverage.
- **Reporting Recall@K against a sampled-100-negatives
  evaluation.** TIGER's reported numbers are **full-ranking** —
  the test item is ranked against the entire catalogue. Sampled-
  100 inflates Recall by several points and is not directly
  comparable to the paper. State which protocol you ran.
- **Treating TIGER as a chat model.** TIGER's encoder-decoder is
  trained from scratch; it is NOT a pretrained LM and
  understands nothing about English. Prompting it, in-context
  learning, or giving it a system prompt is a category error —
  the "LLM" in the module title covers exercise-03 (P5 /
  TallRec), not this one.
- **Dropping the suffix because collisions are rare.** On Beauty,
  60 % of tuples collide. A submission that reports `Recall@10 =
  0.X` without a suffix is reporting **bucket recall**, not item
  recall — a very different (easier) metric.

## 6. References

- **Rajput, S., Mehta, N., Singh, A., Hulikal Keshavan, R.,
  Vardhan, T., Heldt, L., Hong, L., Tay, Y., Tran, V. Q.,
  Samost, J., Kula, M., Chi, E. H., Sathiamoorthy, M.**
  "Recommender Systems with Generative Retrieval." NeurIPS 2023.
  The TIGER paper. <https://arxiv.org/abs/2305.05065>
- **van den Oord, A., Vinyals, O., Kavukcuoglu, K.**
  "Neural Discrete Representation Learning." NeurIPS 2017.
  The original VQ-VAE; TIGER's quantiser is the residual variant.
  <https://arxiv.org/abs/1711.00937>
- **Lee, D., Kim, C., Kim, S., Cho, M., Han, W.-S.**
  "Autoregressive Image Generation using Residual Quantization."
  CVPR 2022. The RQ-VAE formulation.
  <https://arxiv.org/abs/2203.01941>
- **Zeghidour, N., Luebs, A., Omran, A., Skoglund, J.,
  Tagliasacchi, M.** "SoundStream: An End-to-End Neural Audio
  Codec." IEEE/ACM TASLP, 2022. Another load-bearing use of
  residual vector quantisation; often cited together with Lee et
  al. in TIGER-adjacent work.
  <https://arxiv.org/abs/2107.03312>
- **Ni, J., Li, J., McAuley, J.** "Justifying Recommendations
  using Distantly-Labeled Reviews and Fine-Grained Aspects."
  EMNLP 2019. The 2018 Amazon Reviews release the TIGER paper
  evaluates on. <https://nijianmo.github.io/amazon/index.html>
- **He, R., McAuley, J.** "Ups and Downs: Modeling the Visual
  Evolution of Fashion Trends with One-Class Collaborative
  Filtering." WWW 2016. The original 5-core protocol.
  <https://cseweb.ucsd.edu/~jmcauley/datasets.html>
- **Kang, W.-C., McAuley, J.** "Self-Attentive Sequential
  Recommendation." ICDM 2018. The SASRec baseline.
  <https://arxiv.org/abs/1808.09781>
- **Sun, F., Liu, J., Wu, J., Pei, C., Lin, X., Ou, W., Jiang,
  P.** "BERT4Rec: Sequential Recommendation with Bidirectional
  Encoder Representations from Transformer." CIKM 2019. The
  other sequential baseline. <https://arxiv.org/abs/1904.06690>
- **Raffel, C., Shazeer, N., Roberts, A., Lee, K., Narang, S.,
  Matena, M., Zhou, Y., Li, W., Liu, P. J.** "Exploring the
  Limits of Transfer Learning with a Unified Text-to-Text
  Transformer." JMLR 2020. The T5 architecture the TIGER
  encoder-decoder is modelled on. <https://arxiv.org/abs/1910.10683>
- **OWASP Machine Learning Security Top 10.** ML02 (Data
  Poisoning) and ML03 (Model Inversion) both apply: the content
  text that feeds the Sentence-T5 encoder comes from seller-
  provided metadata — a poisoned title / description changes the
  item's semantic ID and routes recommendations away from or
  into the poisoned item.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** "Poison Training Data" (AML.T0020) and
  "Evade ML Model" (AML.T0015) map to the two attack surfaces
  above (poisoned metadata, crafted histories to steer the
  generative decoder). <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** Map (identifying harm
  sources) and Measure (benchmarking against baselines) functions
  frame the evaluation protocol: full-catalogue Recall@K, cold-
  start slice, and release-stamped data lineage are measure-
  function artefacts the RMF asks for.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-104 [exercise-01 — Two-tower retrieval](../../mod-104-candidate-generation-and-ann-retrieval/exercise-01-two-tower-retrieval-with-tfrs-and-sampled-softmax/SOLUTION.md) —
  the dual-encoder / sampled-softmax baseline TIGER is designed
  to replace by generative decoding.
- Mod-106 [exercise-03 — SASRec](../../mod-106-sequential-and-session-recsys/exercise-03-sasrec-self-attentive-sequential-recsys/SOLUTION.md) —
  same datasets, same leave-one-out protocol; your TIGER numbers
  must be comparable to the SASRec numbers reported there.
