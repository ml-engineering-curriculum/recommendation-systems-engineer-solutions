# exercise-04 — Cold-Start Recipe Sweep with LightFM and LLM-Embedding Bootstrap — Reference Solution

## 1. Solution overview

A production recsys has three cold-start regimes, not one:

- **User cold-start.** A new user with ≤ `N_min` interactions.
- **Item cold-start.** A new item with ≤ `N_min` observed
  interactions.
- **System cold-start.** A new surface with no history at all.

Each regime breaks a different assumption of the usual
collaborative-filtering stack. User cold-start breaks the
user-embedding lookup; item cold-start breaks the item-embedding
lookup; system cold-start breaks both. "Having a model" is not
the same as "serving in cold-start regions"; the recipe here is
about what to do when the collaborative signal is absent or
nearly absent.

The exercise deliverable is a **recipe sweep**: four comparable
configurations evaluated under the same cold-start split, with
**LightFM**'s hybrid factorisation as the content baseline and
an **LLM-embedding bootstrap** (dense text embeddings on item
titles / descriptions, or short user summaries) as the
no-interaction-history path.

Four configurations:

| # | Name | Training signal | Serving behaviour |
|---|---|---|---|
| A | LightFM warm | Interactions + item/user side features | Hybrid factorisation |
| B | LightFM hybrid | Same as A but trained to prefer side features at low interaction counts | Degrades gracefully with few interactions |
| C | LLM-embedding kNN | No training; item embeddings = LLM-embed(text) | kNN over LLM embedding space |
| D | Two-tower + LLM init | Two-tower network warm-started from LLM embeddings | Two-tower inference |

LightFM (Kula, 2015) is the reference hybrid factorisation —
it learns item and user factors that are **sums** of latent
factors plus side-feature factors, so a new item with no
interactions still has an embedding from its tags, title, or
other content features. LLM embeddings extend this when the
side features are unstructured text and the surface does not
have hand-engineered categorical tags.

Related solutions:

- [exercise-05 — popularity / selection-bias IPS](../exercise-05-popularity-and-selection-bias-debiasing-with-ips/SOLUTION.md)
  — the counterfactual estimator that makes cold-start A/B
  evaluation possible.
- Mod-104 [candidate generation and ANN retrieval](../../mod-104-candidate-generation-and-ann-retrieval/)
  — where the LLM-embedding kNN index lives.
- Mod-109 [LLM and generative recsys](../../mod-109-llm-and-generative-recsys/)
  — the LLM-as-embedding-source pattern used in configs C and D.
- Mod-110 [exercise-01 — offline metric slate](../../mod-110-evaluation-and-online-experimentation/exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md)
  — the slate the cold-start metrics live in.
- Mod-111 [exercise-05 — continuous training](../../mod-111-serving-mlops-and-continuous-training/exercise-05-continuous-training-and-backfill-safe-deploy-recipe/SOLUTION.md)
  — the pipeline that *promotes* an item out of cold-start as
  interactions accumulate.

## 2. Worked implementation

### 2.1 Dataset and split

Use a dataset with **both** item side features and a plausible
cold-start partition. `MovieLens 20M` + `IMDB plot summaries`
works for the text side; `GoodReads` with book descriptions is
another choice.

The split is the load-bearing step:

- **Item cold-start split.** Hold out 10 % of items such that
  none of their interactions appear in training. Evaluate on
  user × held-out-item pairs; the model has never seen the
  item during training.
- **User cold-start split.** Hold out 10 % of users similarly;
  their interactions never appear in training.
- **Warm split (control).** The usual random held-out
  interactions on users and items both present in training.

The three splits produce three evaluation sets from the same
underlying dataset. Reporting a single "HR@10 on test" number
without naming the split is the bug the exercise is designed to
reveal.

### 2.2 Configuration A and B — LightFM

```python
# coldstart/lightfm_config.py
from lightfm import LightFM
from lightfm.data import Dataset
import numpy as np


def build_lightfm(train_interactions, item_features, user_features, loss="warp") -> LightFM:
    """LightFM with WARP loss (ranking objective)."""
    model = LightFM(no_components=64, loss=loss, learning_rate=0.05, random_state=42)
    model.fit(
        train_interactions,
        item_features=item_features,
        user_features=user_features,
        epochs=30,
        num_threads=4,
    )
    return model


def predict_scores(model: LightFM, user_ids, item_ids, item_features, user_features) -> np.ndarray:
    """Vectorised prediction over a (user, candidate items) grid."""
    return model.predict(
        user_ids=user_ids,
        item_ids=item_ids,
        item_features=item_features,
        user_features=user_features,
    )
```

Difference between A and B is the **training schedule, not the
architecture**:

- **A: "warm"** — train with the standard WARP loss on all
  interactions; evaluate on cold-start items by using their side
  features at inference. This is the default hybrid behaviour.
- **B: "hybrid-tuned"** — train with an epoch schedule that
  weights side features more heavily (one approach: initialise
  with side-features-only for the first 5 epochs, then unfreeze
  the latent factors). The side-feature pathway is the only
  signal available for cold items; this schedule makes sure it
  is well-trained.

In practice the paper-aligned way to implement B is to set
`item_features` such that the item-identity feature is either
masked or down-weighted during a portion of training; the
reference solution below pins this choice in the sweep config so
submitters can follow or deviate.

### 2.3 Configuration C — LLM-embedding kNN

```python
# coldstart/llm_knn.py
from __future__ import annotations
import numpy as np


def embed_items_with_llm(item_texts: list[str], embed_fn) -> np.ndarray:
    """embed_fn: text -> 1D np.ndarray (unit-norm). Any reasonable
    embedding model is acceptable; the choice is declared in the
    config. Open-weight options are documented in Mod-109.
    """
    mat = np.stack([embed_fn(t) for t in item_texts], axis=0)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9
    return mat


def build_user_centroid(user_history_ids: list[int], item_emb: np.ndarray) -> np.ndarray:
    """User representation: mean of consumed items' embeddings.

    For cold users, user_history_ids is short; this still produces
    a reasonable centroid as long as there is ≥ 1 interaction.
    """
    if not user_history_ids:
        return np.zeros(item_emb.shape[1], dtype=item_emb.dtype)
    u = item_emb[user_history_ids].mean(axis=0)
    u /= np.linalg.norm(u) + 1e-9
    return u


def llm_knn_score(user_vec: np.ndarray, item_emb: np.ndarray) -> np.ndarray:
    return item_emb @ user_vec
```

Config C is a **no-training** path. It works for item cold-start
by construction (an embedding is produced from the item's text
at indexing time), and for user cold-start as long as the user
has at least one interaction.

For **true-cold users** (no interactions at all), the user vector
is a zero vector and config C degrades to serving popularity;
the recipe must name this fallback.

### 2.4 Configuration D — Two-tower with LLM init

```python
# coldstart/two_tower.py
from __future__ import annotations
import torch
from torch import nn


class TwoTower(nn.Module):
    """A minimal two-tower retrieval model.

    The item tower is initialised from the LLM embedding matrix
    (pre-computed) and fine-tuned on interactions. The user tower
    is a simple MLP over user features. The point is to combine
    the inductive bias of the LLM embedding (good at cold items)
    with the discriminative power of a learned model (good as
    interactions accumulate).
    """

    def __init__(self, n_users: int, item_emb_init: torch.Tensor, d_user_feat: int, d: int = 128):
        super().__init__()
        self.item_emb = nn.Embedding.from_pretrained(item_emb_init, freeze=False)
        self.item_proj = nn.Linear(item_emb_init.shape[1], d)
        self.user_mlp = nn.Sequential(
            nn.Linear(d_user_feat, d * 2),
            nn.ReLU(),
            nn.Linear(d * 2, d),
        )

    def item_vec(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self.item_proj(self.item_emb(item_ids))

    def user_vec(self, user_feat: torch.Tensor) -> torch.Tensor:
        return self.user_mlp(user_feat)

    def forward(self, user_feat, pos_item, neg_items):
        u = self.user_vec(user_feat)                   # (B, D)
        p = self.item_vec(pos_item)                    # (B, D)
        n = self.item_vec(neg_items)                   # (B, K_neg, D)
        pos_score = (u * p).sum(dim=-1)                # (B,)
        neg_score = torch.einsum("bd,bkd->bk", u, n)   # (B, K_neg)
        # Sampled-softmax loss
        logits = torch.cat([pos_score.unsqueeze(1), neg_score], dim=1)
        target = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        return nn.functional.cross_entropy(logits, target)
```

The crucial detail is the initialisation: the item embedding
layer is **loaded from the LLM embedding matrix** (`embed_items_with_llm`
output above) and unfrozen. This gives the model a good starting
point for items with few interactions and lets interactions
refine the embedding as they arrive.

### 2.5 Evaluation protocol

Across the three splits (item cold, user cold, warm), report:

- **HR@10 (hit rate).** `|S ∩ G| > 0` over held-out positive `G`.
- **NDCG@10.** Position-sensitive utility.
- **Catalogue coverage@10.** `|∪_u S_u| / |items|` — a diversity
  / exposure sanity check (a cold-start path that only ever
  returns 50 items has a visible coverage collapse).
- **"Promotion time"** (new metric specific to cold-start).
  Average number of interactions an item needs before the cold
  model and the warm model agree on its top-K ranking. A lower
  number means cold → warm transitions faster.

The deliverable is a table like:

| Config | Item-cold HR@10 | User-cold HR@10 | Warm HR@10 | Coverage@10 | Promotion time |
|---|---|---|---|---|---|
| A: LightFM warm | … | … | … | … | … |
| B: LightFM hybrid | … | … | … | … | … |
| C: LLM kNN | … | … | … | … | — |
| D: Two-tower + LLM init | … | … | … | … | … |

Expected qualitative pattern (not a quantitative claim about
MovieLens numerics):

- **C beats A on item-cold** because A has no signal for an
  unseen item beyond side features; C's LLM text embedding is
  the side feature.
- **A ≈ B on warm**, **B > A on cold**.
- **D is the Pareto winner** across the three splits when
  trained long enough, but has the highest serving cost.

The exercise accepts any choice of embedding model (open-weight
sentence-transformers, `nomic-embed-text`, or a hosted API), so
long as:

- The model name and version are pinned.
- The embedding dimension is reported.
- A one-sentence licence / cost note is attached.

### 2.6 Serving plan and fallbacks

A cold-start recipe is a serving decision more than a training
decision. The reference policy:

```
candidate_source =
  if   user.interactions ≥ 100:        warm_model.candidates(user)     # Config A or D warm path
  elif user.interactions in [5, 99]:   hybrid_model.candidates(user)   # Config B / D few-shot path
  elif user.interactions ≥ 1:          llm_knn.candidates(user)        # Config C warm-embedding path
  else:                                 popularity.candidates(region)  # True cold-user fallback
```

Every branch emits the same slate shape and a `cold_tier` flag
on the response so downstream telemetry and ranker calibration
know which path fired.

**Two frequent mistakes the policy must avoid:**

- Not degrading smoothly. If config D's two-tower is unavailable,
  config C is the safe degradation — not "return empty slate".
- Treating `interactions < 5` and `interactions = 0` the same.
  A user with one interaction has strictly more signal than a
  user with zero; the LLM-centroid path uses that.

### 2.7 Licence, cost, and data-handling notes for LLM embeddings

Two operational constraints that often trip reproduction:

1. **Licence.** The embedding model's licence determines whether
   you can ship its weights or must call a hosted API. A hosted
   API has latency, cost, and data-exfiltration concerns;
   open-weight models have serving cost. Decide early.
2. **PII in item text / user summaries.** Item descriptions are
   usually safe. User summaries (inferred interests) are a
   privacy-sensitive derivative of the user's history — treat as
   PII, stay out of logs, and name the retention policy. Do not
   ship user summaries through a third-party embedding API without
   a DPA.

## 3. Validation steps

1. **The three splits are actually disjoint.** Unit test: no
   held-out item appears in training interactions; no held-out
   user appears in training interactions.
2. **Config C is reproducible.** Re-embedding the same item
   catalogue with the same embedder gives the same vectors
   bit-for-bit (or within `1e-6` tolerance for floating-point
   inference).
3. **Config D converges.** Training loss decreases monotonically
   after the first few epochs; validation metrics stop improving
   at a defensible epoch (early stopping on the cold-split NDCG,
   not the warm one, is the point).
4. **"Promotion time" is well-defined.** For each cold item,
   fit the point at which its cold-model top-K and warm-model
   top-K reach Kendall τ ≥ 0.8. Report the distribution of
   promotion times, not just the mean.
5. **Fallback cascade is tested.** Kill the LLM embedding
   service in staging and confirm serving degrades to LightFM.
   Kill LightFM too and confirm serving degrades to popularity.
   The response's `cold_tier` flag must shift accordingly.
6. **Embeddings are pinned.** The LLM embedding model's name,
   version, and dimension are recorded in the release bundle
   (see Mod-111 continuous-training recipe).
7. **Evaluation is paired, not aggregated.** HR@10 differences
   across configs come with paired bootstrap CIs over users; a
   win that disappears under paired bootstrapping is not a win.
8. **The report declares its embedder's licence and PII
   handling.** A reproducible recipe without these two notes
   is not deployable.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Three splits (item-cold, user-cold, warm) | One split | Two | All three, disjoint-verified |
| LightFM warm config (A) | Not run | Run without hyperparameter record | Run + hyperparameters + seed + loss |
| LightFM hybrid-tuned config (B) | Not run | Same as A | Distinct training schedule, documented |
| LLM-embedding kNN config (C) | Not run | Embedder unnamed | Embedder pinned with version + dim + licence |
| Two-tower + LLM init (D) | Not run | Random init | Init from LLM embeddings with unfreezing policy |
| HR@10 / NDCG@10 / coverage reported | One metric | Two | All three + promotion time |
| Paired bootstrap CIs | Point estimates only | CIs over users | Paired CIs across configs |
| Serving cascade documented | None | Named | Named + staging test + `cold_tier` flag |
| PII / licence notes | None | One sentence | Both, with a retention policy for user summaries |
| Integration with continuous-training recipe | Standalone | Mentioned | Embedder version pinned in release bundle |

A reference-quality submission scores **≥ 14/20** with no zero
rows.

## 5. Common mistakes

- **Reporting "cold-start HR" without saying which cold.** Item-
  cold and user-cold are different problems with different
  winners. A model that is strong on one can be weak on the
  other.
- **Measuring cold-start on a random held-out split.** A random
  split includes items that *did* appear in training; the model
  is not actually cold. Enforce disjointness.
- **Using a stale LLM embedding.** Text embeddings are versioned
  outputs of a specific model. A subtle model update changes the
  vectors; if the index isn't rebuilt, the retrieval degrades
  silently.
- **Fine-tuning the two-tower on warm users only.** The warm-only
  gradient does not help the cold branch; include cold users in
  every batch (even if upsampled) or the two-tower reduces to
  config A.
- **Dropping fallbacks from the recipe.** The LLM embedder is
  often a third-party dependency with its own availability SLO.
  The surface must degrade to LightFM and then to popularity;
  "retrieval is a single-source" is an incident waiting to
  happen.
- **Shipping user summaries through a hosted API without a
  DPA.** A summary of a user's behaviour is a derived personal
  datum; the API provider is now a sub-processor.
- **Reporting only aggregates.** A config can win on mean HR@10
  while losing on the P90 slowest-converging items. The
  "promotion time" distribution is where cold-start lives.
- **Comparing configs with different candidate pools.** If
  config A sees 10,000 candidates and config C sees 1,000, the
  comparison is about recall of the retrieval stage, not the
  cold-start model. Normalise the candidate pool across configs.

## 6. References

- **Kula, M.** "Metadata Embeddings for User and Item Cold-start
  Recommendations." *CBRecSys 2015.* The LightFM paper: hybrid
  factorisation over interactions and side features, with the
  WARP loss used here. <https://arxiv.org/abs/1507.08439>
- **lightfm library.** Reference implementation.
  <https://making.lyst.com/lightfm/docs/home.html>
- **Covington, P., Adams, J., Sargin, E.** "Deep Neural Networks
  for YouTube Recommendations." *RecSys 2016.* The archetypal
  two-tower retrieval architecture; informs config D.
  <https://doi.org/10.1145/2959100.2959190>
- **Johnson, J., Douze, M., Jégou, H.** "Billion-Scale Similarity
  Search with GPUs." *IEEE Big Data 2019 / Faiss.* The ANN
  index behind config C's kNN serving.
  <https://arxiv.org/abs/1702.08734>
- **Sentence-Transformers / `sbert.net`.** Documentation for a
  commonly-used open-weight embedder for config C.
  <https://www.sbert.net/>
- **OWASP Machine Learning Security Top 10.** `ML05 Model Theft`
  — repeated queries to an LLM-embedding API can reconstruct
  item embeddings; rate limit. `ML04 Membership Inference
  Attack` — user summaries exposed to third-party APIs are a
  surface.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** `AML.T0024 Exfiltration via ML Inference API`
  — the cold-start embedding path is a new data-egress channel
  that must be inventoried.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** The *Map* function's
  "AI risks and benefits assessed across sociotechnical system"
  — the choice between a hosted embedder and a local one is one
  of those assessments; the decision belongs in the system
  documentation. <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-109 [LLM and generative recsys](../../mod-109-llm-and-generative-recsys/) —
  where the choice of embedder is discussed in depth.
- Mod-110 [exercise-01 — metric slate](../../mod-110-evaluation-and-online-experimentation/exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md)
  — the slate the cold-start metrics live in.
