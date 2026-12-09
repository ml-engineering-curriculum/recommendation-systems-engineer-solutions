# exercise-05 — Neural CF and the Dacrema Reproducibility Check — Reference Solution

## 1. Solution overview

This exercise asks the learner to (a) implement **Neural Collaborative
Filtering (NCF)** from He, Liao, Zhang, Nie, Hu, Chua (2017), *"Neural
Collaborative Filtering"* (WWW 2017), and (b) **reproduce the Dacrema et
al. (2019) critique** of it: *"Are We Really Making Much Progress? A
Worrying Analysis of Recent Neural Recommendation Approaches."* (RecSys
2019), and the related Rendle, Krichene, Zhang, Anderson (2020) follow-up
*"Neural Collaborative Filtering vs. Matrix Factorization Revisited."*
(RecSys 2020).

This pairing is the whole point of the exercise. NCF is a widely-cited
neural recsys baseline; Dacrema et al. and Rendle et al. (2020) together
established that, when **honestly tuned**, classical baselines (ItemKNN,
BPR-MF, ALS, SLIM) match or beat NCF on the same benchmarks. The goal
here is not to show NCF is bad — it is to internalize the *methodology*
that discovered this and make it part of the learner's default
experimental practice.

A reference-quality submission produces:

- A working NCF implementation (GMF, MLP, and NeuMF variants per the
  original paper), trained with BCE on sampled negatives.
- A re-run of the comparison using the **same split and the same
  full-item ranking metrics** against the tuned ALS (exercise-02),
  BPR-MF (exercise-03), and ItemKNN (exercise-01).
- A short writeup explaining, with references, where the original NCF
  evaluation differed from the Dacrema-era re-evaluation (sampled 100
  negatives vs full item set; weak baselines; missing hyperparameter
  tuning on baselines).

## 2. Implementation

### 2.1 NCF model variants

Per He et al. (2017):

- **GMF (Generalized Matrix Factorization)** — a dot-product-like
  component with a learned elementwise weighting:
  `y_ui = σ(h^T (p_u ⊙ q_i))`.
- **MLP** — concatenate `[p_u; q_i]` and pass through dense layers with
  ReLU activations, output via sigmoid.
- **NeuMF** — concatenate the GMF and MLP final representations and
  learn a joint output head. Supports pretraining of GMF and MLP
  separately, as in the paper.

Training uses **binary cross-entropy** with sampled negatives (the paper
uses 4 negatives per positive).

### 2.2 Reference PyTorch implementation

```python
import torch
import torch.nn as nn

class NeuMF(nn.Module):
    def __init__(self, num_users, num_items,
                 gmf_dim=16, mlp_dims=(32, 16, 8)):
        super().__init__()
        # GMF
        self.gmf_u = nn.Embedding(num_users, gmf_dim)
        self.gmf_i = nn.Embedding(num_items, gmf_dim)
        # MLP
        self.mlp_u = nn.Embedding(num_users, mlp_dims[0] // 2)
        self.mlp_i = nn.Embedding(num_items, mlp_dims[0] // 2)
        layers = []
        for a, b in zip(mlp_dims[:-1], mlp_dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(gmf_dim + mlp_dims[-1], 1)
        for emb in [self.gmf_u, self.gmf_i, self.mlp_u, self.mlp_i]:
            nn.init.normal_(emb.weight, std=0.01)

    def forward(self, u, i):
        gmf = self.gmf_u(u) * self.gmf_i(i)
        mlp_in = torch.cat([self.mlp_u(u), self.mlp_i(i)], dim=-1)
        mlp = self.mlp(mlp_in)
        return self.out(torch.cat([gmf, mlp], dim=-1)).squeeze(-1)
```

Loss:

```python
loss_fn = nn.BCEWithLogitsLoss()
# For each training positive, sample N=4 negatives per epoch.
# Train with Adam, lr=1e-3.
```

### 2.3 The two evaluation protocols

This exercise explicitly contrasts them.

**Protocol A — "paper" (sampled negatives):**

1. Hold out the last positive per user.
2. Sample 99 random items not interacted with by that user.
3. Rank the held-out positive against those 99 negatives.
4. Report HR@10 (= Recall@10 over 100 candidates) and NDCG@10.

**Protocol B — "full-item" (Dacrema et al., 2019):**

1. Hold out the last positive per user.
2. Rank the held-out positive against **every** item the user has not
   seen in training.
3. Report Recall@10 and NDCG@10.

You must run **both** and show the gap. The characteristic result Dacrema
et al. document is that the apparent advantage of NCF shrinks or
disappears under Protocol B.

### 2.4 The honest-baseline comparison

Run, on the same split and under Protocol B:

| Model | Source |
|---|---|
| ItemKNN (tuned `k`, cosine, significance weighting) | exercise-01 |
| ALS (tuned `factors`, `reg`, `alpha`) | exercise-02 |
| BPR-MF (tuned `factors`, `reg`, `lr`) | exercise-03 |
| Popularity | one-line baseline |
| NeuMF (GMF + MLP, as described) | this exercise |

All hyperparameters tuned on the **same** validation set with a
documented budget (e.g., "100 random-search trials per model, 20 epochs
each"). The budget must match across models for the comparison to mean
anything.

### 2.5 What a passing writeup contains

- A table of the five models' Protocol-A and Protocol-B metrics, side by
  side.
- An explanation of *why* Protocol A inflates HR@10: with only 100
  candidates, a model that places the positive in the top 10 is only
  outperforming 90 negatives; the task is far easier than production
  retrieval.
- Citation and summary of the Rendle et al. (2020) result that MLP
  learned similarity does not reliably beat dot product once both are
  tuned, including the implication for two-tower retrieval (mod-104).
- The learner's personal conclusion about what this means for how they
  will evaluate future models in this curriculum.

## 3. Validation steps

1. **Pretraining as in the paper is optional, but document the choice.**
   NeuMF's pretrained variant (GMF and MLP trained separately, then
   joined) outperforms end-to-end training in the original paper.
   Whichever is used must match across the comparison.
2. **Negative sampling at train time is separate from negative sampling
   at eval time.** Mixing them is a known source of confusion. Train with
   sampled negatives; **evaluate with the full item set** (Protocol B).
3. **Tune baselines as aggressively as NCF.** The point of the exercise
   is lost if NCF has had 100 trials and ItemKNN gets one. Match the
   hyperparameter budget.
4. **Freeze the test split.** Report test metrics **once** per model,
   after all tuning is complete on validation. Any form of "best test
   number across runs" invalidates the comparison.
5. **Run Protocol A as a reproducibility check against the paper, then
   discard it.** Protocol A is useful only to confirm the implementation
   roughly reproduces the published numbers. The decision metric is
   Protocol B.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| NeuMF implemented (GMF + MLP + joint head) | Only GMF or only MLP | NeuMF without pretraining documented | NeuMF with explicit pretraining decision and justification |
| Both evaluation protocols run and reported | Only Protocol A | Only Protocol B | Both, side by side |
| ≥ 3 tuned classical baselines on the same split | 0–1 baselines | 2 baselines | ItemKNN + ALS + BPR-MF + popularity |
| Hyperparameter budget equal across models | Unequal | Equal within 2× | Explicitly stated, equal |
| Writeup references Dacrema (2019) and Rendle (2020) | Neither | One | Both, with specific findings quoted or summarized |
| Learner's conclusion stated | None | Vague | Clear, actionable practice change |

A reference-quality submission scores **≥ 10/12** with no zero rows.

## 5. Common mistakes

- **"NCF is bad, so don't use neural models."** That is not the lesson.
  The lesson is that honest evaluation and tuned baselines are
  prerequisites for any claim of improvement. Deep models in mod-105 are
  fine; the discipline is the point.
- **Training on Protocol A labels.** The 99-negative sample set is for
  evaluation only. Using it during training leaks the eval structure
  into learned parameters.
- **Comparing to untuned versions of the baselines.** If your BPR-MF has
  one `lr` and one `factors`, you have not run the comparison the
  exercise asks for.
- **Using ratings-prediction metrics (RMSE) here.** NCF is a top-N
  ranking model; RMSE is not the question. Use top-N ranking metrics.
- **Skipping the full-item evaluation for runtime.** On MovieLens 1M,
  scoring every (user, unseen-item) pair is cheap. Even on 25M it is
  tractable with sparse arithmetic. Budget for it.

## 6. References

- **He, Liao, Zhang, Nie, Hu, Chua (2017).** *Neural Collaborative
  Filtering.* WWW 2017 — the original NCF paper. GMF, MLP, and NeuMF
  are defined here, along with the 99-negative sampled evaluation that
  the follow-up critiques target.
- **Dacrema, Cremonesi, Jannach (2019).** *Are We Really Making Much
  Progress? A Worrying Analysis of Recent Neural Recommendation
  Approaches.* RecSys 2019 — reruns 18 recent neural models against
  tuned classical baselines on the same splits and metrics. Documents
  the full-item vs sampled-negative gap and the "weak baseline" problem.
  A 2021 extended version appears in ACM TOIS.
- **Rendle, Krichene, Zhang, Anderson (2020).** *Neural Collaborative
  Filtering vs. Matrix Factorization Revisited.* RecSys 2020 —
  dot-product MF, properly tuned, matches or beats MLP-based NCF. Also
  argues for dot-product scoring over learned similarity in retrieval,
  with implications for the two-tower patterns in mod-104.
- **Reproducibility code.** The authors of Dacrema et al. publish code
  and configs for the comparison; <!-- needs-research: verify current
  canonical URL before linking in finalized module --> use it as a
  reference for how to structure an honest comparison repo.
- **NIST AI RMF, `MEASURE` function.** Not required reading for the
  mechanics, but the "measure rigor" principles map directly onto
  Dacrema's methodology. <https://www.nist.gov/itl/ai-risk-management-framework>
