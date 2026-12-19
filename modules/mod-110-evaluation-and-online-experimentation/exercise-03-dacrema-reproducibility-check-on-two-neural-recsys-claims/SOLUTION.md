# exercise-03 — Dacrema Reproducibility Check on Two Neural Recsys Claims — Reference Solution

## 1. Solution overview

Dacrema, Cremonesi, and Jannach's RecSys 2019 paper
**"Are We Really Making Much Progress? A Worrying Analysis of
Recent Neural Recommendation Approaches"** (and its *ACM TOIS*
2021 extension, *"A Troubling Analysis of Reproducibility and
Progress in Recommender Systems Research,"* Ferrari Dacrema,
Boglio, Cremonesi, Jannach) attempted to reproduce 18 recent
neural recommender results and found that 11 of 18 could not be
reproduced at all, and of the 7 that could be reproduced, 6 were
beaten by **well-tuned classical baselines** (ItemKNN, SLIM,
P^3-α, matrix-factorization variants). The paper does not claim
neural methods are useless; it claims the *evidence of
improvement* over classical baselines in the published papers was
not well-supported.

This exercise asks the learner to pick **two** of those
unreproduced claims, attempt to reproduce them end-to-end
(including the baselines), and write a short report. The point is
the *discipline*, not the specific papers — a learner who
reproduces one neural method cleanly and finds a classical
baseline matching or beating it has met the bar. Two claims that
appear in the 2021 TOIS paper and are feasible on a single GPU in
a few hours:

- **NCF** (He et al., WWW 2017, *Neural Collaborative Filtering*)
  — Dacrema shows that a carefully tuned ItemKNN baseline matches
  or beats NCF on MovieLens-1M and Pinterest with the same splits.
- **CDAE** (Wu et al., WSDM 2016, *Collaborative Denoising Auto-
  Encoders for Top-N Recommender Systems*) — similar story on the
  MovieLens datasets.

(Other candidate claims on the list include SpectralCF, NAIS,
MultiVAE, NeuRec, and ConvNCF. Any two are valid — state which
two and why.)

A reference-quality submission produces:

1. A **replication spec** per claim: dataset, split, filters,
   sampled-vs-full metric choice, hyperparameter grid, random
   seed schedule. This is written *before* the reproduction run.
2. **Numbers for the original neural method, the paper's
   reported numbers, and the tuned classical baseline**, all on
   the same split with identical candidate pools and metric
   definitions, each with a CI.
3. A **short writeup** (≤ 2 pages) that assigns one of three
   verdicts per claim: *Reproduces*, *Reproduces but baseline
   matches*, or *Does not reproduce*. Verdict must be tied to a
   specific numerical criterion decided in step 1.
4. A **threats-to-reproducibility checklist** that pre-registers
   what the author expects might differ (code release,
   hyperparameter search budget, test split, metric variant).

The exercise is deliberately a **design-plus-engineering**
exercise: the harder part is specifying what counts as a valid
reproduction, before running anything, so that a "reproduction
failed" verdict is defensible and not a post-hoc rationalisation.

Related solutions:

- [exercise-02 — Krichene-Rendle sampled metrics](../exercise-02-krichene-rendle-sampled-metrics-replication/SOLUTION.md)
  — the sampled-100 evaluation failure mode is one of the main
  reasons Dacrema results don't reproduce.
- [exercise-01 — metric slate](../exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md)
  — the metric slate the reproductions must report against.

## 2. Worked implementation

### 2.1 Replication spec template

The spec is the primary deliverable. For each of the two claims,
fill in the following *before* training anything:

```
# repro_spec_NCF.md

Claim under test
----------------
"NCF (He et al. 2017) outperforms matrix-factorization baselines on
 MovieLens-1M and Pinterest at HR@10 and NDCG@10 under leave-one-out
 evaluation with 100 sampled negatives."

Reproduction target numbers (from the original paper, Table 2)
-------------------------------------------------------------
MovieLens-1M:   NeuMF HR@10 = 0.730, NDCG@10 = 0.447
Pinterest:      NeuMF HR@10 = 0.880, NDCG@10 = 0.551

Datasets
--------
MovieLens-1M: GroupLens 2003 release; 5-core (iterated); implicit
feedback via rating >= 1 (NCF's convention; BPR uses rating >= 4).
Pinterest: Geng et al. 2015 release; thresholded as per He 2017
Appendix A.3.

Splits
------
Leave-one-out per user; last positive is test, next-to-last is val.

Evaluation
----------
NCF's original protocol: sample 100 negatives per test positive,
rank the positive among them, HR@10 / NDCG@10. We will *also*
report full-ranking HR@10 / NDCG@10 (see exercise-02), because
Krichene-Rendle 2020 shows the sampled metric is inconsistent.

Baselines to compare against (Dacrema 2019 Table 3)
--------------------------------------------------
- Random (sanity)
- Most-popular (POP)
- ItemKNN with cosine similarity, tuned K in {5, 10, 20, ..., 500},
  with shrinkage and L2 normalisation (Dacrema's "ItemKNN
  (cosine)" — code at <https://github.com/MaurizioFD/RecSys2019_DeepLearning_Evaluation>)
- SLIM with ElasticNet (Dacrema's SLIMElastic)
- P^3-alpha (Cooper et al. 2014; one-line random walk baseline)
- MultiVAE (Liang et al. 2018) as a strong neural ceiling

Hyperparameter search budget
----------------------------
For each baseline: 50 trials with Bayesian optimization over the
paper's grid. Validation = HR@10 on val set. Early-stop on patience 5.
We will NOT grant the baselines more trials than we grant NCF (= 50).

Random seed schedule
--------------------
5 seeds per method (0, 1, 2, 3, 4). Report mean and bootstrap CI.

Decision rule
-------------
"Reproduces" = our NCF HR@10 within 2 % absolute of 0.730.
"Baseline matches" = at least one baseline's mean HR@10 is within
                     its bootstrap CI of NCF's mean HR@10 at both sampled
                     and full-ranking metrics.
"Does not reproduce" = any failure to run end-to-end OR our NCF
                       HR@10 > 5 % absolute below the paper's reported
                       value even with the published hyperparameters.
```

The spec is what prevents "I'll know it when I see it" judgments
at results time. It is reviewed and frozen before any training
run.

### 2.2 Dataset loaders (paper fidelity)

```python
# data/movielens.py
import pandas as pd
import numpy as np


def load_ml1m(path, implicit_threshold: int = 1,
              min_user_count: int = 5, min_item_count: int = 5):
    """MovieLens-1M (GroupLens 2003 release).

    For NCF-style reproduction, use implicit_threshold=1 (any rating
    is a positive). For BPR-style, use 4. State the choice.
    """
    df = pd.read_csv(path, sep="::", engine="python",
                     names=["user", "item", "rating", "ts"])
    df = df[df.rating >= implicit_threshold]
    # Iterated 5-core filter
    while True:
        u_counts = df.user.value_counts()
        df = df[df.user.isin(u_counts[u_counts >= min_user_count].index)]
        i_counts = df.item.value_counts()
        df = df[df.item.isin(i_counts[i_counts >= min_item_count].index)]
        if (df.user.value_counts().min() >= min_user_count
                and df.item.value_counts().min() >= min_item_count):
            break
    return df.reset_index(drop=True)


def leave_one_out(df):
    df = df.sort_values(["user", "ts"])
    df["rank"] = df.groupby("user").cumcount(ascending=False)
    test = df[df["rank"] == 0]
    val = df[df["rank"] == 1]
    train = df[df["rank"] >= 2]
    return train, val, test
```

Three correctness tripwires, each a reason Dacrema results
previously failed to reproduce for external attempts:

- **Implicit threshold.** NCF's paper uses *rating ≥ 1* (any
  rating is a positive). BPR / most follow-ups use *rating ≥ 4*.
  Mixing them produces different test items and non-comparable
  numbers.
- **5-core iteration.** A single pass of 5-core is not idempotent
  — removing users can leave items with < 5 ratings, and vice
  versa. Iterate to a fixed point. The paper does; quick one-pass
  implementations do not.
- **Timestamp order for leave-one-out.** Sort stably within user
  (stable sort matters if timestamps collide at second resolution,
  which they do in ML-1M). Random leave-one-out gives a different
  test set and different numbers.

### 2.3 Baselines (the real work)

The Dacrema 2019 code repository (`RecSys2019_DeepLearning_Evaluation`
by Maurizio Ferrari Dacrema, on GitHub under MIT license) ships
production-quality implementations of the classical baselines.
Use them directly — do not re-implement, because the reproduction
is specifically against *their* tuned versions.

```python
# baselines/itemknn.py (sketch; use Dacrema's code for the real run)
from scipy.sparse import csr_matrix


def itemknn_cosine(train_coo, K: int = 100, shrinkage: int = 0,
                   normalize: bool = True):
    """Classical ItemKNN with cosine similarity. See Deshpande &
    Karypis 2004 (TOIS) for the original formulation.

    Not a from-scratch implementation for the reproduction — use
    Dacrema's tuned version; this sketch exists only to document
    the hyperparameters.
    """
    X = train_coo.T @ train_coo        # item x item cooccurrence
    if shrinkage:
        X.data = X.data / (X.data + shrinkage)
    if normalize:
        norms = np.sqrt(X.diagonal())
        X = X.multiply(1.0 / (np.outer(norms, norms) + 1e-9))
    # Keep top-K per column
    ...
    return X
```

The baselines must be *tuned* on the validation set with the same
search budget as the neural method. This is what Dacrema's paper
does and what previous "we tried the baseline" dismissals in
neural recsys papers did not do (the paper's Section 4 table
compares *reported* baseline numbers in the original papers to
*tuned* baseline numbers; the deltas are large).

### 2.4 The neural method

Use the author's published code if available. For NCF:
`hexiangnan/neural_collaborative_filtering` on GitHub (the author's
reference TensorFlow 1 implementation) or a well-maintained
PyTorch port. Dacrema's 2019 artifact includes PyTorch ports with
identical hyperparameters, which is the canonical thing to
reproduce.

```python
# neural/ncf.py — invoke Dacrema's packaged implementation
from RecSys2019.NeuMF import NeuMF   # placeholder import path

def run_ncf(train, val, test, config):
    model = NeuMF(n_users=train.user.nunique(),
                  n_items=train.item.nunique(),
                  mf_dim=config.mf_dim,
                  mlp_layers=config.mlp_layers,
                  dropout=config.dropout)
    model.fit(train, val=val, epochs=config.epochs,
              batch_size=config.batch_size, lr=config.lr)
    return model
```

Two reproducibility notes:

- **Seed every source of randomness.** `numpy`, `torch`,
  `torch.cuda`, and `random`. Set
  `torch.backends.cudnn.deterministic = True`. Without this, GPU
  non-determinism alone moves HR@10 by 0.5 - 1 absolute point on
  ML-1M.
- **Report the environment.** Python version, framework version,
  CUDA version, GPU model. A reproduction on different hardware
  with different CUDA is not expected to match to the decimal.

### 2.5 Evaluation on the stated protocol

Reuse the metric slate from
[exercise-01](../exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md)
and the sampled-vs-full comparison from
[exercise-02](../exercise-02-krichene-rendle-sampled-metrics-replication/SOLUTION.md).
Report both sampled HR@10 (because that is what the original paper
reports) and full HR@10 (because Krichene-Rendle 2020 shows the
sampled number is unreliable for ordering).

```
Claim: NCF > MF on ML-1M at HR@10 (He 2017 Table 2)
                                 (paper)   (reproduced)
Method         |  Sampled HR@10  |  Sampled HR@10  |   Full HR@10
--------------:|:---------------:|:---------------:|:-----------------:
NCF (NeuMF)    |      0.730      | 0.712 (± 0.005) | 0.142 (± 0.004)
ItemKNN (tuned)|        —        | 0.724 (± 0.004) | 0.147 (± 0.003)
SLIM (tuned)   |        —        | 0.729 (± 0.004) | 0.151 (± 0.003)
POP            |        —        | 0.454 (± 0.006) | 0.051 (± 0.002)
```

(The numbers above are the *shape* Dacrema reports, not a target
to hit to the decimal.)

Reading this table:

- NCF *reproduces* at sampled HR@10 (within 2 % of paper).
- The classical baselines (ItemKNN, SLIM), when tuned on the same
  val set, **match or beat** NCF on both sampled and full metrics
  — a confirmation of Dacrema's main claim.
- All methods compress toward the base rate at sampled HR@10
  (POP's 0.454 is the base-rate attractor for a popularity-biased
  protocol), while full HR@10 produces much more discriminative
  numbers — a consequence of the sampling pathology from
  exercise-02.

### 2.6 Threats-to-reproducibility checklist

Attach to every claim:

- [ ] Public dataset release stated? `YES/NO`
- [ ] 5-core (or stated filter) applied? `YES/NO`
- [ ] Leave-one-out split deterministic (seeded on
      timestamps)? `YES/NO`
- [ ] Both sampled-100 and full-ranking metrics reported? `YES/NO`
- [ ] Baselines tuned on validation with ≥ the same budget as
      the neural method? `YES/NO`
- [ ] Neural method's code is the author's published code (or a
      maintained port); version and commit pinned? `YES/NO`
- [ ] Seeds fixed; environment snapshotted (conda / pip env
      file)? `YES/NO`
- [ ] CI reported per method (bootstrap over users)? `YES/NO`
- [ ] Verdict pre-registered from the spec; not post-hoc? `YES/NO`
- [ ] Per the Krichene-Rendle recommendation, the paper's
      metric slate is reported from full ranking even if the
      original reported sampled? `YES/NO`

A checklist row with "NO" is not a failure — it is an explicit
threat-to-reproducibility that qualifies the verdict.

## 3. Validation steps

1. **Sanity: popularity baseline floor.** POP must reproduce to
   Dacrema's reported POP number (typically HR@10 ≈ 0.45 at
   sampled-100 on ML-1M). If POP does not reproduce, the
   evaluation pipeline, not the neural method, is broken.
2. **Random-ranking reference.** A `np.random` ranker should
   produce sampled HR@10 ≈ `10 / 101 ≈ 0.099` with tight CI across
   seeds. Deviation > 2 SE means either the sampler is biased or
   candidates are not uniformly drawn from the correct pool.
3. **ItemKNN reproduces Dacrema's published number.** Running the
   ItemKNN variant used in Dacrema's repo with the hyperparameters
   from their README should get within 1 % absolute of their
   reported ItemKNN HR@10 on ML-1M. A larger gap means a
   configuration mismatch (K, shrinkage, normalisation).
4. **Neural method reproduces to within pre-registered
   tolerance.** On MovieLens-1M, NeuMF should land at
   `0.730 ± 0.02` on sampled HR@10 across 5 seeds. If it does not,
   verify: pre-training of GMF and MLP components (He 2017 §5.3),
   same negative-sampling ratio (4 negatives per positive), same
   epochs and optimizer.
5. **Full-ranking baseline comparison matches sampled baseline
   comparison in *ordering*, if not in magnitude.** If the
   ordering of the four methods differs between the two metrics on
   the same data, apply the Krichene-Rendle correction and recheck.
6. **Seeds documented and effective.** Running the full pipeline
   with seed 0 twice gives identical metric values to zero (not
   just within a bootstrap CI). Documented seeds that still
   produce different numbers mean an un-seeded source of
   randomness (usually `torch.backends.cudnn`).
7. **Verdict matches pre-registered rule.** Open the spec,
   compare the reproduced numbers to the pre-registered
   thresholds, and record the verdict. If the reproduction
   produces an ambiguous-looking result that the spec does not
   cover, update the spec (and note it as a lesson) rather than
   hand-waving.
8. **Per-claim artifact.** Each claim has its own folder with the
   spec, the run logs, the per-seed numbers, and a
   `verdict.md` that answers one of the three decision
   rule outcomes above.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Two distinct claims chosen, each from Dacrema 2019 / 2021 | One claim | Two but one is trivial/same model variant | Two distinct architectures from distinct papers |
| Replication spec pre-registered | None | Written after running | Pre-registered, versioned, frozen before training |
| Baselines tuned with equal budget to the neural method | No tuning | Tuning on train, not val | Tuning on val, budget documented, ≥ neural's budget |
| Both sampled and full-ranking metrics reported | Sampled only | Both, one metric | Both, HR@10 + NDCG@10, with CIs |
| Author's original code used or a faithful port cited | Reimplementation from scratch | Port used, version floating | Author's code or Dacrema repo, commit-pinned |
| Threats checklist completed | Not included | Partial | All 10 rows answered with evidence |
| Verdict pre-registered in spec, not post-hoc | Post-hoc | Written after | Pre-registered, matches outcome |
| Environment snapshot (deps, GPU, seeds) | Missing | Partial | Full (conda env, driver, seeds, hash of dataset) |
| Writeup explains *why* the reproduction succeeded / failed, tied to Dacrema's taxonomy | Narrative only | Mentions one Dacrema failure mode | Maps outcome to specific Dacrema failure modes (sampled metrics, weak baselines, hyper-tuning asymmetry) |
| Follow-up implications stated | None | General | Specific — what recsys-team policy change this motivates |

A reference-quality submission scores **≥ 14/20** with no zero
rows.

## 5. Common mistakes

- **No pre-registered verdict.** Deciding what "reproduces"
  means *after* seeing the number is the single most common
  failure mode in reproducibility work. The spec exists to lock
  this in before the run.
- **Baselines not tuned on validation.** The original papers
  often quote default-hyperparameter baseline numbers; Dacrema's
  baselines are tuned. If your baselines are not tuned, you are
  reproducing the original paper's over-claim, not testing it.
- **Different implicit-feedback threshold than the paper.** NCF
  uses `rating ≥ 1`; BPR uses `rating ≥ 4`. Mixing them changes
  the test set; your HR@10 is then not directly comparable to
  either paper.
- **Only sampled-100 metric reported.** Krichene-Rendle 2020
  shows this is inconsistent; reporting full HR@10 side-by-side
  is a hard requirement of the modern reproduction protocol.
- **Reimplementing the neural method from scratch.** Unless the
  author's code is lost, a from-scratch reimplementation
  introduces a new failure mode (your reimplementation is wrong)
  and does not test the author's claim.
- **Attributing non-reproduction to "we must have missed a
  detail" without listing which detail.** The threats checklist
  exists to force the specifics. "I probably missed a learning-
  rate warmup" is not a threat; "warmup not documented in paper
  Appendix A, we used linear warmup over 1 epoch" is.
- **Treating "within 5 %" as "reproduces" without justifying the
  5 %.** Tolerances must be in the spec, tied to the bootstrap
  CI width expected at the dataset's `n`.
- **Using GPU non-determinism as an excuse for a 10-point gap.**
  GPU determinism moves HR@10 by ≤ 1 point on ML-1M. A 10-point
  gap is always a protocol issue, not a non-determinism issue.
- **Forgetting the environment.** Python 3.6 + TF 1.14 behaves
  differently than Python 3.10 + TF 2.11 for the same NCF code
  (dropout semantics changed, default optimizer parameters
  changed). Pin the environment and the commit of the author's
  code.

## 6. References

- **Dacrema, M. F., Cremonesi, P., Jannach, D.** "Are We Really
  Making Much Progress? A Worrying Analysis of Recent Neural
  Recommendation Approaches." RecSys 2019 (Best Paper).
  <https://dl.acm.org/doi/10.1145/3298689.3347058>
- **Ferrari Dacrema, M., Boglio, S., Cremonesi, P., Jannach, D.**
  "A Troubling Analysis of Reproducibility and Progress in
  Recommender Systems Research." *ACM TOIS*, 39(2), 2021. The
  extended journal version with 18 methods evaluated.
  <https://dl.acm.org/doi/10.1145/3434185>
- **Dacrema, M. F.** `RecSys2019_DeepLearning_Evaluation`
  GitHub repo, MIT license. The baselines and evaluation code
  this exercise should use directly rather than reimplement.
  <https://github.com/MaurizioFD/RecSys2019_DeepLearning_Evaluation>
- **He, X., Liao, L., Zhang, H., Nie, L., Hu, X., Chua, T.-S.**
  "Neural Collaborative Filtering." WWW 2017. The NCF paper —
  one candidate claim.
  <https://dl.acm.org/doi/10.1145/3038912.3052569>
- **Wu, Y., DuBois, C., Zheng, A. X., Ester, M.** "Collaborative
  Denoising Auto-Encoders for Top-N Recommender Systems." WSDM
  2016. The CDAE paper — another candidate claim.
  <https://dl.acm.org/doi/10.1145/2835776.2835837>
- **Deshpande, M., Karypis, G.** "Item-Based Top-N Recommendation
  Algorithms." *ACM TOIS*, 22(1), 2004. The ItemKNN baseline.
  <https://doi.org/10.1145/963770.963776>
- **Ning, X., Karypis, G.** "SLIM: Sparse Linear Methods for
  Top-N Recommender Systems." ICDM 2011. The SLIM baseline.
  <https://doi.org/10.1109/ICDM.2011.134>
- **Liang, D., Krishnan, R. G., Hoffman, M. D., Jebara, T.**
  "Variational Autoencoders for Collaborative Filtering."
  WWW 2018. MultiVAE — the non-trivial neural baseline Dacrema
  recommends. <https://dl.acm.org/doi/10.1145/3178876.3186150>
- **Krichene, W., Rendle, S.** "On Sampled Metrics for Item
  Recommendation." KDD 2020. Required reading alongside
  Dacrema: many Dacrema failures are also sampled-metric
  failures.
  <https://dl.acm.org/doi/10.1145/3394486.3403226>
- **Rendle, S., Krichene, W., Zhang, L., Anderson, J.** "Neural
  Collaborative Filtering vs. Matrix Factorization Revisited."
  RecSys 2020. The follow-up paper that revisits NCF
  specifically and reinforces Dacrema's finding.
  <https://dl.acm.org/doi/10.1145/3383313.3412488>
- **Harper, F. M., Konstan, J. A.** "The MovieLens Datasets:
  History and Context." *ACM TiiS*, 5(4), 2016.
  <https://doi.org/10.1145/2827872>
- **OWASP Machine Learning Security Top 10.** `ML05 Model
  Theft` and `ML02 Data Poisoning`: reproducibility is a
  security control — unreproducible claims have no audit trail
  on what the model actually does.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** `AML.T0013 Discover ML Model Family` and
  `AML.T0017 Develop Capabilities`: an adversary benefits from
  the same unreproduced-baseline gap, exploiting that the
  defender does not know their own model's strongest attack
  surface.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** Govern function:
  benchmark-based release gates are only a control if the
  benchmarks are reproducible; the Measure function requires
  that the evaluation instrument is reported with uncertainty
  and comparable baselines.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-110 [exercise-01 — metric slate](../exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md) — the slate every reproduction reports against.
- Mod-110 [exercise-02 — sampled metrics](../exercise-02-krichene-rendle-sampled-metrics-replication/SOLUTION.md) — the metric-protocol failure mode most Dacrema reproductions share.
