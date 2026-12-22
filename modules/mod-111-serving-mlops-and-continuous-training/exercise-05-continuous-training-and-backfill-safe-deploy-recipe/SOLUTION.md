# exercise-05 — Continuous Training and Backfill-Safe Deploy Recipe — Reference Solution

## 1. Solution overview

A production recsys model is retrained **continuously** — daily or
hourly — because user behaviour drifts faster than any offline
dataset can keep up with. The exercise's deliverable is the
**recipe** that makes continuous retraining and deployment safe:
a documented pipeline from raw events through feature backfill,
training, evaluation, canary, and rollout, with explicit invariants
so that a release cannot silently ship on stale features, on
point-in-time-leaky training data, or without a working rollback.

Three structural choices define the deliverable:

1. **How backfill maintains point-in-time correctness.** When a
   new feature is added, the training set must see the feature
   *as it would have existed at label time*, not with values
   recomputed on today's data. Point-in-time (PIT) leaks are the
   single most common cause of offline/online divergence.
2. **What "canary" means and what triggers rollback.** A canary
   is a small slice of real traffic with a *pre-registered*
   abort rule. Without the rule, the canary is observation,
   not safety.
3. **How the model-feature-code triple is versioned together.**
   A model is useless without its exact feature definitions and
   its serving code. A release artifact is a *bundle*, not three
   loosely-coupled rolling pointers.

A reference-quality submission produces:

1. A **pipeline diagram and stage definitions** for the
   continuous training loop (events → features → training →
   eval → canary → shipped).
2. A **backfill recipe** with named invariants and a point-in-
   time check.
3. A **release bundle** schema that pins model, feature
   definitions, and serving code together.
4. A **canary and rollback protocol** with pre-registered abort
   thresholds.
5. A **monitoring checklist** that detects training-serving
   skew, feature-value drift, and metric regressions.

Related solutions:

- [exercise-01 — Latency budget authoring](../exercise-01-latency-budget-authoring-for-a-50ms-recsys-surface/SOLUTION.md)
  — the loadtest step in this recipe re-validates the budget on
  every model change.
- [exercise-02 — TorchRec sharding and warm-start reload](../exercise-02-torchrec-embedding-sharding-and-warm-start-reload/SOLUTION.md)
  — the checkpoint format this recipe rotates.
- [exercise-04 — Triton + ONNX serving](../exercise-04-triton-serving-with-batch-aware-latency-plus-onnx-export/SOLUTION.md)
  — the serving artifact this recipe rolls out.
- Mod-110 [exercise-04 — A/B power/MDE/SRM](../../mod-110-evaluation-and-online-experimentation/exercise-04-a-b-power-mde-and-srm-exercise/SOLUTION.md)
  — the online test the canary graduates into.
- Mod-110 [exercise-01 — Offline metric slate](../../mod-110-evaluation-and-online-experimentation/exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md)
  — the offline gate the recipe runs before any canary.
- Mod-103 [feature parity](../../mod-103-features-feature-stores-and-parity/)
  — the training/serving-parity substrate the backfill relies on.

## 2. Worked implementation (recipe)

### 2.1 Pipeline shape

```
events                          offline features
   │                                   │
   ▼                                   ▼
 raw log   ───►  feature-def v=N  ─►  training set  ─►  train  ─►  checkpoint
                       │                                              │
                       ▼                                              ▼
                serving features                              eval slate (offline)
                       │                                              │
                       ▼                                              ▼
                online inference  ◄───  release bundle v=N  ◄──  canary 1 %  ◄──  gate
                                                                     │
                                                                     ▼
                                                              100 % rollout
```

Four invariants that this pipeline enforces:

- **Feature-def versioning.** Every feature has a definition
  version. Changing a formula creates a new version; values do
  not change under an existing version.
- **PIT correctness.** Training rows read feature values **as of
  label time**, not **as of today**. The feature store
  implements this as a time-travel join (see mod-103).
- **Release bundle.** A deployable artifact is `(model_hash,
  feature_def_set_version, serving_code_sha, export_format)`.
  Rolling these pointers independently is forbidden.
- **Canary with abort.** A pre-registered abort rule fires
  automatically if the canary metric exceeds the threshold.
  Rollback is one operation, not a code change.

### 2.2 Backfill recipe (new feature)

Workflow when a new feature `f_new` is added:

1. **Define** `f_new` at a versioned path in the feature store:
   `feature_defs/f_new/v1.sql` (batch) and
   `feature_defs/f_new/v1.proto` (online).
2. **Backfill** `f_new` over the historical window required by
   the training set. Backfill writes to a **versioned** table or
   namespace — not over existing data.
3. **Point-in-time join** training rows to `f_new` using
   `event_time` ≤ `feature_time`. Rows whose feature value is
   missing at label time are dropped (or imputed with a
   documented rule); they are *not* filled with today's value.
4. **Training-serving parity probe.** For a sample of serving
   events, retrieve the online value of `f_new` at serve time
   and compare to the offline value PIT-joined to that same
   event. Mismatches ≥ 1 ‰ trigger investigation.
5. **Shadow** the new feature into the training set behind a
   flag (`features.include_fnew = False`) for a holdout window,
   while the serving code is already writing `f_new` into logs.
6. **Enable** `features.include_fnew = True`, retrain, release
   through the canary protocol.

Steps 4 and 5 are the single most important part of the
recipe — they are what separates a backfill from a hope.

### 2.3 Point-in-time correctness check

```python
# pipelines/pit_check.py
import pandas as pd


def pit_check(training_df: pd.DataFrame, feature_name: str) -> dict:
    """Detect point-in-time leaks in a training dataframe.

    Expected columns: event_time (label time), feature_time
    (when the feature was computed), <feature_name>.

    A leak is any row where feature_time > event_time — the
    feature value is from AFTER the label and silently encodes
    the future.
    """
    leaked = (training_df["feature_time"] > training_df["event_time"]).sum()
    total = len(training_df)
    # Allowed window: the batch job that computed the feature may lag by
    # up to batch_lag_ms. Any feature_time > event_time is a hard leak.
    return {
        "feature": feature_name,
        "leaked_rows": int(leaked),
        "leak_rate": leaked / total if total else 0.0,
        "clean": leaked == 0,
    }
```

The PIT check is a **release gate**: a non-zero leak rate on
any feature halts promotion to canary.

### 2.4 Training-serving skew check

```python
# pipelines/skew_check.py
import numpy as np


def ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Kolmogorov-Smirnov distance between two empirical distributions."""
    a = np.sort(a); b = np.sort(b)
    all_vals = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, all_vals, side="right") / len(a)
    cdf_b = np.searchsorted(b, all_vals, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def skew_check(serving_log: dict, training_log: dict, threshold: float = 0.05) -> dict:
    """Per-feature KS between serving- and training-time distributions.

    Both inputs are dicts of {feature_name: np.ndarray of values}.
    Report features where KS > threshold; those are candidates for
    a parity bug in the feature store.
    """
    out = {}
    for name in serving_log:
        if name not in training_log:
            out[name] = {"status": "missing_in_training"}
            continue
        d = ks_distance(serving_log[name], training_log[name])
        out[name] = {"ks": d, "ok": d <= threshold}
    return out
```

Run this on every training cohort; alarm if any feature's KS
distance to its serving-time distribution exceeds a pre-
registered threshold.

### 2.5 Release bundle

```yaml
# releases/ranker-2026-12-17-1740.yaml
release_id: ranker-2026-12-17-1740
created_at_utc: 2026-12-17T17:40:00Z
owner: ranker-team

model:
  framework: pytorch
  checkpoint_uri: s3://model-registry/ranker/2026-12-17/step-1200000/
  onnx_uri:        s3://model-registry/ranker/2026-12-17/ranker.onnx
  model_hash_sha256: <sha256 of onnx file>
  training_data:
    cohort: 2026-11-17_to_2026-12-16
    row_count: 3.2e9
    feature_def_set_version: 2026-12-16-v4   # frozen set, see below

feature_def_set_version: 2026-12-16-v4
# Pointer to a frozen list of (feature_name, feature_def_version).
# Any attempt to serve this model with a different set is rejected
# by the serving code at load time.

serving_code:
  git_sha: 7e1b9f3c
  docker_image: registry.example.com/ranker-serving:7e1b9f3c
  triton_model_config: configs/ranker.pbtxt

evaluation:
  offline_slate_uri: s3://eval/ranker-2026-12-17-1740/slate.json
  pit_check: passed
  training_serving_skew_max_ks: 0.021
  loadtest:
    qps: 15000
    p99_ms: 47.3
    stage_p99_budget_fit: true   # see exercise-01 budget

rollout:
  canary_fraction: 0.01
  canary_window_hours: 24
  abort_rules:
    - metric: click_through_rate
      regression_threshold: -0.02   # 2 % relative drop
      window: 1h
    - metric: tail_latency_p99_ms
      regression_threshold: +5      # 5 ms absolute
      window: 10m
    - metric: error_rate
      regression_threshold: +0.005  # 50 bps
      window: 5m
```

The release bundle is **atomic**. Rolling the model but not the
feature-def set, or the serving code but not the config, is not
a supported operation.

### 2.6 Canary and rollback protocol

```
                    ┌──────── abort any rule? ──── yes ──► rollback (pointer flip)
                    │
 1 % traffic ──────►│
                    │
                    └──────── all rules pass for 24 h ──► 10 % ──► 50 % ──► 100 %
```

Operational rules:

- **One rollback mechanism.** A single pointer flip (DNS,
  ingress route, feature flag) reverts to the previous bundle.
  "Deploy the previous bundle" is a release step, not a hotfix.
- **Pre-registered abort thresholds.** The thresholds are
  recorded in the release bundle *before* the canary starts.
  Moving the goalposts mid-canary is not allowed; it is the
  standard anti-pattern (Ioannidis 2005 on researcher degrees
  of freedom — the same dynamic applies to ops).
- **Shadow canary first (optional).** For risky changes, mirror
  traffic to the new serving stack without returning its
  responses to users. Compare offline metrics against live.
  Shadow is observational; a real canary is required for
  user-experience metrics.

### 2.7 Monitoring checklist

Run at serve time; feed back into the recipe's gates.

| Signal | Frequency | Alarm rule |
|---|---|---|
| Feature-value distribution (KS vs training) | Hourly, per feature | KS > 0.05 or missingness > 2× historical |
| Prediction score distribution | Hourly | KS > 0.05 vs 24 h prior |
| Click-through / engagement rate | 15 min | Absolute drop > 2 % vs 24 h-of-week prior |
| P99 latency | 1 min | > budget (exercise-01) + 10 % |
| Fallback trigger rate | 1 min | > 0.5 % |
| Error rate | 1 min | > 0.1 % or 5× 24 h baseline |
| Model age since last successful retrain | 1 h | > 2× expected cadence |

The last row is the quiet one: a model that is *stale* usually
degrades slowly enough that no other alarm fires for days. A
"model age" SLA is the explicit guard.

## 3. Validation steps

1. **PIT check is a hard gate.** Inject a known-leaky feature
   (feature value = label) into the pipeline and confirm the PIT
   check halts promotion. If it ships, the gate is not a gate.
2. **Training-serving skew is measurable.** Introduce a known
   skew (e.g., offline normalises by µ_offline, online by
   µ_online) and confirm KS flags it above threshold. Verifies
   the probe works.
3. **Release bundle is atomic.** Attempt to promote a bundle
   whose `feature_def_set_version` points at a feature set
   the serving code does not implement. The serving code must
   refuse to load the model, not silently proceed with default
   values.
4. **Rollback is one operation and reversible.** Measure the
   wall-clock to roll back from canary. If it is longer than 2
   min, the rollback mechanism is not a flip — it is a redeploy
   dressed up as one.
5. **Canary abort fires on a seeded regression.** Push a
   deliberately-worse model into canary; confirm the CTR abort
   rule triggers within its stated window (1 h here) at 1 %
   traffic. Required to prove the alarm is wired to the
   rollback, not just to a dashboard.
6. **Loadtest re-runs on every model.** Even a parameter-only
   change can shift the inference latency (see
   [exercise-04](../exercise-04-triton-serving-with-batch-aware-latency-plus-onnx-export/SOLUTION.md)).
   The loadtest result in the release bundle must be from the
   bundle's own ONNX artifact, not inherited.
7. **Offline slate passes the ship rule.** The offline metric
   slate decision from
   [mod-110 exercise-01](../../mod-110-evaluation-and-online-experimentation/exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md)
   is a prerequisite to canary — a "ship" verdict offline does
   not guarantee a ship online, but a "do not ship" offline
   verdict halts promotion.
8. **Model age SLA is enforced.** Disable the training
   pipeline; the "model age" alarm must fire at 2× cadence. Many
   pipelines look healthy up to the moment they do not.
9. **Reproducibility.** Rebuilding the release bundle from the
   recorded `training_data.cohort`, `feature_def_set_version`,
   and `serving_code.git_sha` must produce a model whose eval
   slate matches the recorded one within tolerance. Non-
   reproducible pipelines cannot be rolled back to a *decision*,
   only to a *binary*.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Pipeline diagram with named stages | Flat list | Diagram without ownership | Diagram with owners + data lineage |
| Feature-def versioning | Overwrite in place | Versioned paths | Versioned paths + feature-def set version |
| Point-in-time correctness check | None | Described | Implemented + release gate |
| Training-serving skew monitor | None | Described | Implemented, threshold justified |
| Release bundle schema | Separate model/code deploys | Bundled YAML | Bundled + serving-time enforcement |
| Canary with pre-registered abort rules | Observation only | Abort rules but no enforcement | Rules enforced, seeded regression test passes |
| One-operation rollback | Manual code change | Scripted but multi-step | Single pointer flip, verified < 2 min |
| Loadtest re-run per release | Not required | On big changes only | On every release, in bundle |
| Offline slate gate | Not referenced | Referenced | Required for promotion |
| Monitoring checklist incl. model-age SLA | No age metric | Age mentioned | Age enforced with alarm + runbook |

A reference-quality submission scores **≥ 14/20** with no zero
rows.

## 5. Common mistakes

- **Backfilling by recomputing on today's data.** The feature
  value that serving saw at label time is what the training
  row must see. Recomputing from today is the canonical PIT
  leak.
- **Rolling model, code, and features independently.** A model
  trained against `feature_def_set=v4` will misread features
  generated under `v5`. Promote the bundle; do not promote
  parts.
- **Canary without an abort rule.** Observation-only canaries
  amount to "ship and hope". The pre-registered rule is the
  canary; the traffic is just what feeds the rule.
- **Metrics moved mid-canary.** "CTR looks fine, actually let's
  watch this other metric" is researcher degrees of freedom
  (Ioannidis 2005). Fix the rules before the canary starts.
- **Rollback that is actually a redeploy.** If "rollback" takes
  20 min because it re-runs CI, it is not a rollback. One
  pointer flip, one place to flip it, tested on a schedule.
- **Skew check against training µ instead of serving µ.** The
  KS probe compares training-time and serving-time feature
  distributions. Comparing training to training (even across
  cohorts) does not detect serving-stack bugs.
- **No model-age SLA.** A pipeline that silently stopped
  retraining 72 h ago produces a model that *looks* fine on
  every other metric for days. Age is its own metric.
- **"We'll turn on monitoring after launch".** The monitor is
  the gate. If it is not on before canary, the canary has no
  safety mechanism.
- **Immutable "latest" pointer.** A `latest` symlink that both
  training and serving read is shared mutable state; a staged
  rollout cannot use it because changing it affects every
  reader. Use versioned bundles with explicit pointer flips.

## 6. References

- **Sculley, D. et al.** "Hidden Technical Debt in Machine
  Learning Systems." NeurIPS 2015. The foundational paper on
  training-serving skew, pipeline jungle, and the operational
  cost of an un-versioned ML stack.
  <https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html>
- **Polyzotis, N. et al.** "Data Lifecycle Challenges in
  Production Machine Learning: A Survey." *ACM SIGMOD Record*,
  47(2), 2018. Treats point-in-time correctness, validation,
  and continuous training as first-class concerns.
  <https://dl.acm.org/doi/10.1145/3299887.3299891>
- **Breck, E. et al.** "The ML Test Score: A Rubric for ML
  Production Readiness and Technical Debt Reduction."
  IEEE Big Data 2017. The checklist this exercise's rubric
  draws on.
  <https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/>
- **Ioannidis, J. P. A.** "Why Most Published Research Findings
  Are False." *PLoS Medicine*, 2(8), 2005. On pre-registration
  and researcher degrees of freedom — the same mechanism that
  makes mid-canary rule changes unsafe.
  <https://doi.org/10.1371/journal.pmed.0020124>
- **Google SRE Book.** "Release Engineering" (Ch. 8) and
  "Postmortem Culture" (Ch. 15). The canary / rollback /
  blameless-rollback shape used here.
  <https://sre.google/sre-book/release-engineering/>
- **Feast (official project).** Open-source feature store with
  built-in point-in-time correctness semantics for offline/
  online parity.
  <https://docs.feast.dev/>
- **Vertex AI Pipelines / Kubeflow.** Reference pipeline
  frameworks that encode this recipe's stage boundaries.
  <https://www.kubeflow.org/docs/components/pipelines/>
- **OWASP Machine Learning Security Top 10.** `ML02 Data
  Poisoning` (poisoned training data in a continuous loop silently
  corrupts the model), `ML06 ML Supply Chain Attacks` (compromised
  feature-generation code reaches production via the pipeline),
  and `ML05 Model Theft` (release bundles are extractable
  artifacts).
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** `AML.T0020 Poison Training Data`,
  `AML.T0010 ML Supply Chain Compromise`, and
  `AML.T0019 Publish Poisoned Datasets` — all of which are
  primary risks the continuous-training pipeline must guard.
  The release-bundle versioning and PIT check here are the
  recommended mitigations.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** All four functions —
  Govern (bundle provenance), Map (pipeline context), Measure
  (PIT check, skew check, offline slate), and Manage (canary,
  abort, rollback) — map directly onto the recipe stages.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- [exercise-01 — Latency budget authoring](../exercise-01-latency-budget-authoring-for-a-50ms-recsys-surface/SOLUTION.md)
  — the loadtest gate re-runs on every release.
- [exercise-02 — TorchRec sharding and warm-start reload](../exercise-02-torchrec-embedding-sharding-and-warm-start-reload/SOLUTION.md)
  — the checkpoint format this recipe rotates.
- [exercise-04 — Triton + ONNX serving](../exercise-04-triton-serving-with-batch-aware-latency-plus-onnx-export/SOLUTION.md)
  — the serving artifact in every release bundle.
- Mod-110 [exercise-01 — Offline metric slate](../../mod-110-evaluation-and-online-experimentation/exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md)
  — the offline gate before any canary.
- Mod-110 [exercise-04 — A/B power/MDE/SRM](../../mod-110-evaluation-and-online-experimentation/exercise-04-a-b-power-mde-and-srm-exercise/SOLUTION.md)
  — the online test the canary graduates into.
