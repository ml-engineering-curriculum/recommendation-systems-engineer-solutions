# exercise-02 — Multi-Stage Recsys Architecture Diagram for One Surface — Reference Solution

## 1. Solution overview

This exercise asks the learner to pick **one recommendation surface** and
produce a staff-altitude architecture diagram of the **multi-stage recsys
pipeline** that powers it: candidate generation → first-pass ranking → heavy
ranking → policy / re-ranking → serving. The deliverable is:

1. A system diagram (Mermaid, ASCII, or a drawing tool export).
2. A component table listing each stage's inputs, outputs, stage budget, and
   owner.
3. A short decision rationale explaining *why* this surface is multi-stage
   rather than single-model, and what the **stage budgets** (latency, QPS, cost,
   coverage) are.

A reference-quality submission is not just a picture. It is a diagram plus a
2–4 paragraph rationale that makes the funnel ratio, the stage budgets, and
the risk/responsibility boundary with other teams explicit.

## 2. Implementation

The example below is written for a hypothetical **"Homepage For-You Feed"** on
a consumer product with ~10M daily active users. Any specific numbers are
*illustrative local context* — they are not sourced from a particular
company's published system. When writing your own solution, replace the
numbers with ones from your production surface or clearly label them as
assumptions.

### 2.1 Reference diagram

```mermaid
flowchart LR
    subgraph Client
        UI["Homepage UI\n(request)"]
    end

    subgraph Edge
        REQ["Request handler\n(auth, context, tenant)"]
        POL_PRE["Pre-fetch policy\n(eligibility, kill-switch)"]
    end

    subgraph Retrieval["Candidate Generation (multi-source)"]
        CG_U2I["User → Item two-tower\n(ANN, top-K)"]
        CG_I2I["Item → Item (co-engagement)\n(ANN, top-K)"]
        CG_TRENDING["Trending / editorial\n(rules + freshness)"]
        CG_SEARCH["Query-like intent\n(if session has one)"]
    end

    subgraph Merge["Candidate Merge & Dedup"]
        MERGE["Union, dedup by item_id,\napply source caps"]
    end

    subgraph L1["First-pass ranking (L1)"]
        L1_MODEL["Small model\n(logistic / shallow NN)\nfeatures: cheap"]
    end

    subgraph L2["Heavy ranking (L2)"]
        L2_MODEL["Deep multi-task model\nobjectives: click, dwell, long-term"]
    end

    subgraph Rerank["Re-ranking / Policy"]
        DIV["Diversity / MMR\nposition-aware constraints"]
        BIZ["Business rules\n(promotions, floors, caps)"]
        SAFE["Safety / eligibility re-check"]
    end

    subgraph Serve
        RESP["Final ordered list"]
        LOG["Logs → feature store,\ntraining log, audit log"]
    end

    UI --> REQ --> POL_PRE
    POL_PRE --> CG_U2I
    POL_PRE --> CG_I2I
    POL_PRE --> CG_TRENDING
    POL_PRE --> CG_SEARCH
    CG_U2I --> MERGE
    CG_I2I --> MERGE
    CG_TRENDING --> MERGE
    CG_SEARCH --> MERGE
    MERGE --> L1_MODEL --> L2_MODEL --> DIV --> BIZ --> SAFE --> RESP
    RESP --> UI
    L2_MODEL -. features & scores .-> LOG
    SAFE -. decisions .-> LOG
```

### 2.2 Stage table (funnel ratios and budgets are *illustrative*)

| Stage | Inputs | Outputs | Stage budget (illustrative) | Primary owner |
|---|---|---|---|---|
| Pre-fetch policy | Request, user context | Eligibility mask, kill-switch flag | p99 < 5 ms | Trust & Safety + Recsys |
| Retrieval — two-tower user→item | User embedding, index | ~1000 candidates | p99 < 25 ms, recall@1000 target | Recsys (model) + Retrieval Infra (serving) |
| Retrieval — item→item | Seed item(s) from session | ~500 candidates | p99 < 20 ms | Recsys |
| Retrieval — trending / editorial | Freshness window, editorial queue | ~200 candidates | p99 < 10 ms | Recsys + Editorial |
| Merge & dedup | All candidate sources | ~1500 unique candidates with per-source caps | p99 < 5 ms | Recsys |
| L1 (first-pass) ranking | 1500 candidates, cheap features | Top ~300 by L1 score | p99 < 20 ms | Recsys |
| L2 (heavy) ranking | 300 candidates, full feature set | Scored multi-task predictions | p99 < 40 ms | Recsys |
| Re-rank — diversity | L2 scores + item metadata | Diversified ordering | p99 < 10 ms | Recsys |
| Re-rank — business rules | Ordering + promo/caps | Compliant ordering | p99 < 5 ms | Recsys + Product |
| Re-rank — safety recheck | Final ordering | Final ordering or drop | p99 < 10 ms | Trust & Safety |
| Logging | All stage outputs | Training + audit logs | async | Recsys + Data Eng |

**Total serving budget (illustrative): ~p99 150 ms end-to-end**, with the
heavy-ranking stage holding the largest share. The *numbers above are not
sourced from a specific published system*; they are the kind of targets a team
would set and then verify under load.

### 2.3 Decision rationale (what to write in the document)

A strong rationale answers four questions:

1. **Why multi-stage and not a single model?**
   The catalogue is too large to score with a heavy model in one request. A
   multi-stage funnel lets retrieval reduce the item set by multiple orders of
   magnitude using a cheap scorer, then applies the expensive model only to
   the small set that survives. This is the standard pattern in published
   production systems (see Covington et al., *Deep Neural Networks for YouTube
   Recommendations*, RecSys 2016, which explicitly separates candidate
   generation from ranking).
2. **Why multiple retrieval sources?**
   Each retrieval source has a different failure mode: two-tower retrieval
   captures long-term affinity but is slow to react to fresh items; i2i
   captures session intent but has cold-start issues; trending covers the tail
   when personalisation is weak. Running them in parallel and merging gives a
   bounded failure surface — if one source drops out, the others degrade the
   feed but do not blank it.
3. **Why L1 before L2?**
   The L2 model is the budget bottleneck. L1 is a cheap feature-light scorer
   whose only job is to shrink 1000+ candidates down to the number L2 can
   afford to score (~hundreds). A good L1 is well correlated with L2 on the
   top of the ranking but costs 10× less per candidate.
4. **Why is re-ranking its own stage?**
   The L2 score is a point prediction of user response. The final slate must
   satisfy *list-level* constraints (diversity, business rules, safety) that
   cannot be expressed as a per-item score. Separating list-level logic from
   model scoring keeps the model objective clean and makes the business rules
   auditable.

### 2.4 Boundary with other teams

The diagram implicitly commits ownership to peer teams. The Staff Recsys
Engineer should mirror these commitments in the handoff contract from
[exercise-03](../exercise-03-cross-peer-handoff-contract-authoring/SOLUTION.md):

- ANN index infrastructure, embedding refresh cadence, and index SLA →
  Retrieval / Search Infra.
- Feature store availability, freshness, and online/offline parity → Feature
  Platform.
- Trust & Safety eligibility filters and the final re-check → Trust & Safety.
- Business-rule inventory (promo floors, revenue caps) → Product.

If the diagram shows a stage with no owner, the exercise is incomplete.

## 3. Validation steps

1. **Every edge has a payload.** Each arrow in the diagram should carry a
   named payload (candidates with IDs, scored candidates, final ordering,
   logs). If an arrow is unlabelled, the author has not thought about what
   crosses the boundary.
2. **Every stage has a budget.** Latency budget (p99), throughput budget
   (QPS or candidates/sec), and a failure mode (what the stage does if it
   exceeds its budget — degrade, fall back, or fail closed).
3. **Every stage has an owner.** No "TBD" allowed.
4. **Funnel ratios are stated, even if approximate.** A diagram that says
   "retrieval → ranking" without showing roughly how many candidates each
   stage emits hides the whole reason the system is multi-stage.
5. **Logging is shown as a stage, not an afterthought.** If training logs are
   not drawn, the diagram will not reveal the online/offline parity question
   that [exercise-03](../exercise-03-cross-peer-handoff-contract-authoring/SOLUTION.md) forces.
6. **Safety is shown both pre- and post-ranking.** Pre-filtering reduces
   waste; a post-ranking recheck is the belt-and-braces against a policy
   update landing after retrieval refreshed its index.
7. **Risk alignment.** Call out at least one threat per stage that maps to the
   OWASP ML Top 10 (e.g., *input manipulation*, *model inversion*) or MITRE
   ATLAS. The threat does not have to have a mitigation in this exercise —
   just has to be named and owned.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Surface named and scoped | No surface | Named but no traffic / scale context | Named with illustrative scale and request shape |
| Stages drawn separately | Monolithic blob | Retrieval + ranking only | Retrieval, L1, L2, re-rank, serve, log all visible |
| Funnel ratios shown | None | One ratio | Candidate counts drop across stages and are labelled |
| Latency/throughput budgets per stage | None | Only total budget | Per-stage p99 and an aggregate matching the surface SLO |
| Ownership per stage | None | Only "Recsys team" | Named peer teams where appropriate (Infra, Platform, T&S, Product) |
| Policy and safety treated as explicit stages | Hidden inside ranking | Mentioned | Drawn as pre-filter *and* post-rank recheck |
| At least one threat mapped per stage | None | Generic mention | Specific OWASP ML Top 10 or MITRE ATLAS entry per high-risk stage |
| Rationale answers "why multi-stage" | Missing | Mentions compute cost | Addresses catalogue scale, failure isolation, and list-level constraints |

A reference-quality submission scores **≥12/16** with no zero rows.

## 5. Common mistakes

- **Drawing only one retrieval source.** Production feeds almost always
  union multiple retrieval sources; a single-source diagram will not expose
  the merge/dedup/cap decisions that really matter.
- **Hiding re-ranking inside "ranking".** The business rules and diversity
  logic have different owners and different review cadences than the model.
  Collapsing them makes both ungovernable.
- **Missing the logging arrow.** If the diagram does not show training logs
  flowing back to the feature store, the author has nothing to say about
  online/offline parity or counterfactual evaluation.
- **No budgets.** A multi-stage architecture *is* its budget allocation. A
  diagram without per-stage budgets communicates nothing about the real
  design decisions.
- **Numbers presented as facts.** If you cite a candidate count, latency, or
  QPS without a source, label it as an illustrative local assumption. Do not
  attribute illustrative numbers to a specific company's published system.
- **No safety recheck after re-rank.** Policy updates and index refreshes
  drift out of sync; a post-rank recheck is cheap insurance.

## 6. References

- **Covington, Adams, Sargin.** *Deep Neural Networks for YouTube
  Recommendations.* RecSys 2016. Canonical published description of
  separating candidate generation from ranking.
- **NIST AI Risk Management Framework (AI RMF 1.0)** — framing for
  stage-level accountability and risk mapping. <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10** — threat vocabulary for the
  per-stage risk column. <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — adversary tactics and techniques against ML systems.
  <https://atlas.mitre.org/>
