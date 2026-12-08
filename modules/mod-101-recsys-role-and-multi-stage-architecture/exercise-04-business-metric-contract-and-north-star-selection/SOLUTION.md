# exercise-04 — Business Metric Contract and North-Star Selection — Reference Solution

## 1. Solution overview

This exercise asks the learner to produce a **business metric contract** for
their recommendation surface. The contract names:

1. **One** north-star metric — the single number the surface is optimised
   against over the quarter / year.
2. A short list of **driver** (proxy / leading) metrics used in offline
   evaluation and short-horizon experiments.
3. A short list of **guardrail / counter** metrics that must not regress.
4. The **objective ↔ metric mapping** — how the model's training objective
   is defended as a proxy for the north-star.
5. The **measurement contract** — how each metric is defined, counted,
   and attributed.

The point of the contract is that two engineers from different teams, given a
disputed launch readout, must reach the same decision by reading the same
document. It is not a definition of "the perfect metric"; it is a decision
instrument.

## 2. Implementation

The example below is written for a hypothetical **"Homepage For-You Feed"**.
Numbers and metric names are *illustrative local context* unless cited.

### 2.1 Metric contract — worked example

```yaml
surface: homepage-for-you-feed
owner: staff-recsys-engineer
review_cadence: quarterly, with mid-quarter triage if guardrail breached

north_star:
  name: 7-day active-user retention attributable to the surface
  definition: >
    Fraction of users who viewed at least one item on the Discovery Feed
    in week W and returned to the product on ≥ 1 day in weeks W+1 through W+2.
    Attribution: user must have had an impression on the surface in week W.
  cadence: measured weekly; reported in quarterly reviews
  why_this:
    - Long-horizon signal: rewards sustained usefulness, not single-session optimisation
    - Aligned with company growth model (see Product strategy doc)
    - Resistant to pure engagement optimisation that trades long-term for short-term
  known_limitations:
    - Slow to move; cannot be the only signal for weekly launches
    - Vulnerable to seasonality; MoM comparisons use seasonal-adjusted baseline

drivers:
  - name: long-dwell rate per session
    role: proxy for "time well spent"; faster-moving than retention
  - name: diversified engagement count per session (distinct content types)
    role: counter to filter-bubble failure mode
  - name: weekly repeat-interaction rate
    role: mid-horizon bridge between session metrics and retention

guardrails:
  - name: policy-violation rate in shown items
    direction: must not increase
    source: Trust & Safety log aggregation
  - name: p99 serving latency
    direction: must stay ≤ surface SLO
    source: SRE dashboard
  - name: fairness slice gap on content creator cohort
    direction: gap must not widen beyond quarterly budget
    source: internal fairness report
  - name: short-form content share (counter to over-serving one content type)
    direction: must stay within [floor, cap] agreed with Product
  - name: creator reach distribution (gini-style concentration)
    direction: must not worsen beyond budget; aligned with
              fairness-and-responsible-recsys module

counters:
  - name: click-bait rate (proxy via manual sample)
    direction: must not rise

measurement_contract:
  attribution_window: 14 days
  surface_boundary: impressions on homepage-for-you-feed only;
                    secondary surfaces attributed to their own contracts
  dedup_rule: user × surface × calendar week
  known_biases:
    - survivor bias on retention: users who churn pre-W cannot contribute;
      reported alongside the metric
    - exposure bias in driver metrics: engagement is conditional on exposure;
      see mod-107 counterfactual evaluation for correction techniques

objective_to_metric_mapping:
  training_objective: >
    Multi-task head predicting (click, long-dwell, next-session-return)
    with task weights tuned quarterly.
  defence:
    - long-dwell head is the strongest short-horizon correlate of retention
      in offline backtesting (correlation reported in launch doc; not a
      universal claim)
    - click head is kept small-weight; included for exploration and gradient signal
    - next-session-return head is the closest proxy to north-star available
      at per-session granularity
  review: >
    Re-validate every launch readout; if objective ↔ metric correlation
    drifts, re-weight tasks before shipping.
```

### 2.2 Why "pick one" matters

A north-star is not an average of metrics; it is **the metric that wins ties**.
When a launch is flat on CTR, up on dwell, down on policy violations, and up on
retention, the contract must say which of those decides the launch. Without
"pick one", every launch readout is relitigated and the model slowly drifts
toward whichever metric is loudest that quarter.

The driver / guardrail / counter structure exists specifically because the
north-star alone is too slow to measure to run weekly experiments against. The
drivers bridge the gap; the guardrails prevent the drivers from being gamed.

### 2.3 How this contract shapes the model

The objective-to-metric mapping block is the staff-altitude move. It commits in
writing that the *model's loss function* is a proxy for the *business's
metric*, and names the review that keeps the two in sync. Without this, a
model can be objectively "improving" (lower loss, higher offline AUC) while
the business metric is flat — which is the standard launch-readout fight.

### 2.4 Integration with other exercises

- **[exercise-01](../exercise-01-recsys-level-40-scope-and-deferral-contract/SOLUTION.md):** the scope contract names "owns the model objective". This
  document is the artifact backing that scope row.
- **[exercise-02](../exercise-02-multi-stage-recsys-architecture-diagram-for-one-surface/SOLUTION.md):** the L2 heavy ranker in the diagram implements the
  `training_objective` block. Changing the ranker objective triggers a
  re-write of this contract.
- **[exercise-03](../exercise-03-cross-peer-handoff-contract-authoring/SOLUTION.md):** the measurement contract is the handoff with Data
  Engineering; its definitions must match the feature-store / event log
  schemas in the feature-platform handoff.

## 3. Validation steps

1. **One north-star, not three.** If the contract names more than one
   north-star, the author has not yet committed. The exercise is to make the
   hard choice.
2. **Every metric is defined formally.** For each metric, the contract
   should state: the population, the event, the time window, the aggregation,
   and the attribution rule. A vague "engagement" metric fails.
3. **Guardrails have directions.** A guardrail without "must not increase"
   or "must stay within band" is a wish, not a guardrail.
4. **At least one fairness guardrail is listed.** Per NIST AI RMF `MEASURE`,
   the surface must have measurable fairness signal under observation. The
   specific metric can be local, but something must appear here.
5. **The objective mapping is explicit.** The training objective must be
   named, and defended as a proxy — not just asserted.
6. **Known biases are listed.** A measurement contract that claims no bias
   is wrong. At minimum, exposure bias (drivers) and survivor bias (retention)
   should be acknowledged.
7. **The contract has a review cadence.** Metrics drift; without a review
   cadence the contract is a one-time artifact rather than a living agreement.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Exactly one north-star metric named | None or multiple | Named but not defined | Named, formally defined, limitations stated |
| 2–4 driver metrics with explicit role | None | Named only | Each driver has a stated "why this is a proxy" |
| Guardrails include ≥1 safety/policy, ≥1 fairness, ≥1 latency/SLO | Any one missing | Two of three present | All three present with direction and source |
| Counter metrics present | None | Named | Named with direction |
| Measurement contract formal | Missing | Partial | Population, event, window, attribution for every metric |
| Objective ↔ metric mapping present and defended | Missing | Named only | Defended with a correlation argument and a review trigger |
| Known biases listed | None | Mentioned generically | Exposure + survivor + at least one surface-specific bias |
| Review cadence and change control stated | Missing | Cadence named | Cadence + trigger + sign-off |

A reference-quality submission scores **≥12/16** with no zero rows.

## 5. Common mistakes

- **"CTR as north-star."** CTR is almost always a driver, not a north-star.
  It is cheap to game by showing click-bait, and it is not what the business
  monetises. If a submission uses CTR as north-star, it should defend it very
  carefully and name the guardrails that stop it degenerating.
- **Metrics without an attribution rule.** "Retention went up" is useless
  without specifying *attributed to what*. A surface metric needs a surface
  boundary.
- **Omitting fairness and policy guardrails.** A metric contract with only
  engagement metrics quietly commits the team to engagement-at-all-costs
  optimisation — the exact failure mode the responsible-recsys module is
  built against.
- **No link between objective and metric.** If the training loss is "binary
  cross-entropy on click" and the north-star is retention, the contract must
  either defend click as a proxy or commit to changing the objective.
- **Numbers presented as facts.** Illustrative targets should be labelled
  as such. Do not attribute them to a specific company's published metric
  unless the source is cited.

## 6. References

- **NIST AI Risk Management Framework (AI RMF 1.0)** — the `MEASURE`
  function specifies measurable performance, fairness, and reliability
  metrics as owner-level artifacts. <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10** — threat vocabulary for the
  counter metrics (e.g., output-integrity / click-bait). <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — adversary tactics that motivate specific guardrails
  (e.g., evasion-of-ranking, spam amplification). <https://atlas.mitre.org/>
