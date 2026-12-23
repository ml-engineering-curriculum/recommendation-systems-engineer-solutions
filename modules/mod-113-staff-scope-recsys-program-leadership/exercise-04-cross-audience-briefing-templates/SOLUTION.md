# exercise-04 — Cross-Audience Briefing Templates — Reference Solution

## 1. Solution overview

A staff recsys engineer writes to four distinct audiences every
quarter: **executives**, **engineering peers**, **product
partners**, and **external regulators / auditors**. Each audience
wants different information at different depth. Re-writing the
same facts four times is where staff engineers lose a week per
quarter they do not have.

The deliverable for this exercise is a **template library** —
four templates, one per audience — plus a **composition rule**
that explains how a single underlying "source of truth" feeds
all four. The templates are the artefact; the composition rule
is what makes them reusable without copy-paste drift.

A reference-quality submission produces:

1. A **source-of-truth** structure — the facts that every
   briefing draws from, maintained once.
2. Four **audience templates**:
   - Executive one-pager.
   - Engineering review-ready brief.
   - Product partner brief.
   - External / regulator-facing brief.
3. A **composition rule** — which facts from the source go into
   which template, and which get elided.
4. A **worked example** per template, built from one scenario
   (used throughout).
5. A **review checklist** for each template.

Related solutions:

- [exercise-01 — multi-team roadmap](../exercise-01-multi-team-recsys-roadmap-authoring/SOLUTION.md)
  — the content the templates summarise.
- [exercise-05 — portfolio risk register](../exercise-05-portfolio-recsys-risk-register-authoring/SOLUTION.md)
  — the risk section every briefing inherits.
- [mod-112 exercise-06 — DSA / AI Act obligation map](../../mod-112-fairness-diversity-and-responsible-recsys/exercise-06-dsa-and-eu-ai-act-recsys-obligation-to-engineering-artifact-map/SOLUTION.md)
  — the regulatory artefact the external template surfaces.

## 2. Worked implementation

### 2.1 The single source of truth

Every briefing draws from the same **state record** per
reporting cycle. The state record is a short document — one to
two pages — updated on a known cadence (monthly for engineering;
quarterly for executive / product; on-request for regulatory).
Fields:

| Field | Description |
|---|---|
| **Period** | The cycle being reported on (e.g. 2027-Q1). |
| **Headline** | One sentence; the fact that matters most. |
| **North-star metric** | Name, target, current. |
| **Guardrail metrics** | Each with name, threshold, current. |
| **Bets shipped** | List with link to the roadmap cell. |
| **Bets slipped** | List with reason and new target. |
| **Bets cut** | List with proposer and reason. |
| **Experimentation portfolio** | Running A/Bs and interleavings; status. |
| **Responsibility / compliance** | Fairness, diversity, transparency metric status; obligation map updates. |
| **Risks (top-5)** | From the risk register — top-5 by expected loss. |
| **Asks** | What leadership or peers are being asked to decide, approve, or unblock. |
| **Confidential annex** | Named-individual performance notes, open personnel moves, legal items that cannot go into any briefing but need to live somewhere. |

The state record is signed and dated. Every template reads
from it; **no fact is retyped into a template that is not in
the state record**. This rule catches contradictions before
they leave the team.

### 2.2 Audience analysis (why the templates diverge)

| Audience | Primary question they want answered | Reading time | What they care about |
|---|---|---|---|
| Executive | "Are we on plan and where do I need to spend attention?" | 60-120 s | Metric vs target; asks; risks |
| Engineering | "What is being decided and what should I push back on?" | 10-20 min | Technical rationale; trade-offs; cuts |
| Product partner | "What ships to users and when?" | 3-5 min | Dates; user-visible changes; feature-flag plan |
| External / regulator | "Does this surface meet its obligations?" | 10-30 min on first read | Obligation evidence; audit trail; non-promissory language |

Each column dictates a template.

### 2.3 Template A — Executive one-pager

**Format.** One page. The executive reads top-to-bottom and
stops when they have an answer.

```
# RecSys Program — Q{N} Report

## Headline
{One sentence. The fact that matters most.}

## This period at a glance
- North-star: {metric} — {target} vs {current} ({green/yellow/red})
- Guardrails: {name} {green/yellow/red}, {name} {green/yellow/red}, …
- Bets shipped: {N}; slipped: {N}; cut: {N}.

## What I need from you
- {Decision #1: ask, deadline, option set}
- {Decision #2: ask, deadline, option set}

## Top-3 risks this cycle
- {Risk title} — likelihood / impact / owner / mitigation
- {Risk title} — …
- {Risk title} — …

## Reading more
- Full roadmap: link
- Full risk register: link
- Experimentation portfolio: link
```

**Composition rules for the executive template.**

- **Rule E1:** No metric without a target and a direction.
  "Engagement is up 0.8 %" is incomplete; "engagement is up
  0.8 % against a 1 % target" is complete.
- **Rule E2:** No new facts — every fact must be in the state
  record.
- **Rule E3:** No more than three risks on the page; the rest
  live in the register.
- **Rule E4:** No more than three asks; if there are more, the
  team needs a sync, not a briefing.
- **Rule E5:** The "Headline" is one sentence. If it needs two,
  the author has not yet picked.
- **Rule E6:** Colour-code status; green / yellow / red, not
  "trending".

### 2.4 Template B — Engineering review-ready brief

**Format.** 3-6 pages. The target reader is a peer staff
engineer or an engineering director; they will push back.

```
# RecSys Program — Q{N} Engineering Brief

## Summary
{One paragraph. What shipped, what did not, why.}

## Roadmap status (cell-by-cell)
| Team | Bet | Status | Primary metric | Guardrail status | Notes |
|---|---|---|---|---|---|
| … | … | … | … | … | … |

## Technical narrative per shipped bet
### Bet {name}
- Design in one paragraph; link to design doc.
- What we measured; A/B / interleaving design; results with
  confidence intervals.
- What we learned. (Why the result matters beyond the metric.)
- What follow-up this creates on the roadmap or risk register.

## Slipped and cut
- {Bet}: why slipped; new target; recovery plan.
- {Bet}: why cut; what it cost us to learn this.

## Responsibility and compliance
- Fairness / diversity dashboards: state + any slice regressions.
- Obligation-map deltas (DSA, AI Act, local laws): changes.
- Audit activity: upcoming inspections, data-access requests.

## Engineering investments and platform health
- Serving p99 / error rate; feature-store parity; training-pipeline
  reliability; drift alerts.
- Next cycle's platform critical path.

## Open technical questions
- {Short list; tracked in the action register.}
```

**Composition rules.**

- **Rule G1:** Every bet row has evidence — the metric, the
  measurement harness, and the statistical treatment.
- **Rule G2:** Slipped / cut sections are written with the same
  care as shipped; the review's purpose is calibration, and
  calibration requires naming the failures.
- **Rule G3:** No marketing language. "We unlocked" is marketing;
  "the ranker landed with a measured +0.8 % engagement, 95 %
  CI [0.3, 1.3]" is engineering.
- **Rule G4:** Each shipped bet lists its *follow-up* — either
  on the roadmap (as a new bet or a renewal) or on the risk
  register. A ship with no follow-up looks suspicious to a
  reviewing peer.

### 2.5 Template C — Product partner brief

**Format.** Half-page to two pages. The partner's
decision-making window is small; the brief is dates and
user-visible changes.

```
# RecSys Program — Q{N} Product Brief

## What users will notice
- {Change #1} — launching on {date}; behind {flag}; expected
  user-visible effect.
- {Change #2} — …

## What product partners need to decide
- {Decision: option set, deadline, who signs off.}

## What is not happening that you might expect
- {Cut bet, with the user-facing framing — "we considered
  launching X, we are not, here's why in a sentence".}

## How to check live state
- Dashboard links; feature-flag names; who to ping if a user
  reports an issue.
```

**Composition rules.**

- **Rule P1:** Every user-visible change has a date and a flag
  name. "Later this quarter" is not a date.
- **Rule P2:** Every change has a measurable user-visible
  effect; if the effect is not measurable, product review
  bounces the change.
- **Rule P3:** Cuts are translated into product language. The
  engineering reason ("no lift in offline eval") is translated
  to a product reason ("did not meet the quality bar for
  shipping"). The underlying fact is the same; the verbal
  interface is different.
- **Rule P4:** No open engineering questions — the product
  partner is the wrong audience for those.

### 2.6 Template D — External / regulator-facing brief

**Format.** 2-6 pages depending on the obligation. The reader
is not a collaborator; the brief is read for **evidence**,
not narrative.

```
# RecSys Surface {name} — {Reporting Period} — Compliance Brief

## 1. Surface scope
- Surface description; user population; disclosure status
  (how is this disclosed to users; link to ToS clause).
- Regulatory tier classification (DSA, AI Act, jurisdictional
  laws) with evidence; link to obligation-to-artefact map.

## 2. Transparency artefacts
- "How we rank" doc version and link.
- User-facing recommender controls — screenshots + copies.
- Non-profiling-path status (if applicable to tier).
- Advertising-transparency artefacts (if applicable).

## 3. Measurement artefacts
- Fairness / diversity / exposure metrics for the period.
- Methodology references (cite the specific framework).
- Dashboard freshness and audit log.

## 4. Risk assessment artefacts
- Systemic-risk-assessment status (if VLOP).
- Model-risk-register status (if high-risk under AI Act).

## 5. Incident disclosures for the period
- Serious incidents (if any), filed under {Article} on {date}.

## 6. Open items and cooperation
- Pending data-access requests.
- Forthcoming audits / inspections.
- Contact points by regulator.

## 7. Evidence log
- Every artefact above has a version, a checksum, and a storage
  link. The evidence log is appended, not rewritten; prior
  versions remain accessible.
```

**Composition rules.**

- **Rule R1:** The language is factual and non-promissory. "We
  will" statements become "we are doing X by {date}, tracked
  in {ticket}".
- **Rule R2:** Every claim has an artefact. The template rejects
  rows without a document link.
- **Rule R3:** Signed and dated. The brief carries an author
  and a date; the obligation map backs each row.
- **Rule R4:** No commentary. A regulator-facing brief does not
  argue the policy; it presents evidence. Argument lives
  elsewhere (in the public consultation response, not here).
- **Rule R5:** Cross-reference the obligation map
  ([mod-112 exercise-06](../../mod-112-fairness-diversity-and-responsible-recsys/exercise-06-dsa-and-eu-ai-act-recsys-obligation-to-engineering-artifact-map/SOLUTION.md))
  for every row.

### 2.7 Worked scenario (same facts, all four templates)

**Scenario.** 2027-Q2 report. Bets M1 (new multitask ranker)
and S2 (backfill-safe deploy gate) shipped. R2 (SASRec encoder)
slipped by two weeks and lands at the start of Q3. The cut list
gained "full LLM-as-ranker rollout". A1 (DSA Article 38 non-
profiling path) is live and audit-verified.

**State record extract (what every template reads from).**

- **Headline.** "Multitask ranker M1 and backfill-safe deploy
  gate S2 shipped; SASRec session encoder R2 slips 2 weeks into
  Q3 with recovery on track; DSA Art-38 non-profiling path
  passed its first audit."
- **North-star.** Long-session engagement +1.1 % (target +1.5 %),
  yellow.
- **Guardrails.** Creator-diversity gini within 0.5 % of
  baseline, green. 7-day retention flat, green. p99 serving
  latency 32 ms (budget 50 ms), green.
- **Shipped.** M1, S2, A1 (audit verification).
- **Slipped.** R2 (new target: 2027-Q3 week 2).
- **Cut.** Full LLM-as-ranker rollout.
- **Risks.** (From the risk register, top-3): adopted ANN
  roadmap divergence; feature-store drift on session features
  (yellow); H1 EU DSA data-access request SLA nearing.
- **Asks.** (1) Approve R2's revised target. (2) Approve the
  LLM-as-ranker cut and the "flip-trigger" definition. (3)
  Decide on vendor-lock-in risk acceptance for the adopted ANN
  roadmap.

**Executive one-pager produced from the state record:**

> # RecSys Program — Q2 Report
>
> ## Headline
> Multitask ranker shipped +1.1 % on long-session engagement
> (target +1.5 %) with all guardrails green; one bet slipped
> two weeks into Q3 with recovery on track; DSA non-profiling
> path passed its first audit.
>
> ## This period at a glance
> - **North-star:** long-session engagement +1.1 % vs +1.5 %
>   target — yellow
> - **Guardrails:** diversity green, retention green,
>   p99 latency green
> - **Bets shipped:** 3; slipped: 1 (two-week slip); cut: 1.
>
> ## What I need from you
> - Approve R2 revised target of 2027-Q3 week 2 (owner:
>   retrieval lead). Deadline: EoW.
> - Approve the LLM-as-ranker cut with the flip-trigger
>   definition — "revisit when cost per 1 k ranker evals is
>   below $X and eval harness validates for ranking". Deadline:
>   EoW.
> - Decide on risk acceptance for vendor-lock-in on the adopted
>   ANN stack (owner: platform lead). Deadline: end of month.
>
> ## Top-3 risks this cycle
> - Adopted ANN roadmap divergence — medium/medium — platform
>   lead — flip-trigger documented in build-vs-adopt.
> - Feature-store drift on session features — medium/low —
>   MLOps lead — mitigation: S1 CI covers the surface.
> - H1 DSA data-access request SLA approaching — low/high —
>   compliance lead — mitigation: queued runbook.
>
> ## Reading more
> - Full roadmap: {link}
> - Full risk register: {link}
> - Experimentation portfolio: {link}

**Engineering brief excerpt.**

> ### Bet M1 — Multitask ranker v2
> Design in one paragraph: two-task shared bottom + task-specific
> towers, cross-entropy on click, RMSE on dwell. Training
> changes at (link to design doc). We ran interleaving at 5 %
> for 10 days, then A/B holdout at 10 % for 14 days. Interleaving
> effect: +0.015 in bucket-k preference (CI [0.009, 0.021]).
> A/B long-session engagement +1.1 %, 95 % CI [0.6, 1.6]; below
> the +1.5 % target but statistically significant. Diversity
> guardrail within 0.5 % of baseline, no slice regression
> exceeded 1 %. Follow-up: M2 adopts the task-specific tower
> pattern; calibrated reranker (A2) is required before further
> engagement optimisation. See [mod-105
> exercise](../../mod-105-deep-ranking-models-and-multitask/README.md),
> [mod-110 exercise-01](../../mod-110-evaluation-and-online-experimentation/exercise-01-holdout-holdback-plus-ab-design-matrix/SOLUTION.md).

**Product brief.**

> ### What users will notice this quarter
> - New ranker on the home surface — launching 2027-05-15 behind
>   flag `rank_m1`. Users may see the home feed re-rank slightly
>   faster toward their long-session interests. No visible UI
>   change.
> - "Why am I seeing this?" affordance on recommendations —
>   launched 2027-04-02. User-visible expansion panel on every
>   recommended item.
>
> ### What product partners need to decide
> - The LLM-as-ranker rollout is *not* happening this year; we
>   need PM sign-off on the external narrative. Deadline: end of
>   week.
>
> ### What is not happening that you might expect
> - SASRec session-encoder launch — slips two weeks into Q3 with
>   recovery on track.
>
> ### How to check live state
> - Dashboard: {link}; flag: `rank_m1`; oncall: @recsys-oncall.

**External brief.**

> ### 2. Transparency artefacts — {surface}
> - "How we rank" doc version v2.3, updated 2027-05-15, link to
>   repo-tracked file.
> - User-facing "Why am I seeing this?" affordance deployed
>   2027-04-02; screenshots in appendix.
> - Non-profiling path: operational since 2027-02-15; first
>   audit verified 2027-05-01 (audit report link, DSA Art. 37).
>
> ### 3. Measurement artefacts
> - Exposure-fairness metrics for 2027-Q2: Singh-Joachims
>   demographic-parity deviation ≤ 0.08 across protected
>   groups; Diaz expected-exposure deviation ≤ 0.05. See
>   {dashboard link}; methodology cites Singh and Joachims
>   (2018) and Diaz et al. (2020).
> - Ratio-of-rating-distributions (Steck 2018) ≤ 1.03 for the
>   top-25 across all user segments.
>
> ### 5. Incident disclosures for the period
> - No serious incidents filed under DSA Art. 18 or AI Act
>   Art. 73 for this period.

### 2.8 Operational tips

- **Write the state record first.** All four templates compose
  from it. Writing a template from scratch each time is where
  drift creeps in.
- **Keep an obligation-map glossary** so that the regulator-
  facing template never invents new phrasing.
- **Keep an experimentation glossary** so that the engineering
  brief uses one phrasing for A/B, interleaving, holdout, etc.
- **Save prior versions.** The archive is itself the artefact
  for the next regulator-facing brief.
- **Draft, then cut.** The staff engineer's output on a briefing
  is usually "a half-page less". Executive readers will not
  notice what was cut; they will notice length.

## 3. Validation steps

1. **State record is the single source of truth.** Every fact
   in a template must appear in the state record first.
2. **Every template has a worked example.** A template with no
   example is inert.
3. **Executive one-pager fits on one page in the actual
   rendering.** Not the draft — the rendered artefact.
4. **Engineering brief includes slipped + cut bets.** Omitting
   them is the fastest way for peers to lose trust.
5. **Product brief has dates and flag names.** Not months,
   dates.
6. **External brief cross-references the obligation map.**
   Every section rows up to a specific obligation; rows without
   a link are incomplete.
7. **Risk section is consistent across all four templates.** The
   three-of-five, five-of-five, etc. are drawn from the same
   register with the same ordering.
8. **Signed and dated.** All four templates carry an author and
   a date; the external template additionally carries a version
   and checksum.
9. **No contradictions across templates.** An automated check
   (even just a reviewer) compares headline numbers across
   templates; a mismatch is a bug.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Source-of-truth state record | Absent | Ad hoc notes | Structured, versioned |
| Executive one-pager template | Absent | Multi-page | One page with target vs current |
| Engineering brief template | Absent | Status only | Bet-by-bet with evidence and follow-up |
| Product brief template | Absent | Engineering-language | Translated, dated, flag-named |
| External / regulator template | Absent | Marketing-tone | Artefact-grounded, non-promissory |
| Composition rule explicit | Not stated | Vague | Rule set per template |
| Worked example for each | Missing for ≥2 | 2 templates | All four |
| Risk consistency across templates | Inconsistent | Partial | Drawn from the same register |
| Review checklist per template | Absent | Generic | Template-specific |
| Signed and dated | Absent | Signed only | Signed, dated, versioned |

A reference-quality submission scores **≥ 14/20** with no zero rows.

## 5. Common mistakes

- **Writing each briefing from scratch.** The state record is the
  deliverable that unlocks compounding; without it, every
  briefing is a re-write.
- **One template fits all audiences.** Executives do not read a
  3-page engineering brief; peers mistrust a one-page summary.
- **Marketing language in the engineering brief.** Peers read
  the engineering brief to calibrate their trust in the team;
  marketing phrasing erodes it.
- **Engineering language in the product brief.** Partners do
  not care about the loss function; they care about the date
  and the user-visible effect.
- **Promises in the regulator brief.** Regulators read for
  evidence, not intent; promissory language becomes a future
  liability.
- **Omitting cuts.** All four audiences benefit from knowing
  what was cut; the product partner most of all, because the
  cuts become the no-answers to upcoming asks.
- **Different headline numbers across templates.** A single
  source of truth prevents this; the review step is where the
  bug is caught.
- **No dates on asks.** "We need a decision soon" is not an ask;
  a dated ask is.
- **No version on the external brief.** Regulators compare
  versions; an unversioned brief turns every edit into an
  implicit new claim.
- **Confidential information in the wrong template.** Personnel
  notes, open legal matters, pre-decisional thinking belong in
  the state record's confidential annex, not in any briefing.

## 6. References

- **Will Larson — *An Elegant Puzzle*, chapter on writing a
  weekly staff-engineer status update.** The format of the
  executive one-pager draws from this discipline.
- **Camille Fournier — *The Manager's Path*.** The audience-
  matching framing used in the engineering-vs-product-vs-
  executive split.
- **NIST AI Risk Management Framework — Govern Function.**
  Communication to internal and external stakeholders is an
  explicit Govern outcome. <https://www.nist.gov/itl/ai-risk-management-framework>
- **Google SRE Workbook — Chapter 9: On-Call.** The post-incident
  communication framing; the regulator-facing brief inherits
  the "evidence over narrative" discipline. <https://sre.google/workbook/on-call/>
- **OWASP Machine Learning Security Top 10.** The engineering
  brief's security section inherits ML01–ML10 vocabulary.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** The regulator-facing brief's "model risk"
  rows cite ATLAS when describing the adversarial-ML threat
  surface. <https://atlas.mitre.org/>
- **European Commission — Digital Services Act transparency
  reporting templates.** The structural reference for the
  external brief. <https://digital-strategy.ec.europa.eu/en/policies/digital-services-act-package>
- [exercise-01 — multi-team roadmap](../exercise-01-multi-team-recsys-roadmap-authoring/SOLUTION.md)
  — the content the engineering brief summarises.
- [exercise-03 — paper-reading rotation](../exercise-03-paper-reading-rotation-operation-plan/SOLUTION.md)
  — the research digest that sometimes becomes an attachment to
  the engineering brief.
- [exercise-05 — portfolio risk register](../exercise-05-portfolio-recsys-risk-register-authoring/SOLUTION.md)
  — the artefact the risk section in every briefing draws from.
- [mod-112 exercise-06 — DSA / AI Act obligation map](../../mod-112-fairness-diversity-and-responsible-recsys/exercise-06-dsa-and-eu-ai-act-recsys-obligation-to-engineering-artifact-map/SOLUTION.md)
  — the artefact cross-referenced from the external brief.
