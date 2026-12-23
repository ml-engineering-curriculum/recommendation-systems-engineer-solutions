# exercise-07 — NYC Local Law 144 Bias-Audit Recipe for Employment Matching — Reference Solution

## 1. Solution overview

New York City Local Law 144 of 2021 (and the Department of
Consumer and Worker Protection's Final Rule implementing it,
in force **5 July 2023**) regulates the use of **Automated
Employment Decision Tools (AEDTs)** to *substantially assist or
replace* discretionary decisions in hiring or promotion for
candidates who reside in New York City. An employer or employment
agency that uses an AEDT must:

1. Commission an **independent bias audit** of the AEDT in the
   last year before use.
2. Publish a **summary of the most recent bias audit** on the
   employer's or employment agency's website.
3. Notify candidates and employees at least **10 business days**
   before use that an AEDT will be used, what data categories
   it uses, and how to request an alternative selection process
   or accommodation.

For a recommender-systems engineer whose output is used as an
AEDT (candidate ranking in a job marketplace, recruiter-side
match score, auto-sourced candidate lists), the engineering
deliverable is the **recipe** that makes the bias audit feasible,
repeatable, and inspectable:

- A data-flow and scoring-pipeline description complete enough
  for an independent auditor to compute the metrics in the Final
  Rule.
- A pre-registered **evaluation protocol** (categories,
  intersectional categories, datasets, thresholds).
- The **impact-ratio and selection-rate metrics** the Final Rule
  requires, with 95 % CIs and subgroup breakdowns.
- A **published-summary template** and the engineering workflow
  that keeps the summary current.
- Candidate-notice and alternative-process workflows wired into
  the product.

The reference solution does **not** aim to replace the
independent auditor's work; it defines the artefact an auditor
needs from the engineering team to produce a defensible audit.

Related solutions:

- [exercise-06 — DSA / EU AI Act obligation map](../exercise-06-dsa-and-eu-ai-act-recsys-obligation-to-engineering-artifact-map/SOLUTION.md)
  — the EU parallel; under the AI Act employment matching is
  Annex III high-risk.
- [exercise-01 — exposure fairness evaluation](../exercise-01-exposure-fairness-eval-with-singh-joachims-and-diaz-expected-exposure/SOLUTION.md)
  — the exposure framing that complements the DCWP's impact-
  ratio framing.
- [exercise-05 — IPS debiasing](../exercise-05-popularity-and-selection-bias-debiasing-with-ips/SOLUTION.md)
  — the debiasing lever most often reached for when the audit
  shows disparate impact.
- Mod-110 [exercise-01 — offline metric slate](../../mod-110-evaluation-and-online-experimentation/exercise-01-offline-metric-slate-authoring-with-wilson-cis/SOLUTION.md)
  — where the impact-ratio joins the slate and gates releases.

## 2. Worked implementation

### 2.1 Scope determination

The audit obligation exists only if the recsys is an **AEDT
substantially assisting or replacing a discretionary decision**
in hiring or promotion. That's a legal determination; it needs
a documented answer with named counsel review. Two common
patterns:

- **Recruiter-facing ranker.** The recsys ranks applicants shown
  to a human recruiter who always picks. If the recruiter almost
  always picks the top-N, the ranker is substantially assisting;
  if the recruiter routinely reorders and picks mid-list, less
  so. The DCWP Final Rule's examples are informative; the legal
  determination is the employer's.
- **Candidate-facing job matcher.** The recsys recommends jobs
  to candidates and the candidate decides whether to apply. The
  AEDT is in the candidate's funnel, so it meets the "use" test
  if it is substantially assisting the *employer's* decision —
  for example, by routing the candidate's application into the
  recruiter's queue.

Record the determination and the reasoning. If the system is
**not** an AEDT, the audit obligation does not apply — but the
analysis that reached that conclusion is part of the record.

### 2.2 Protected categories and intersectional categories

The DCWP Final Rule is explicit: the bias audit calculates
selection rates and impact ratios across the following
categories, and across sex **×** race/ethnicity intersections:

- **Sex** categories: Male, Female (as reported by candidates).
- **Race/ethnicity** categories: Hispanic or Latino; non-Hispanic
  or non-Latino broken down into White, Black or African
  American, Native Hawaiian or Other Pacific Islander, Asian,
  Native American or Alaska Native, Two or More Races.
- **Intersectional** categories: each sex × race combination.

The data source is **either**:

- **Historical data** from the AEDT's use within the last year.
- **Test data**, explained and justified, when historical data
  is insufficient or when the AEDT has not yet been used.

If historical data has fewer than the minimum threshold the
Final Rule specifies for a category, the auditor may supplement
with test data; the summary must disclose which numbers come
from which data source.

### 2.3 Scoring-pipeline and data-flow description for the auditor

The auditor cannot compute the metrics without a precise
description of what the AEDT does. The engineer's job is to
produce the description:

```markdown
# AEDT data-flow for audit — <system>, <version>, <date>

## Inputs
- Applicant features: <list each feature, source, type>
- Model version: <id>, trained on <training window>, retraining
  cadence <daily|weekly>
- Post-processing: <reranker, filter, business rules>

## Outputs
- Score: <range, calibration if any>
- Selection decision: "shown to recruiter top-N", N=<number>,
  derived from <threshold or top-K rule>

## Protected-attribute source
- Self-reported during application
- Storage: <table>, retention: <period>
- Linkage to AEDT output: by applicant id, join documented at
  <SQL file>

## Selection event
- The "selection" observed for impact-ratio purposes is
  <definition — e.g. "applicant appeared in the recruiter's
  top-N queue">. The definition was agreed with the independent
  auditor on <date>.
```

A reviewer must be able to follow this description to a line
of code and a stored artefact. "The model does matching" is
not a description; the above table is.

### 2.4 Selection rates and impact ratios

The Final Rule's core metric is the **impact ratio**: for each
category, the selection rate is `selected / applicants in that
category`; the impact ratio is `selection rate in category /
selection rate in the reference category` (the reference is the
category with the highest selection rate).

The U.S. Equal Employment Opportunity Commission's **four-fifths
rule** (29 CFR §1607.4(D)) is the traditional threshold: an
impact ratio below 0.80 is evidence of disparate impact. The
DCWP Final Rule requires reporting the impact ratios **but does
not set a pass/fail threshold**; the four-fifths rule is a
commonly-cited benchmark, not a statutory line.

```python
# audit/impact.py
from __future__ import annotations
import numpy as np
import pandas as pd


def selection_rate(df: pd.DataFrame, group_col: str, selected_col: str = "selected") -> pd.DataFrame:
    """Per-group count, selected, rate."""
    g = df.groupby(group_col).agg(
        n_applicants=(selected_col, "size"),
        n_selected=(selected_col, "sum"),
    )
    g["rate"] = g["n_selected"] / g["n_applicants"]
    return g


def impact_ratios(rates: pd.DataFrame) -> pd.DataFrame:
    """Impact ratio = rate / max(rate). Reference row has ratio = 1."""
    ref = rates["rate"].max()
    out = rates.copy()
    out["impact_ratio"] = out["rate"] / ref if ref > 0 else np.nan
    out["reference"] = out["rate"] == ref
    return out


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial rate — avoids collapsing CI
    on tiny-n groups, which is the whole point for intersectional cells."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))
```

The audit report must include **confidence intervals** on the
selection rates. Impact ratios whose CIs include 1.0 are not
significantly different from the reference and should be
reported as such — a bare point estimate below 0.80 on a group
with 15 applicants is noise.

Intersectional cells (e.g. "Hispanic or Latino × Female") often
have small counts; Wilson intervals are the right default, not
Normal-approximation intervals.

### 2.5 Reference calculation on test data

A synthetic example that exercises the full pipeline:

```python
import pandas as pd
from audit.impact import selection_rate, impact_ratios, wilson_ci

# Columns: sex (M/F), race (Hispanic or Latino / non-Hispanic X),
# selected (0/1 — appeared in recruiter top-N)
df = pd.read_parquet("audit/data/historical-2026.parquet")

# Sex
sex_rates = selection_rate(df, "sex")
sex_report = impact_ratios(sex_rates)

# Race / ethnicity
race_rates = selection_rate(df, "race")
race_report = impact_ratios(race_rates)

# Intersectional
df["sex_race"] = df["sex"].astype(str) + " × " + df["race"].astype(str)
isr_rates = selection_rate(df, "sex_race")
isr_report = impact_ratios(isr_rates)

# Attach Wilson CIs
for rep in (sex_report, race_report, isr_report):
    cis = [wilson_ci(int(r["n_selected"]), int(r["n_applicants"])) for _, r in rep.iterrows()]
    rep["rate_ci_lo"] = [c[0] for c in cis]
    rep["rate_ci_hi"] = [c[1] for c in cis]
```

### 2.6 Published summary template

The summary that goes on the employer's public site is a
condensed version of the auditor's report. The DCWP Final Rule
specifies elements including the date of the audit, the
distribution date of the AEDT, the selection rates and impact
ratios for each category and intersection, the number of
individuals in each category, and the data source. A clean
template:

```markdown
# Bias audit summary — <AEDT name>, version <v>

- Date of audit: <YYYY-MM-DD>
- Distribution date of the AEDT: <YYYY-MM-DD>
- Independent auditor: <name, affiliation>
- Data source: historical use between <YYYY-MM-DD> and <YYYY-MM-DD>
  (plus test data, if applicable, for categories below minimum)

## Selection rates and impact ratios — Sex
| Category | N applicants | N selected | Rate | 95 % CI | Impact ratio | Reference |
|---|---|---|---|---|---|---|
| Male | … | … | … | … | … |  |
| Female | … | … | … | … | … | ✓ |

## Selection rates and impact ratios — Race / ethnicity
<table with all categories>

## Selection rates and impact ratios — Sex × Race
<table with all intersections; note the ones below minimum threshold where applicable>

## Scoring categories (if the AEDT scores rather than classifies)
<score bucket impact ratios per the Final Rule>

## Notes
- Categories with N applicants below <threshold> are reported but
  CIs are wide; readers should interpret with care.
- Reference category is the one with the highest selection rate
  in each table.
```

### 2.7 Candidate notice and alternative-process workflow

LL 144 requires a **candidate notice** at least 10 business days
before use. The engineering artefacts:

- A **pre-application banner** on the job posting that discloses
  the use of an AEDT, the categories of data it uses, and a link
  to the bias-audit summary.
- An **alternative selection process** request endpoint — a
  flow that routes an applicant who requests it to a non-AEDT
  path (human review).
- **Audit logs** that record which candidates saw the notice and
  which requested an alternative process.

The alternative-process path is a product-level fallback, not a
model-level one — it must not re-use the AEDT's score. Unit-test
this (same pattern as the DSA Article 38 non-profiling test in
[exercise-06](../exercise-06-dsa-and-eu-ai-act-recsys-obligation-to-engineering-artifact-map/SOLUTION.md)).

### 2.8 Operational rhythm

- **Annual audit cadence.** The audit must be less than 1 year
  old at the time of use. Schedule the audit to complete
  comfortably before the anniversary.
- **Trigger events for a re-audit.** Material changes to the
  AEDT — new features, new model architecture, new training
  data categories, meaningful shifts in the deployed scoring
  distribution — reset the clock from an engineering-prudence
  perspective, whether or not the law reopens it. Document the
  change-control policy.
- **Protected-attribute data pipeline.** Protected-attribute
  data is a privacy-sensitive input to the audit. Store it with
  the same access controls as any PII, retain only what is
  needed for the audit period, and document the retention
  schedule in the audit report's methodology section.
- **Independence.** The auditor is "independent" — not an
  employee, contractor, or someone with a financial interest in
  the development of the AEDT. Engineering supplies data and
  interface; it does not do the audit.

## 3. Validation steps

1. **AEDT-use determination is documented.** Named counsel
   review, date, and rationale.
2. **The selection event is defined once and used consistently.**
   "Selected" means the same thing in the historical data, the
   impact-ratio calculation, and the summary. Changing definitions
   mid-audit invalidates the report.
3. **CIs are reported.** Point estimates without CIs mislead on
   small intersectional cells.
4. **Wilson CIs on small-N cells.** Normal-approximation CIs
   understate uncertainty when `n·p·(1-p) < 5`.
5. **Minimum-threshold cells disclosed.** Cells below the
   Final Rule's minimum are reported with a clear caveat or
   supplemented with test data.
6. **Four-fifths threshold is a benchmark, not law.** The
   summary must not say "this AEDT passed LL 144" based on 0.8;
   LL 144 does not set a pass/fail bar. Disparate impact is a
   legal determination.
7. **Candidate notice and alternative process are wired.**
   A staging test proves that requesting an alternative process
   routes to a human-only path with no AEDT score reference.
8. **Published summary matches the deployed version.** The
   summary is versioned with the AEDT. A model rollout that
   changes the ranking without rolling the summary is a
   compliance gap.
9. **Access controls on protected-attribute data.** A unit test
   confirms that the AEDT's prediction path cannot read
   protected attributes (the audit uses them; the serving stack
   does not).
10. **Audit repeatable from a frozen data snapshot.** The auditor
   can re-run the calculation from the delivered snapshot and
   match the numbers.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| AEDT-use determination | Absent | Stated | Documented with counsel review and date |
| Data-flow description for the auditor | Absent | Prose | Table that links to code / stored artefacts |
| Categories + intersections (DCWP Final Rule) | Fewer than required | All sex / race | Sex, race, and intersectional cells |
| Impact ratio and selection rate computation | Absent | Point estimates | Point + Wilson CIs + reference category |
| Minimum-threshold handling | Not addressed | Dropped | Supplemented or disclosed per Final Rule |
| Published summary template | Absent | Partial | Date, distribution date, N, rate, impact ratio, auditor, data source |
| Candidate notice | Absent | Mentioned | Implemented 10-business-day banner + audit log |
| Alternative-process route | Absent | Mentioned | Implemented with no AEDT score reference |
| Operational cadence | Not addressed | Annual stated | Annual + change-triggered re-audit policy |
| Independence of the auditor | Not addressed | Mentioned | Role separation documented in the audit record |

A reference-quality submission scores **≥ 14/20** with no zero
rows.

## 5. Common mistakes

- **Treating the four-fifths rule as the legal bar.** LL 144
  does not pass or fail AEDTs at 0.80; it requires the ratios
  to be reported. Disparate impact is a determination under
  federal Title VII and other anti-discrimination law, which the
  employer defends separately.
- **Using the current model to generate test data.** If the test
  data for an AEDT is produced by scoring applicants with the
  same AEDT under evaluation, the audit is circular. Test data
  comes from a representative sample of real applicants or
  realistic synthetic data; its provenance is declared.
- **Reporting only sex and race, not intersections.** The Final
  Rule is explicit about intersectional cells. Dropping them
  because "the numbers are small" is non-compliant *and*
  substantively wrong — intersectional disparities are what the
  intersection captures.
- **Collapsing categories for convenience.** Two-or-More-Races,
  Pacific Islander, and Native American categories often have
  small counts and are tempting to merge. Don't; report them
  with CIs that reflect the small `n` and disclose the minimum-
  threshold handling.
- **Shipping the candidate notice without an audit trail.** The
  notice is a legal obligation; a staging test and an audit log
  are the evidence of compliance.
- **Allowing the alternative process to route back to the
  AEDT.** The alternative-process path must not re-read the
  AEDT's score. Unit-test this.
- **Using protected-attribute data in the model.** The audit
  needs the data; the model must not. Keep the protected-
  attribute pipeline out of the serving path.
- **Publishing a summary that lags the deployed version.** The
  summary must reflect the AEDT currently in use. A rollout
  without a refreshed summary is a compliance gap.
- **Treating the audit as internal ML work.** The audit is
  **independent**. The engineering team supplies the
  description, data access, and computation infrastructure; it
  does not sign the audit.

## 6. References

- **NYC Local Law 144 of 2021.** Legislative text.
  <https://legistar.council.nyc.gov/LegislationDetail.aspx?ID=4344524>
- **NYC Department of Consumer and Worker Protection — Automated
  Employment Decision Tools: Final Rule.** Effective 5 July 2023.
  <https://rules.cityofnewyork.us/wp-content/uploads/2023/04/DCWP-NOA-for-Use-of-Automated-Employment-Decisionmaking-Tools-2.pdf>
- **NYC DCWP — Automated Employment Decision Tools FAQ.** Agency
  guidance on scope, categories, and audit conduct.
  <https://www.nyc.gov/site/dca/about/automated-employment-decision-tools.page>
- **EEOC Uniform Guidelines on Employee Selection Procedures,
  29 CFR Part 1607.** The federal source of the four-fifths
  rule referenced throughout the AEDT discussion.
  <https://www.ecfr.gov/current/title-29/subtitle-B/chapter-XIV/part-1607>
- **EEOC — Select Issues: Assessing Adverse Impact in Software,
  Algorithms, and Artificial Intelligence Used in Employment
  Selection Procedures Under Title VII (2023).** Federal
  guidance on the interaction between algorithmic tools and
  Title VII.
  <https://www.eeoc.gov/laws/guidance/select-issues-assessing-adverse-impact-software-algorithms-and-artificial>
- **OWASP Machine Learning Security Top 10.** `ML04 Membership
  Inference Attack` — the audit pipeline reads protected
  attributes and must be hardened against membership inference.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** `AML.T0024 Exfiltration via ML Inference API`
  — published summaries and audit datasets can expose
  attribute data; design pseudonymisation and aggregation.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework — Govern, Map, Measure,
  Manage functions.** The framework whose Measure function the
  bias-audit artefact populates and whose Govern function the
  audit cadence lives in.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **NIST Special Publication 1270 — Towards a Standard for
  Identifying and Managing Bias in Artificial Intelligence.**
  Reference on bias taxonomy and measurement choices.
  <https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.1270.pdf>
- [exercise-06 — DSA / EU AI Act obligation map](../exercise-06-dsa-and-eu-ai-act-recsys-obligation-to-engineering-artifact-map/SOLUTION.md)
  — the EU parallel for employment-matching surfaces.
- [exercise-01 — exposure fairness](../exercise-01-exposure-fairness-eval-with-singh-joachims-and-diaz-expected-exposure/SOLUTION.md)
  — the exposure framing that complements the DCWP's impact-
  ratio framing.
- [exercise-05 — IPS debiasing](../exercise-05-popularity-and-selection-bias-debiasing-with-ips/SOLUTION.md)
  — the mitigation most often reached for when the audit shows
  disparate impact.
