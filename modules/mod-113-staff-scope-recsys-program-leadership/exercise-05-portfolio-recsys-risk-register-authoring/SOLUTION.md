# exercise-05 — Portfolio Recsys Risk Register Authoring — Reference Solution

## 1. Solution overview

A recsys **risk register** is the staff engineer's inventory of
what could go wrong across the recsys portfolio, what each risk
would cost, who owns the mitigation, and what signals would
tell us a risk is going from paper to live. It is the counterpart
to the roadmap (see [exercise-01](../exercise-01-multi-team-recsys-roadmap-authoring/SOLUTION.md)):
the roadmap says what we are going to build; the register says
what might break it.

A reference-quality register is **portfolio-wide** — it spans
the ML-system risks (data, model, feature parity, bias),
operational risks (serving reliability, training-pipeline
breaks), security risks (OWASP ML Top 10, MITRE ATLAS tactics),
regulatory risks (DSA / AI Act obligations, jurisdictional
laws), and organisational risks (key-person dependence, roadmap
critical path). It integrates with external frameworks —
**NIST AI RMF**, **OWASP ML Top 10**, **MITRE ATLAS** — rather
than re-inventing a taxonomy.

A reference-quality submission produces:

1. A **risk taxonomy** cross-walked to NIST AI RMF (Govern,
   Map, Measure, Manage), OWASP ML Top 10, and MITRE ATLAS.
2. The **register itself** as a structured table, one row per
   risk, with the canonical fields.
3. A **scoring rubric** so that likelihood and impact are
   assigned consistently across rows.
4. A **review cadence** — who reviews, how often, and what
   triggers a re-score.
5. A **worked worked set** of 10-15 risks, specialised to a
   realistic recsys portfolio (the same scenario used in
   exercise-01).

Related solutions:

- [exercise-01 — multi-team roadmap](../exercise-01-multi-team-recsys-roadmap-authoring/SOLUTION.md)
  — the plan the register protects.
- [exercise-02 — build-vs-adopt](../exercise-02-build-vs-adopt-defence-for-the-stack/SOLUTION.md)
  — adopted systems become **third-party risk** rows.
- [exercise-03 — paper-reading rotation](../exercise-03-paper-reading-rotation-operation-plan/SOLUTION.md)
  — the research watch feeds "watch" entries into the register.
- [exercise-04 — cross-audience briefings](../exercise-04-cross-audience-briefing-templates/SOLUTION.md)
  — the top-N rows of the register are what each briefing's
  risk section renders.
- [mod-112 exercise-06 — DSA / AI Act obligation map](../../mod-112-fairness-diversity-and-responsible-recsys/exercise-06-dsa-and-eu-ai-act-recsys-obligation-to-engineering-artifact-map/SOLUTION.md)
  — the map's gap register feeds the regulatory rows of this
  register.

## 2. Worked implementation

### 2.1 Taxonomy and framework cross-walk

A recsys register has six top-level categories. Each row in the
register is tagged with a primary category and, optionally,
with cross-walk identifiers from the external frameworks.

| Category | Examples | NIST AI RMF function | OWASP ML Top 10 | MITRE ATLAS |
|---|---|---|---|---|
| **Data** | Training data drift; labelling bias; stale snapshots; privacy regression | Map (3.x), Measure (2.x) | ML02 Data Poisoning; ML04 Training Data Leakage; ML07 Transfer Learning Attacks | Tactic: Resource Development, Initial Access |
| **Model** | Offline-online gap; calibration drift; failure to converge; multitask-task conflict | Measure (2.x), Manage (4.x) | ML01 Input Manipulation; ML03 Model Inversion; ML05 Membership Inference; ML08 Model Theft | Tactic: ML Model Access; Impact |
| **Operations / serving** | Latency breach; ANN-index corruption; feature-store parity; training-pipeline break; backfill-safe deploy failure | Manage (4.x) | ML09 Output Integrity | Tactic: Execution; Impact |
| **Security / adversarial** | Scraping; prompt injection into retrieval-augmented pipeline; adversarial inputs | Govern (1.x), Measure (2.x), Manage (4.x) | ML01, ML06 Supply Chain, ML10 Model Poisoning | Full matrix |
| **Regulatory / responsibility** | DSA / AI Act obligations; jurisdictional (NYC LL144, CO SB 24-205, state privacy laws); fairness guardrail breach; cross-border data; children's safety | Govern (1.x), Map (3.x) | — | — |
| **Organisational** | Key-person; roadmap critical path; vendor lock-in; team morale | Govern (1.x) | ML06 (supply chain overlap) | — |

The cross-walk is the register's most defensible choice. Rather
than invent a bespoke taxonomy, each row points at the external
framework an auditor or peer will recognise. The register is
*about* the portfolio; the framework names make the register
*reviewable*.

### 2.2 Row structure (canonical fields)

Every row has the following fields. A row without any of them is
rejected by the review.

| Field | Type | Notes |
|---|---|---|
| **ID** | `RISK-<category>-<N>` | Stable identifier for cross-reference from roadmap, briefings, audit docs |
| **Title** | Short sentence | One sentence; names the thing that could happen |
| **Description** | 1-3 sentences | What exactly happens, under what conditions |
| **Category** | One of the six above | Primary category |
| **Cross-walk** | NIST / OWASP / ATLAS codes | Zero or more; required for risks where a code applies |
| **Likelihood** | 1-5 | See §2.3 scoring |
| **Impact** | 1-5 | See §2.3 scoring |
| **Expected loss** | Likelihood × Impact | Ordering key |
| **Owner** | Role + name | Un-owned rows rot |
| **Mitigation(s)** | List | Each mitigation references a roadmap bet or runbook |
| **Detection / signal** | List | What observable would tell us this is now live |
| **Status** | Watch / Monitor / Active / Materialised / Closed | See §2.4 |
| **Last reviewed** | Date | Every row reviewed on cadence |
| **Next review** | Date | Explicit, not relative |
| **Reference** | Links | Related exercise solutions, incidents, standards |

### 2.3 Scoring rubric

Likelihood and impact are both 1-5. The rubric fixes the
interpretation so that two different authors score the same row
within one point.

**Likelihood scale.**

| Score | Meaning | Evidence class |
|---|---|---|
| 1 | Not expected in the next 12 months | No precedent inside the org or external; scenario is hypothetical |
| 2 | Unlikely; <20 % chance in 12 months | External precedent exists; no internal precedent |
| 3 | Possible; 20-50 % | External precedent; near-miss internally |
| 4 | Likely; 50-80 % | Internal precedent in prior years; recurring condition |
| 5 | Near-certain; >80 %; known-recurring | Happens on a known cadence (e.g. quarterly drift events) |

**Impact scale.**

| Score | Metric impact | User impact | Regulatory / brand |
|---|---|---|---|
| 1 | <0.1 % on north-star, bounded | Isolated | None |
| 2 | 0.1-0.5 % on north-star, or 1-2 % on a slice | A visible but isolated group | Minor; internal-only |
| 3 | 0.5-2 % on north-star; multiday outage of a secondary surface | Multi-surface user-visible | Regulator notified; investigation possible |
| 4 | 2-5 % on north-star; outage of a primary surface | Broad user-visible; press-noticeable | Statutory investigation opened; audit finding |
| 5 | >5 % on north-star; regulated-content exposure; safety incident | Cross-surface; public-trust event | Fine, injunction, forced divestiture; criminal referral |

Expected loss = likelihood × impact. The register is ordered
descending by expected loss; the **top-5 and top-10** are the
rows that appear in briefings. Rows with expected loss ≥ 15 are
**active** by default.

### 2.4 Status workflow

- **Watch** — plausible, low-signal; reviewed quarterly. Example:
  a flip-trigger from an adopted-system decision that has not
  yet fired.
- **Monitor** — a detection signal is live; reviewed monthly.
  Example: a feature-value drift metric with a threshold alert.
- **Active** — a mitigation is in-flight; reviewed biweekly.
  Example: the Article 38 non-profiling path shipment.
- **Materialised** — the risk happened; linked to the incident.
  Review at post-incident.
- **Closed** — the mitigation shipped and the signal has been
  green for the cadence; closed with reason.

A row cannot skip from **Watch** to **Closed** without passing
through a review; a closed row returning to Active is a new
row with the prior as a reference.

### 2.5 Review cadence

- **Weekly.** Owners of **Active** rows report status; new
  signals are recorded.
- **Monthly.** Staff engineer + security + compliance review the
  **Monitor** rows; promote or demote as warranted.
- **Quarterly.** Full register review. **Watch** rows
  re-evaluated; new rows added from paper-reading action
  register and from the risk workshop; the register is signed
  by the owner, security, compliance.
- **Post-incident.** Any **Materialised** row is reopened in the
  retro; the register is updated with the actual cost and the
  revised likelihood.

Reviews are logged; the register's audit trail is itself an
artefact for the DSA / AI Act obligation map.

### 2.6 Worked register (sample rows)

The sample below uses the same four-team portfolio and
roadmap as [exercise-01](../exercise-01-multi-team-recsys-roadmap-authoring/SOLUTION.md).
Likelihood and impact are the staff engineer's judgement applied
to the rubric; a reviewer may challenge them, and challenge is
part of the exercise.

| ID | Title | Category | Cross-walk | L | I | Exp.Loss | Owner | Mitigation(s) | Detection | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| RISK-DATA-01 | Session-feature drift corrupts ranker inputs | Data | OWASP ML09; NIST Measure 2.3 | 4 | 4 | 16 | MLOps lead | S1 feature-store parity CI; monthly drift report | Daily drift alert >0.5 % on gold set | Monitor |
| RISK-DATA-02 | Labelling pipeline mis-attributes long-session dwell | Data | NIST Measure 2.4 | 2 | 4 | 8 | Ranking lead | Shadow-label run; monthly label QA sample | Label-QA sample disagreement >5 % | Monitor |
| RISK-MODEL-01 | Multitask ranker M1 reports offline lift that does not reproduce online | Model | OWASP ML01 (indirectly); NIST Measure 2.5 | 3 | 3 | 9 | Ranking lead | Counterfactual eval harness (M3); interleaving pre-check (mod-110 ex-02) | Interleaving vs offline-eval disagreement | Monitor |
| RISK-MODEL-02 | Calibration drift on long-tail items | Model | NIST Measure 2.11 | 3 | 3 | 9 | Ranking lead | Calibrated reranker (A2); ratio-of-rating-distributions monitor (mod-112 ex-03) | Weekly calibration dashboard | Active |
| RISK-OPS-01 | ANN index corruption causes retrieval blank slate | Ops | OWASP ML09; ATLAS Execution | 2 | 5 | 10 | Platform lead | Dual-index deploy; shadow queries; checksum-on-build | Load balancer error-rate alert | Monitor |
| RISK-OPS-02 | Serving p99 exceeds 50 ms budget on hot content | Ops | NIST Manage 4.2 | 3 | 3 | 9 | Serving lead | p99 alert; per-surface error budget | Alert from mod-111 serving monitor | Monitor |
| RISK-SEC-01 | Adversarial prompt injection into retrieval-augmented narrative surface | Security | OWASP ML01; ATLAS Evasion (`AML.T0043`) | 3 | 3 | 9 | Security + LLM lead | Input filter; retrieval-provenance tagging; refusal eval harness; see mod-109 | Red-team weekly set; user reports | Active |
| RISK-SEC-02 | Training data poisoning via public creator uploads | Security | OWASP ML02; ATLAS `AML.T0020` Poison Training Data | 2 | 5 | 10 | Security lead | Data-source allow-list; offline-data integrity check; quarantine for new creators under threshold | Spike alerts on content-origin mix | Watch |
| RISK-SEC-03 | Vendor supply-chain compromise in adopted ANN serving | Security | OWASP ML06; ATLAS `AML.T0010` ML Supply Chain Compromise | 2 | 4 | 8 | Platform lead | Pin + sign + verify artefacts; SBOM; incident playbook; flip-trigger on build-vs-adopt (ex-02) | Dependency-scan alerts | Watch |
| RISK-REG-01 | DSA Article 38 non-profiling path leaks profiling features | Regulatory | DSA Reg (EU) 2022/2065 Art. 38; NIST Govern 3.1 | 2 | 5 | 10 | Compliance + Platform | Unit tests prove the serving path consumes no profiling features; quarterly audit; see mod-112 ex-06 | Compliance test; audit log | Active |
| RISK-REG-02 | DSA Article 34 systemic-risk-assessment slips past annual deadline | Regulatory | DSA Reg (EU) 2022/2065 Art. 34 | 2 | 4 | 8 | Compliance lead | Quarterly draft milestones; executive sign-off calendared; see mod-112 ex-06 | Milestone calendar | Monitor |
| RISK-REG-03 | AI Act Annex III classification for employment-matching surface changes | Regulatory | AI Act Reg (EU) 2024/1689 Annex III | 2 | 5 | 10 | Compliance + Product | Re-run the Annex III classifier each quarter; risk-management artefacts pre-staged; see mod-112 ex-06 and ex-07 | Annex III sweep each quarter | Active |
| RISK-REG-04 | NYC LL144 bias audit for the employment-matching surface slips its annual deadline | Regulatory | NYC LL144 | 1 | 4 | 4 | Compliance lead | Audit vendor engaged; see mod-112 ex-07 | Audit vendor milestone | Monitor |
| RISK-ORG-01 | Single staff engineer is the sole-owner of the ranking critical path | Organisational | NIST Govern 1.2 | 4 | 3 | 12 | Engineering director | Written design doc per subsystem; buddy-shadow rotation; successor plan | 1:1 cadence; knowledge-map review | Active |
| RISK-ORG-02 | Vendor roadmap for adopted ANN diverges from needs | Organisational | OWASP ML06; flip-trigger from ex-02 | 2 | 4 | 8 | Platform lead | Flip-trigger documented; quarterly roadmap-watch; in-house build re-costed yearly | Vendor roadmap review | Watch |

Top-5 by expected loss: RISK-DATA-01 (16), RISK-ORG-01 (12),
RISK-OPS-01 (10), RISK-SEC-02 (10), RISK-REG-01 (10). These
are the rows that go into the executive briefing for the
period.

Bottom notes on specific rows:

- **RISK-DATA-01** is the highest-scored row because the
  mitigation (S1) is on the roadmap's critical path; if S1
  slips, likelihood rises to 5 and the row moves from Monitor to
  Active. Direct linkage between the roadmap cell and the risk
  is the point.
- **RISK-SEC-02 — Training data poisoning.** Likelihood 2 because
  the org's data sources are bounded and vetted; impact 5
  because the counterfactual (an inference-time label corruption
  with no detection) would be undetectable for a release cycle.
  This row is the worked example from [mod-112
  exercise-06](../../mod-112-fairness-diversity-and-responsible-recsys/exercise-06-dsa-and-eu-ai-act-recsys-obligation-to-engineering-artifact-map/SOLUTION.md)
  under the AI Act Article 15 (robustness / cybersecurity)
  obligations.
- **RISK-REG-03 — AI Act Annex III** is kept **Active** rather
  than Monitor because a change in Annex III classification
  triggers the full high-risk obligation stack (Articles 9–15);
  a quarterly re-sweep is justified by the asymmetry of the cost.
- **RISK-ORG-01** is almost always the highest-ranked
  organisational row in a growing team; the mitigations are
  boring (write it down; have a successor plan) which is why it
  gets neglected. Writing the row surfaces the neglect.

### 2.7 How the register integrates with other artefacts

- **Roadmap ([exercise-01](../exercise-01-multi-team-recsys-roadmap-authoring/SOLUTION.md)).**
  Every roadmap bet that is a mitigation points at the risk ID;
  every risk row's mitigation points at the roadmap bet. A
  missing cross-link is a bug.
- **Build-vs-adopt ([exercise-02](../exercise-02-build-vs-adopt-defence-for-the-stack/SOLUTION.md)).**
  Adopted systems generate RISK-SEC and RISK-ORG rows (supply
  chain; vendor lock-in); flip-triggers become detection signals.
- **Paper-reading ([exercise-03](../exercise-03-paper-reading-rotation-operation-plan/SOLUTION.md)).**
  The "Watch" entries in the action register become new rows at
  the quarterly review.
- **Briefings ([exercise-04](../exercise-04-cross-audience-briefing-templates/SOLUTION.md)).**
  The executive briefing renders the top-3; the engineering
  brief renders the top-10; the regulator-facing brief renders
  every row with a regulatory cross-walk.
- **Obligation map ([mod-112 exercise-06](../../mod-112-fairness-diversity-and-responsible-recsys/exercise-06-dsa-and-eu-ai-act-recsys-obligation-to-engineering-artifact-map/SOLUTION.md)).**
  Every open gap in the map is a row in the register until the
  artefact is in place.

## 3. Validation steps

1. **Every row has an ID, owner, mitigation, and detection.**
   Rows with any field missing are rejected.
2. **The cross-walk is used, not decorative.** Every security
   or model risk has an OWASP ML Top-10 or MITRE ATLAS code;
   every regulatory risk has a specific article.
3. **Likelihood and impact are rubric-scored.** A row with a
   score and no justification is a guess.
4. **The register is ordered by expected loss.** Not by category,
   not by author's interest. Ordering is the ranking.
5. **Top-5 rows match the briefings.** The executive one-pager's
   top-3 is the register's top-3; the engineering brief's top-10
   is the register's top-10.
6. **Cross-link to the roadmap is bidirectional.** Every
   mitigation names a roadmap bet; every roadmap bet with a
   risk-mitigation purpose names a risk ID.
7. **Quarterly review happens on cadence.** A register last
   reviewed six months ago is stale; the review log is the
   artefact.
8. **Signed and dated.** Signatures: staff engineer (owner),
   security, compliance. The register is a joint artefact.
9. **Materialised rows feed the retro.** When a row
   materialises, the retro updates the register with actual
   cost; the rubric is calibrated by the comparison.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Taxonomy with external cross-walk | Not stated | Named | Six categories + NIST / OWASP / ATLAS tagging |
| Canonical row structure | Ad hoc | Partial | All 15 fields, enforced on review |
| Scoring rubric | None | Vague | 1-5 on likelihood + impact with calibration anchors |
| Status workflow | None | Simple | Watch / Monitor / Active / Materialised / Closed with cadence |
| Review cadence | None | Quarterly only | Weekly + monthly + quarterly + post-incident |
| Cross-link to roadmap | Missing | One-way | Bidirectional and audited |
| Cross-link to obligation map | Missing | Some rows | Every regulatory row links to a specific article |
| Materialised-incident loop | Not addressed | Mentioned | Retro updates the register; rubric is calibrated |
| Organisational risks present | Omitted | Key-person only | Key-person + vendor + roadmap-critical-path |
| Signed and dated | Absent | Signed only | Signed by owner + security + compliance, dated |

A reference-quality register scores **≥ 14/20** with no zero rows.

## 5. Common mistakes

- **Register that contains only the fun risks.** A register
  that has no organisational or regulatory rows is the staff
  engineer's blind spot. Make it comprehensive or do not call
  it a portfolio register.
- **Inventing a bespoke taxonomy.** External reviewers read
  NIST / OWASP / ATLAS; forcing them to translate wastes their
  attention and signals newness. Use the cross-walk.
- **Likelihood and impact as 1-10.** More granularity is not
  more precision; it hides disagreement. 1-5 is enough to rank;
  more encourages false precision.
- **Ordering by category rather than expected loss.** A reader
  who wants to triage reads the top rows; a category grouping
  pushes the triage back on them.
- **No bidirectional link to the roadmap.** A mitigation that
  points at nothing is a hope; a roadmap bet that is a risk
  mitigation but is not labelled as such is undefended under
  cuts.
- **"Owner: the team".** Un-named owners abdicate. A role
  (e.g. ranking lead) plus a name is the floor.
- **No detection signal.** A risk with no signal has no exit
  from the "Watch" status; it will stay there until it
  materialises.
- **One-time write.** A register that was written once and
  never reviewed is a document, not a register. The cadence is
  the thing.
- **Marketing language.** "We are confident that…" is not a
  likelihood; 3/5 with a calibration anchor is.
- **Hidden regulatory risk.** Regulatory risks are tempting to
  under-score because they are legal, not technical. The impact
  side of the rubric is where the asymmetry lives; score them
  at 4 or 5 and let the mitigation justify a low likelihood.
- **Materialised rows not reopened in retros.** The register is
  calibrated by post-incident updates; skipping the retro
  freezes the scoring at its most wrong moment.

## 6. References

- **NIST AI Risk Management Framework (NIST AI 100-1, 2023).**
  Govern / Map / Measure / Manage functions; the substrate for
  the taxonomy cross-walk. <https://www.nist.gov/itl/ai-risk-management-framework>
- **NIST AI RMF Playbook.** Practical guidance on operationalising
  the framework. <https://airc.nist.gov/AI_RMF_Knowledge_Base/Playbook>
- **OWASP Machine Learning Security Top 10.** The vocabulary for
  the security and model-risk rows (ML01–ML10). <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** The adversarial-ML threat matrix used for
  security-row cross-walk (`AML.T####`). <https://atlas.mitre.org/>
- **ISO/IEC 23894:2023 — Information technology — Artificial
  intelligence — Guidance on risk management.** ISO's AI
  risk-management standard; complementary to the NIST framework.
  <https://www.iso.org/standard/77304.html>
- **ISO 31000:2018 — Risk management — Guidelines.** The generic
  risk-management substrate; the scoring rubric adapts the
  likelihood/impact axes. <https://www.iso.org/iso-31000-risk-management.html>
- **Regulation (EU) 2022/2065 — Digital Services Act.** The
  regulatory substrate for the DSA rows. <https://eur-lex.europa.eu/eli/reg/2022/2065/oj>
- **Regulation (EU) 2024/1689 — Artificial Intelligence Act.**
  The regulatory substrate for the AI Act rows. <https://eur-lex.europa.eu/eli/reg/2024/1689/oj>
- **Google SRE Workbook — Chapter 5: Alerting on SLOs; Chapter
  9: On-Call.** The detection-signal discipline. <https://sre.google/workbook/>
- **Will Larson — *An Elegant Puzzle*, chapters on engineering
  strategy and known-unknowns.** The organisational-row framing.
- [exercise-01 — multi-team roadmap](../exercise-01-multi-team-recsys-roadmap-authoring/SOLUTION.md)
  — the plan the register protects.
- [exercise-02 — build-vs-adopt](../exercise-02-build-vs-adopt-defence-for-the-stack/SOLUTION.md)
  — the flip-triggers that become register detection signals.
- [exercise-03 — paper-reading rotation](../exercise-03-paper-reading-rotation-operation-plan/SOLUTION.md)
  — the research-watch feed into new "Watch" rows.
- [exercise-04 — briefings](../exercise-04-cross-audience-briefing-templates/SOLUTION.md)
  — the artefact the top-N rows render into.
- [mod-112 exercise-06 — DSA / AI Act obligation map](../../mod-112-fairness-diversity-and-responsible-recsys/exercise-06-dsa-and-eu-ai-act-recsys-obligation-to-engineering-artifact-map/SOLUTION.md)
  — the obligation map whose open gaps become regulatory rows.
- [mod-112 exercise-07 — NYC LL144 bias audit](../../mod-112-fairness-diversity-and-responsible-recsys/exercise-07-nyc-ll144-bias-audit-recipe-for-employment-matching/SOLUTION.md)
  — the parallel U.S. jurisdictional artefact behind RISK-REG-04.
