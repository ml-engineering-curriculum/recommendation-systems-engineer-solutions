# exercise-06 — DSA and EU AI Act Recsys Obligation-to-Engineering-Artefact Map — Reference Solution

## 1. Solution overview

The Digital Services Act (Regulation (EU) 2022/2065, in force
since 17 February 2024 for all in-scope intermediaries) and the
EU AI Act (Regulation (EU) 2024/1689, in force since 1 August
2024 with staged application) place a set of **concrete
obligations** on recommender systems. Translating those
obligations into engineering work requires two separate skills:

- Reading the regulations correctly (which obligations apply to
  **this** service, under **this** designation).
- Picking the **engineering artefact** — a piece of code, a
  document, a test, a runbook — that **evidences** compliance,
  not just describes an intent.

The deliverable for this exercise is the *mapping*: for each
obligation that applies to a recommender system, name the
engineering artefact that satisfies it, who owns it, and how
auditors or supervisors can inspect it. It is **not** legal
advice — the legal interpretation is the compliance team's job.
The engineer's deliverable is making the compliance assertion
**checkable**, so that a reviewer can walk through the mapping
and verify each row.

A reference-quality submission produces:

1. A **scope table** that classifies the service under both
   regulations (DSA tier — intermediary / hosting / online
   platform / VLOP/VLOSE; AI Act risk tier — unacceptable /
   high-risk / limited-risk / minimal) and names the designation
   evidence.
2. The **obligation-to-artefact map** below, specialised to the
   service.
3. A **gap register** of obligations that currently have no
   artefact or a weak artefact, with an owner and a target date.
4. A **supervisor-interaction playbook** for data access requests
   (DSA Article 40 researchers; competent-authority inspections
   under the AI Act).

The mapping is a *design exercise*; the grading rubric at the
end checks whether each row has a concrete, inspectable
artefact and not a prose promise.

Related solutions:

- [exercise-01 — exposure fairness evaluation](../exercise-01-exposure-fairness-eval-with-singh-joachims-and-diaz-expected-exposure/SOLUTION.md)
  — the measurement artefact for the fairness obligations.
- [exercise-02 — MMR / DPP diversification](../exercise-02-mmr-and-dpp-diversification-reranker/SOLUTION.md)
  — one implementation of "recommender without profiling / with
  user controls" for Article 38.
- [exercise-05 — IPS debiasing](../exercise-05-popularity-and-selection-bias-debiasing-with-ips/SOLUTION.md)
  — the training-pipeline artefact that supports "appropriate
  measures to mitigate systemic risks".
- [exercise-07 — NYC LL 144 bias audit](../exercise-07-nyc-ll144-bias-audit-recipe-for-employment-matching/SOLUTION.md)
  — the parallel example for a U.S. jurisdictional audit.

## 2. Worked implementation

### 2.1 Scope classification (step 0)

Both regulations are **tiered**. The obligations below apply
only if the service lands in the matching tier. Submissions
must document, with evidence, which tier the service falls
into.

#### DSA tier (Regulation (EU) 2022/2065)

| Tier | Trigger | Added obligations |
|---|---|---|
| Intermediary | Any mere-conduit / caching / hosting | Terms-of-service transparency, points of contact, transparency reports |
| Hosting | Stores user content | +Notice-and-action, statement-of-reasons |
| Online platform | Hosting with public dissemination (dissemination to the public) | +Recommender-system transparency (Article 27) under *terms*; trader traceability; advertising transparency |
| **VLOP / VLOSE** | Designated by the Commission (currently: ≥ 45 M monthly active EU users; list is published and updated) | +Systemic risk assessment (Article 34) and mitigation (Article 35); non-profiling recommender option (Article 38); audit (Article 37); data access for vetted researchers (Article 40) |

The designation list is maintained by the European Commission and is public; a service self-assessing out of VLOP designation must document how its EU MAU is measured and reconciled with the Commission's criteria.

#### AI Act tier (Regulation (EU) 2024/1689)

The AI Act is **risk-based**. For recommender systems the
relevant questions are:

- Does the system fall under a **prohibited** practice in Article 5 (e.g. manipulative techniques exploiting vulnerabilities, social scoring, certain inferred-emotion uses)? Most product recommenders do not; a dark-pattern recommender might.
- Is the system **high-risk** under Annex III? Recommender surfaces in **employment, workers management, access to self-employment** (Annex III (4)) and recommender surfaces that are **safety components of regulated products** or used in access to education, essential services, law enforcement, migration, or administration of justice are high-risk. A general-interest content recommender is typically **not** high-risk.
- Does the system have **limited-risk transparency** obligations under Article 50 (inform users they are interacting with an AI system where this is not obvious; label AI-generated / deepfake content)?
- Does any component downstream use a **General-Purpose AI model** (Chapter V)? If the service uses an LLM as part of the stack, upstream provider obligations may apply to the model; the downstream deployer still carries its own.

Record the tier *and* the evidence for it. "We believe we're not
high-risk because we are a music recommender" is not evidence;
"we applied the Annex III classifier to each of our seven
deployed recommender surfaces and none matched" is.

### 2.2 Obligation-to-artefact map

Each row names an obligation (by article when the citation is
unambiguous), the engineering artefact that evidences it, where
the artefact lives in the repo / wiki, and the owner.

#### A. DSA Article 27 — Recommender system transparency (online platforms)

| Obligation | Engineering artefact | Where it lives | Owner |
|---|---|---|---|
| Set out in the terms, *in plain and intelligible language*, the main parameters used in the recommender system and any options to modify or influence them | A versioned **"How the <surface> ranks" document** linked from the ToS; written to the parameters that the Policy team can defend as "main". | `/compliance/recsys-transparency-<surface>.md` under version control. | Policy + Ranking lead |
| Any options to modify or influence must be **directly and easily accessible** from the surface | A **"Why am I seeing this?" affordance** and a **"Ranking controls" screen** in the UI; linked from the "How we rank" doc. | Product spec + screenshot library + linked back to the transparency doc. | Product + Platform |

The artefact that fails Article 27 is a transparency document
that says "we rank by relevance and popularity" with no list of
the actual main features and no accessible user controls. The
artefact that passes is a list of the categories of signals
(e.g. "similarity to items you have engaged with", "popularity
among users with similar interests", "recency of the item") with
an exposed control for each category.

#### B. DSA Article 38 — Recommender-system options without profiling (VLOPs / VLOSEs)

| Obligation | Engineering artefact | Where it lives | Owner |
|---|---|---|---|
| For each recommender system, provide at least one option **not based on profiling** within the meaning of Article 4(4) GDPR | A distinct serving path (a recommender configuration) that uses no user-identifier-linked features, documented and reachable from the UI. | `/serving/recommenders/non-profiling.yaml` plus a UI toggle; unit and integration tests prove the path consumes no profiling features. | Platform + Privacy |
| Users must be able to choose and persist this option | A persisted user preference `recommender_profile = none / default`, honoured across sessions, and respected by every recommender surface. | User-settings table + propagated per-request feature-flag. | Platform |

An artefact that satisfies Article 38 is a **tested serving
path** and a **persistent user preference**, not a slider on the
settings page that silently reverts. A "non-profiling" path that
still consumes inferred interests from the user's session cookie
does not satisfy the obligation, no matter what the label says.

#### C. DSA Articles 34 and 35 — Systemic risk assessment and mitigation (VLOPs / VLOSEs)

| Obligation | Engineering artefact | Where it lives | Owner |
|---|---|---|---|
| Diligently identify, analyse and assess systemic risks stemming from the design or functioning of the recommender | A **yearly Systemic Risk Assessment** document per recommender surface; signed by the relevant executive. Risks include illegal content dissemination, fundamental-rights impacts, civic discourse, electoral processes, gender-based violence, protection of minors, public health. | `/compliance/sra-<surface>-<year>.md`; the measurement appendix cites the fairness and exposure evaluations (exercises 01, 02, 05). | Compliance + Model Risk |
| Put in place reasonable, proportionate and effective mitigation measures | A **catalogue of mitigations** with owners, rollout dates, and measurements of effect — each measurement tied to a quantitative metric. | `/compliance/mitigations.yaml`; each mitigation links to an offline/online experiment result. | Ranking + Policy |
| The mitigations and their effects are reported | A **transparency report** chapter that reproduces the metrics before and after the mitigation. | Published transparency report page; archive link in the compliance folder. | Policy |

The engineering mistake that defeats Articles 34–35 is treating
them as a document rather than a measurement — "we introduced
diversification" without a before/after on the actual
diversification metric is an assertion, not evidence.

#### D. DSA Article 40 — Data access for vetted researchers (VLOPs / VLOSEs)

| Obligation | Engineering artefact | Where it lives | Owner |
|---|---|---|---|
| Provide access to data necessary to monitor and assess compliance, to vetted researchers | A **data-access API** with scoped access tokens, logged queries, per-research-plan data schemas, and rate limits. Documented schemas; sensitive fields replaced by hashes or buckets where possible. | `/compliance/data-access/` — OpenAPI spec, retention policy, pseudonymisation runbook. | Data platform + Legal |
| Access must not create undue security, confidentiality, or trade-secret risks | Pseudonymisation and k-anonymity thresholds on the exposed schema; audit log of every researcher query. | Config in the data-access service; the audit log feeds the Article-15 transparency report. | Security + Data platform |

#### E. AI Act transparency (Article 50) and risk-management (Article 9 — if high-risk)

| Obligation | Engineering artefact | Where it lives | Owner |
|---|---|---|---|
| Inform users they are interacting with an AI system (where this is not obvious) | A persistent "Recommended by <system>" label on the surface; model-generated text labelled as AI-generated. | Product spec + UI implementation + screenshot library. | Product |
| Label AI-generated synthetic content (text / image / video) as such; comply with provenance / watermarking requirements where applicable to the surface | Content-provenance pipeline that tags ML-generated artefacts and surfaces the tag at render time (C2PA where applicable). | `/pipeline/provenance/` — generator contracts and verifier. | Content + Product |
| **High-risk only** — establish, implement, document and maintain a risk-management system across the lifecycle | A **Model Risk Register** per high-risk recommender; per-release risk reviews; data-governance documentation (Article 10); technical documentation (Article 11, Annex IV); logging (Article 12); human oversight design (Article 14); accuracy, robustness, cybersecurity (Article 15). | `/compliance/model-risk/<model>/` with sub-docs for each article. | Compliance + ML Platform |

If the surface is **not** high-risk under Annex III, the
Article 9-15 artefacts are good practice but not obligatory.
Still name them — the fact that they are good practice is why
every row in the map is a candidate audit evidence item.

### 2.3 Gap register

Example rows from a realistic internal gap register for a
mid-size platform:

| Obligation | Current artefact | Gap | Owner | Target |
|---|---|---|---|---|
| Article 27 "main parameters" document | Blog post from 2023 | Out of date; does not list new session-based features | Policy | 2026-Q1 |
| Article 38 non-profiling path | None | Must build a parallel serving path | Platform + Privacy | 2026-Q3 |
| Article 34 SRA | Draft 2024, unsigned | Needs executive sign-off and per-risk mitigation measurement | Compliance | 2026-Q2 |

The gap register is the artefact that turns this exercise from
a map into a **plan**. Without it, the map is a snapshot.

### 2.4 Supervisor-interaction playbook

- **Who answers what.** Pre-assign a single point of contact
  per regulator and keep the roster fresh; the DSA (Article 11)
  requires named contacts.
- **Response time commitments.** Draft a per-regulator SLA
  (e.g. acknowledge within 24 h, scope within 72 h, substantive
  response within the statutory deadline).
- **Data-access runbook.** For Article 40 requests, who scopes,
  who approves, who runs the query, who signs the release.
- **Sandbox posture.** If the service's jurisdiction offers a
  regulatory sandbox (the AI Act requires member-state sandboxes
  by August 2026), decide whether to participate and how a
  sandbox-tested feature graduates.
- **Incident disclosure.** The AI Act (Article 73 for high-risk)
  obliges serious-incident reporting. Define "serious incident"
  for each recommender surface, who files, and the channel.

## 3. Validation steps

1. **Every obligation has an artefact, not a prose statement.**
   A row that says "we take fairness seriously" is unchecked; a
   row that points to `/compliance/fairness-metrics/<surface>.md`
   with a measured baseline is checked.
2. **Every artefact has an owner.** Un-owned artefacts rot. The
   owner is a role (Policy, Ranking, Platform), and there is a
   name on the row.
3. **Every artefact has a last-updated date and a review
   cadence.** The SRA (Article 34) is explicitly annual; the
   transparency reports are explicitly periodic; artefacts
   should match the cadence.
4. **Scope table is signed.** The tier classification is a legal
   determination that engineering supports. A table with no
   author and no date is not a determination.
5. **The non-profiling path is actually non-profiling.** Unit
   tests must prove the path consumes no profiling features; a
   checkbox UI that still serves the profiled slate is a
   compliance bug.
6. **The "main parameters" document matches the deployed model.**
   The transparency doc versions with the model; a mismatch
   between the doc and the live ranker's features is a
   reportable gap.
7. **The data-access service logs every query.** The log is the
   audit trail for the Article 40 cooperation; an unlogged query
   is an accountability gap.
8. **A gap register exists and has dates.** A map with no gap
   register is a snapshot; a gap register with no dates is a
   wish list.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Scope classification (DSA tier) | Not stated | Named without evidence | Named + evidence + author + date |
| Scope classification (AI Act risk tier) | Not stated | Named without evidence | Named + Annex III application documented |
| Article 27 "main parameters" artefact | Absent | Prose only | Document with feature list + UI controls |
| Article 38 non-profiling path (if VLOP) | Absent | Toggle only | Distinct serving path + unit tests + persistent preference |
| Article 34 / 35 risk assessment and mitigation | Absent | Document only | SRA + mitigations + measured effect |
| Article 40 data access | Absent | Ad-hoc | API + logging + pseudonymisation |
| AI Act Article 50 transparency | Absent | Blanket label | Per-surface label + synthetic-content provenance |
| Model-risk register (if high-risk) | Absent | Light | Per-article sub-docs |
| Gap register with owners and dates | Absent | Listed | Prioritised with dates and reviewers |
| Supervisor-interaction playbook | Absent | Named contact | Contact + SLA + runbooks for each request class |

A reference-quality submission scores **≥ 14/20** with no zero
rows.

## 5. Common mistakes

- **Treating the mapping as a document rather than a plan.** A
  map without a gap register is a snapshot that nobody will
  update. The map and the register are two artefacts.
- **Assuming "not a VLOP" exempts the service from Articles
  27 and other online-platform obligations.** Online platforms
  (not only VLOPs) have transparency obligations. Only Articles
  34, 35, 37, 38, 40 are VLOP-only.
- **Writing "the ranker uses relevance, popularity, and other
  signals" as the "main parameters" document.** "Other signals"
  is a non-answer; the document must disclose the categories of
  signals specifically.
- **Treating the Annex III classification as self-evident.** A
  platform that lets employers post jobs and users apply has an
  employment-matching surface — Annex III (4) — even if the main
  product is social networking. Walk through each surface.
- **Building an Article 38 toggle that re-reads the user's
  session cookie.** A non-profiling path must *not* consume
  Article 4(4) profiling features, including anything derived
  from an identified-or-identifiable user. Unit-test this.
- **Shipping the "main parameters" doc without a last-updated
  field.** The transparency obligation is ongoing; a stale doc
  is a fresh violation.
- **Letting the SRA be written by Policy with no measurement.**
  Articles 34 and 35 obligations are satisfied by *effective*
  mitigations, which must be measurable — which means they live
  with Ranking and ML Platform, not only with Policy.
- **Skipping the data-access logging.** Without the audit log,
  "we gave vetted researchers access" is an assertion; with the
  log, it's evidence.
- **Confusing AI Act transparency (Article 50) with DSA
  transparency (Article 27 or 15).** They are different
  obligations with different triggers; both can apply to the
  same surface.

## 6. References

- **Regulation (EU) 2022/2065 — Digital Services Act.** Official
  Journal of the EU, L 277, 27.10.2022.
  <https://eur-lex.europa.eu/eli/reg/2022/2065/oj>
- **European Commission — The Digital Services Act package.**
  Official explanatory page, including the list of designated
  VLOPs/VLOSEs.
  <https://digital-strategy.ec.europa.eu/en/policies/digital-services-act-package>
- **Regulation (EU) 2024/1689 — Artificial Intelligence Act.**
  Official Journal of the EU, L series, 12.7.2024.
  <https://eur-lex.europa.eu/eli/reg/2024/1689/oj>
- **European Commission — AI Act.** Official explanatory page
  with staged-application dates. <https://artificialintelligence-act.ec.europa.eu/>
- **GDPR (Regulation (EU) 2016/679), Article 4(4) — definition
  of profiling.** The reference used by DSA Article 38.
  <https://gdpr-info.eu/art-4-gdpr/>
- **ENISA — Multilayer Framework for Good Cybersecurity
  Practices for AI.** Guidance referenced by the AI Act's
  robustness/cybersecurity obligations.
  <https://www.enisa.europa.eu/publications/multilayer-framework-for-good-cybersecurity-practices-for-ai>
- **OWASP Machine Learning Security Top 10.** The security
  obligations under the AI Act (Article 15 for high-risk)
  intersect with `ML01`–`ML10`; the Top-10 is a usable
  cross-walk for the technical cybersecurity artefact.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** The AI-threat taxonomy referenced in AI-risk
  management artefacts; especially useful for high-risk Article
  9 risk-management documentation. <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** A commonly-accepted
  substrate for the "risk-management system" artefact the AI
  Act requires for high-risk systems; its Govern / Map /
  Measure / Manage functions align with the obligation map
  above. <https://www.nist.gov/itl/ai-risk-management-framework>
- **C2PA — Coalition for Content Provenance and Authenticity.**
  The reference open specification for the AI Act's content-
  provenance expectations. <https://c2pa.org/specifications/specifications/2.1/index.html>
- [exercise-01 — exposure fairness](../exercise-01-exposure-fairness-eval-with-singh-joachims-and-diaz-expected-exposure/SOLUTION.md)
  — the measurement artefact for Article 34 risk assessment.
- [exercise-02 — MMR / DPP diversification](../exercise-02-mmr-and-dpp-diversification-reranker/SOLUTION.md)
  — a lever that can be cited as an Article 35 mitigation.
- [exercise-07 — NYC LL 144 bias audit](../exercise-07-nyc-ll144-bias-audit-recipe-for-employment-matching/SOLUTION.md)
  — the parallel U.S. jurisdictional audit for employment
  matching, which under the AI Act is Annex III high-risk.
