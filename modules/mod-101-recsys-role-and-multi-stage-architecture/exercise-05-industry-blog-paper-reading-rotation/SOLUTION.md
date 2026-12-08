# exercise-05 — Industry Blog / Paper Reading Rotation — Reference Solution

## 1. Solution overview

This exercise asks the learner to design a **sustainable reading rotation**
that keeps a Staff Recsys Engineer current on industry practice without
becoming a full-time job. The deliverable is a short written plan that
names:

1. The **sources** in rotation (venues, blogs, newsletters, papers), grouped
   by category and cadence.
2. The **cadence** — what gets read when, by whom, and in what format.
3. The **output format** — how reading turns into team knowledge (a running
   doc, a shared channel, a monthly digest).
4. The **triage rules** — how to decide what to read vs. skip, so the plan
   is not just an infinite backlog.
5. The **review cadence** — when the rotation itself gets edited.

The exercise is important because at Staff altitude, the role is partly an
information broker. A reading rotation that produces *team-shared*
summaries beats one that produces *personal* reading lists.

## 2. Implementation

### 2.1 Reference rotation plan

```yaml
owner: staff-recsys-engineer
review_cadence: quarterly (what sources to add/drop)
goal: translate ≤ 4 hours/week of reading into shared team knowledge

categories:

  venues_annual:
    cadence: proceedings sweep after the conference ends
    scope: skim titles → shortlist 5–10 papers → read 2–3 deeply per venue
    sources:
      - RecSys (annual ACM conference)
      - KDD, WWW, SIGIR, WSDM
      - NeurIPS / ICML (adjacent — representation learning, LLMs, causal)
    expected_time: ~1 full day per venue, twice a year

  industry_engineering_blogs:
    cadence: monthly scan (RSS / newsletter)
    scope: pick 1 post to actually read, 1–3 to skim-and-file
    sources:
      - Netflix Tech Blog (netflixtechblog.com)
      - Pinterest Engineering (medium.com/pinterest-engineering)
      - LinkedIn Engineering (engineering.linkedin.com)
      - Spotify Engineering (engineering.atspotify.com)
      - Uber Engineering (uber.com/blog/engineering)
      - Airbnb Tech (medium.com/airbnb-engineering)
      - Meta Engineering (engineering.fb.com)
      - DoorDash Engineering (doordash.engineering)
      - Instacart Tech (tech.instacart.com)
      - Shopify Engineering (shopify.engineering)
    expected_time: ~60–90 min/month

  weekly_newsletters:
    cadence: weekly, 15 min
    scope: skim subject lines, forward 1–2 into the team channel
    sources:
      - RecSys-specific newsletters and digests (e.g., recsys-related community
        digests; replace with current active ones)
      - General ML digest (e.g., The Batch by DeepLearning.AI, Import AI,
        TLDR AI — pick 1, not all)

  pre_prints_watch:
    cadence: weekly, 20 min
    scope: arXiv cs.IR / cs.LG filtered by keywords
    keywords: [retrieval, candidate generation, re-ranking, sequential,
               two-tower, learning-to-rank, counterfactual, off-policy,
               fairness, debiasing, exposure bias]
    source: arXiv listing for cs.IR and selective cs.LG

  standards_and_policy:
    cadence: quarterly scan
    scope: watch for updates to the frameworks the surface is accountable to
    sources:
      - NIST AI Risk Management Framework updates and companion profiles
      - OWASP Machine Learning Security Top 10 updates
      - MITRE ATLAS technique catalogue updates
      - Regulatory updates relevant to the surface (jurisdiction-specific)
    expected_time: 1 hour/quarter

  team_defensive_reading:
    cadence: on-demand, triggered by a design review
    scope: when an incoming design borrows a technique from a paper, read the
           original paper and the two most-cited follow-ups
    purpose: defend against cargo-cult adoption of techniques whose
             assumptions do not match the surface
```

### 2.2 Triage rules — read vs. skim vs. skip

The reading plan is worthless if every item lands in "read". The following
rules keep the rotation bounded:

1. **Three-filter triage:**
   - *Does it affect a decision I will make in the next quarter?* If yes → read.
   - *Does it survey a space I don't yet have a mental model for?* If yes → skim.
   - *Is it a one-off novelty result?* → file link, skip for now.
2. **Reproducibility tax.** For industry blogs, demand a stated metric
   definition, a baseline, and a counterfactual. If any is missing, drop to
   skim.
3. **Beware the single-company case study.** Industry blogs describe one
   company's choices; they are case studies, not general claims. Treat them
   as evidence, not instructions.
4. **Beware the leaderboard paper.** A paper that improves offline metrics
   on a public dataset without an online evaluation is weakly predictive of
   production value.

### 2.3 Output format — reading becomes team knowledge

The staff-altitude output of reading is not a personal note; it is a
team-shared artifact. Concrete recommendations:

- **One-line Slack / channel post per read item**, in a fixed format:

  ```
  Title — 1-sentence claim — biggest caveat — [link]
  ```

- **Monthly digest** (≤ 1 page): 3–5 items with "why this matters for our
  surface". Posted to the module/surface wiki, not a private note.
- **Running "techniques-we-considered" doc**: whenever a reading informs an
  internal design decision, add a row with the citation, the decision, and
  the counter-argument. This doc is the audit trail for why the stack is
  what it is.

### 2.4 Running example

An example month's digest might look like:

```markdown
# Discovery Feed · Reading Digest — Month YYYY-MM

## 1. Two-tower calibration under hard-negative mining
Source: <paper>
Claim: Hard-negative mining biases two-tower scores downwards; a temperature
       correction recovers calibration.
Why this matters: our L1 uses two-tower scores as a feature; mis-calibration
       would bias L2 features. Logged as TD-183.

## 2. Industry post on long-dwell optimisation
Source: <industry blog>
Claim: Optimising for long-dwell improved a quarterly retention metric in
       their context.
Caveat: single-company case study, no counterfactual.
Why this matters: aligns with our objective → metric mapping (see ex-04);
       no action, but reinforces the current direction.

## 3. OWASP ML Top 10 category refresh
Source: owasp.org/www-project-machine-learning-security-top-10/
Change: <describe update>
Action: review our threat register against the refreshed category.
```

### 2.5 Review cadence for the rotation itself

Every quarter, the rotation itself gets edited: add a new source that
proved useful, drop one that produced no shared digests, re-balance time
budgets. If the reading did not produce *any* internal references in a
quarter, the triage rules are too permissive.

## 3. Validation steps

1. **Every source is named with a URL or venue.** "Industry blogs" is not
   a source; "Netflix Tech Blog — netflixtechblog.com" is.
2. **Every category has a cadence and a time budget.** If the plan does
   not state how long each category is expected to take, it will silently
   expand.
3. **Triage rules are stated.** Without them the plan is an infinite
   backlog.
4. **Output format commits reading → team artifact.** A reading plan whose
   only output is a personal note fails this check.
5. **Standards / policy category is present.** NIST AI RMF, OWASP ML Top
   10, and MITRE ATLAS all publish updates; staff-altitude reading must
   include them, not just the engineering blogs.
6. **Plan has a review cadence.** The rotation is a living document, not
   a one-time inventory.
7. **At least one defensive-reading pattern.** The plan must include an
   on-demand branch triggered by design reviews, not just background
   scanning.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Venues / conferences in rotation | None | Named only | Named with cadence and sweep protocol |
| Industry blogs in rotation (≥ 5) | < 3 | 3–4 | ≥ 5 named with URLs |
| Pre-print / arXiv watch defined | Missing | Listed | Listed with keyword filter |
| Standards & policy category present | Missing | Mentioned | NIST AI RMF + OWASP ML Top 10 + MITRE ATLAS all listed |
| Triage rules stated | None | Listed | Includes read/skim/skip filters and reproducibility tax |
| Output format is team-shared | Personal only | Mentions sharing | Monthly digest + running techniques doc committed to team wiki |
| Review cadence of the rotation itself | Missing | Mentioned | Stated with trigger (zero-digest quarter → re-balance) |
| Defensive-reading branch | Missing | Mentioned | On-demand reading triggered by design review, with purpose stated |

A reference-quality submission scores **≥12/16** with no zero rows.

## 5. Common mistakes

- **Collecting more sources than can realistically be read.** A rotation of
  30 blogs no one can read is a worse artifact than a rotation of 5 that
  the whole team actually reads.
- **Reading as a personal activity.** If the output is only in your head,
  the team does not benefit. Commit to a shared digest format.
- **Only reading engineering blogs.** Industry blogs describe one
  company's choices with limited counterfactuals. A plan with no
  peer-reviewed papers or standards updates will slowly drift toward
  cargo-cult practice.
- **No triage rules.** Without rules, the rotation becomes a backlog of
  guilt.
- **Omitting standards.** NIST AI RMF, OWASP ML Top 10, and MITRE ATLAS
  all update periodically; a staff engineer who never reads the updates
  will be surprised by a compliance ask.
- **No link back to decisions.** If nothing in the rotation ever ends up
  in the "techniques-we-considered" doc, the reading had no leverage.

## 6. References

- **NIST AI Risk Management Framework** — standards source in the rotation.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10** — standards source in the
  rotation. <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — threat-model catalogue in the rotation.
  <https://atlas.mitre.org/>
- **ACM RecSys conference** — primary venue for recommendation-systems
  research. <https://recsys.acm.org/>
- **arXiv cs.IR** — pre-print feed for information retrieval and
  recommendation. <https://arxiv.org/list/cs.IR/recent>

<!-- Editor note: engineering-blog URLs in §2.1 are listed as commonly-cited venues illustrative of what a rotation should include. Learners should confirm each link is still active and still publishes recsys-relevant content on the stated cadence against their own local reality before posting the rotation to their team wiki. -->
