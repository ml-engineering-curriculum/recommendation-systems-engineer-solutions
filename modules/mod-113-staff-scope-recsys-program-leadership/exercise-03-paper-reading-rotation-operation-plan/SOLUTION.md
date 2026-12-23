# exercise-03 — Paper-Reading Rotation Operation Plan — Reference Solution

## 1. Solution overview

A paper-reading rotation is the staff engineer's most durable
leverage over team *technical direction*. Run well, it keeps the
team at the moving frontier of recsys research, surfaces ideas
that the roadmap needs to react to, and trains juniors to read a
paper critically rather than cargo-cult it. Run badly, it is a
standing meeting that burns an hour a week and produces no
shared understanding.

The operation plan is a *procedural artefact* — it defines who,
when, what, and how, so that the rotation runs without the
staff engineer's attention after month one. It is **not** a
reading list; the list changes, the operation does not.

A reference-quality submission produces:

1. A **charter** — the rotation's purpose, scope, and
   success measure.
2. A **meeting-mechanics** section — cadence, format,
   pre-reading, and discussion structure.
3. A **paper-selection rubric** — how a paper is chosen and who
   can nominate.
4. A **presenter playbook** — what the presenter prepares and
   how the handover works.
5. A **feedback-into-roadmap mechanism** — the single most
   under-done part. A paper-reading group that does not feed
   ideas into planning is a book club.
6. A **health dashboard** — metrics that will tell the owner
   whether the rotation is working two quarters from now.

Related solutions:

- [exercise-01 — multi-team roadmap](../exercise-01-multi-team-recsys-roadmap-authoring/SOLUTION.md)
  — the roadmap's cut list often has candidates that originated
  in paper discussions.
- [exercise-02 — build-vs-adopt](../exercise-02-build-vs-adopt-defence-for-the-stack/SOLUTION.md)
  — a paper can *flip a trigger* on an adoption decision.
- [exercise-04 — cross-audience briefing templates](../exercise-04-cross-audience-briefing-templates/SOLUTION.md)
  — the rotation's synthesis ends up as a briefing for other
  audiences.

## 2. Worked implementation

### 2.1 Charter (one page)

> **Purpose.** Keep the recsys team at the moving frontier,
> and improve the whole team's ability to read research
> critically.
>
> **Scope.** Papers in retrieval, ranking, learning-to-rank,
> session / sequential modelling, bandits / RL for recsys,
> LLM-augmented recsys, evaluation, fairness, and
> serving / systems. Occasionally, adjacent fields
> (information retrieval, causal inference, ML systems).
>
> **Out of scope.** Pure product-management reading;
> hands-on tutorials (those belong to onboarding); blog
> posts without an underlying paper (those go to a shared
> Slack channel, not the rotation).
>
> **Success measure.** Each quarter, we expect:
>
> - 10-12 papers discussed (one per week minus holidays).
> - At least 1-2 ideas that make it to the engineering
>   roadmap as a cut-list entry or an actual bet.
> - At least one presenter who had never led a reading
>   before (ladder-up).
> - Rolling NPS from attendees ≥ +40 on a quarterly survey.
>
> **Owner.** Staff recsys engineer; rotates annually.

The charter is one page because long charters do not survive
the first turnover.

### 2.2 Meeting mechanics

- **Cadence.** Weekly, 60 min, one paper per week. Holiday
  weeks skip; sprint-crunch weeks skip. The rotation runs 10-12
  sessions per quarter.
- **Format.**
  - 0-5 min: context (the presenter sets stage; one slide max).
  - 5-20 min: paper walkthrough — not a read-aloud, a
    walk-through of the claim, the method, and the result.
  - 20-40 min: discussion — the presenter has 3-5 anchor
    questions prepared.
  - 40-55 min: **applicability** discussion — how does this
    connect to our stack? Which exercise / solution does it
    change? Which roadmap bet does it touch?
  - 55-60 min: *action register* update — a formal list of
    "things we should try", "things we should investigate",
    "things we considered and are not pursuing".
- **Pre-reading.** The paper is posted at least 7 days in
  advance. Anyone who attends reads either the paper, the
  abstract + figures, or — at minimum — the first two
  paragraphs of the introduction and the first table of
  results.
- **Attendance norms.**
  - Cameras on for discussion portions; off during
    walkthrough is fine.
  - Opt-in attendance (no mandatory headcount) with the
    observation that *trajectory matters*: a member who
    attends twice a quarter is not deriving the full
    benefit.
  - Juniors are invited to speak first in the discussion
    portion; seniors wait for 5 minutes.
- **Written artefacts.**
  - A one-page **summary** per paper, written by the
    presenter and co-edited by the owner.
  - Updates to the **action register**.
  - A link added to the **topic index** (ranking,
    retrieval, …).

### 2.3 Paper-selection rubric

The selection rubric is the tool that stops the rotation from
devolving into "whatever the presenter found interesting this
week". The rubric is weighted toward **applicability** to the
org's actual stack and roadmap.

| Criterion | Weight | Signal |
|---|---|---|
| Applicability to the roadmap or an active research question | 0.35 | A specific bet or cut-list item is touched; or an open research question the team has written down |
| Evidence quality | 0.20 | Public dataset, reproducible metric; preferably a public code release |
| Recency | 0.15 | Prefer ≤ 2 years old for frontier topics; older is fine for *classical* papers tagged as such |
| Author / venue signal | 0.10 | Peer-reviewed venue (RecSys, SIGIR, WWW, KDD, NeurIPS, ICML, CIKM, WSDM) or a well-regarded industry tech report; preprints are allowed but discounted |
| Novelty vs. what the team already runs | 0.10 | Prefer ideas that would *change* the stack over ideas that confirm it |
| Presenter-growth fit | 0.10 | A paper matched to the presenter's stretch goal |

Nomination pool is open to the whole team. A rolling backlog of
20-30 candidate papers is maintained; the owner picks the next
one at the end of each session using the rubric. Anyone can
challenge a selection by proposing a replacement scored higher
on the rubric.

A sample selection flow:

> Nominations in the backlog this week: SASRec (2018), MoRec
> (2023), "Scaling Laws for Recommender Systems" (industry
> report, 2024), "On the Factory Floor" (Google ads ranking,
> 2022), "LLM4Rec: a survey" (2024), one DPP diversification
> follow-up.
>
> Roadmap state (see [exercise-01](../exercise-01-multi-team-recsys-roadmap-authoring/SOLUTION.md)):
> R2 is landing; M2 is upcoming; the cut list rejected a
> full-LLM ranker.
>
> Selection: **"On the Factory Floor"** — matches the M2 bet's
> architectural decision horizon; 0.35 applicability, 0.20
> evidence, 0.10 industry-report venue. Carries into the
> action register whether to adopt any of the paper's
> retraining-cadence decisions.
>
> Deferred: LLM4Rec survey — strong applicability but the
> cut-list already closed the full-LLM-ranker discussion;
> re-queue when the cut-list trigger fires.

### 2.4 Presenter playbook

The presenter's job is to make the session *useful*, which is a
different task from reading the paper. The playbook they follow:

1. **One week out — submit the paper + anchor questions.**
   Three to five anchor questions, written after the presenter
   has finished reading. These frame the discussion.
2. **Three days out — draft the one-page summary.** Fields:
   claim; method in one paragraph; headline result; notable
   method choice; two weaknesses; two open questions.
3. **Day of — present 15 min max.** Walk through the summary
   plus one figure. Do not re-derive math on the board.
4. **Day of — run the anchor questions.** The presenter keeps
   time; if an anchor question has consumed 10 min with no
   convergence, note it as an open question and move on.
5. **Day of — call for action-register entries.** The presenter
   does not write them alone; the room does.
6. **Within one week — post the finalised summary** to the
   topic index.

Presenter growth is a deliverable of the rotation: the owner
pairs new presenters with a mentor presenter for their first
rotation, and the owner co-edits the summary.

### 2.5 Feedback-into-roadmap mechanism

This is the artefact that distinguishes a reading group from
a book club. Every session produces zero, one, or more entries
in the **action register**:

| Entry type | Example | Where it lands |
|---|---|---|
| **Try** | "Try multi-interest retriever on the long-tail slice; spike in 2 weeks" | Roadmap candidate list; proposed for the next planning cycle |
| **Investigate** | "Investigate whether our calibration metric matches Steck 2018's ratio-of-rating-distributions" | Research question; assigned to one engineer with a 2-week fuse |
| **Watch** | "Watch LLM-as-ranker cost-per-decision benchmarks; re-evaluate cut when below $X" | Risk register (see [exercise-05](../exercise-05-portfolio-recsys-risk-register-authoring/SOLUTION.md)); flip-trigger on [exercise-02](../exercise-02-build-vs-adopt-defence-for-the-stack/SOLUTION.md) adopted-systems decisions |
| **Decline** | "Novel graph-cold-start architecture — not relevant to our scale; decline" | Added to the backlog with a decline reason |

Entries flow into the right downstream artefact. The register
is reviewed monthly by the owner and the planning lead; "Try"
entries that have sat untouched for a full quarter are moved
to the cut list.

### 2.6 Health dashboard

Measured per quarter; posted in the rotation's channel.

| Metric | Target | Red flag |
|---|---|---|
| Sessions held | 10-12 | ≤ 8 |
| Unique presenters | ≥ 5 | ≤ 3 |
| First-time presenters | ≥ 1 | 0 |
| Action-register entries | ≥ 6 | ≤ 2 |
| Action entries that flowed to roadmap or risk register | ≥ 2 | 0 |
| Quarterly NPS | ≥ +40 | ≤ 0 |
| Papers whose summary was completed within a week | ≥ 90 % | ≤ 50 % |

A rotation that misses two red-flag rows in a quarter is
"in-crisis" and the owner runs a retro.

### 2.7 Illustrative quarter plan

| Week | Paper | Theme | Why selected | Presenter |
|---|---|---|---|---|
| 1 | "On the Factory Floor" (ads ranking, Google 2022) | Ranking systems | M2 is upcoming; the retraining cadence is the anchor | Senior A |
| 2 | SASRec (Kang & McAuley 2018) + "A worthy foundation" (Petrov & Macdonald 2023) | Sequential recsys | R2 depends on SASRec; the 2023 paper is the follow-up | Junior B (first-time) |
| 3 | "Deep Neural Network for YouTube Recommendations" (Covington et al. 2016) | Two-tower retrieval | Classical; grounds R1 vocabulary | Senior C |
| 4 | "Beyond NDCG: behavioral testing of recommender systems" | Evaluation | Feeds the mod-110 evaluation discussion | Owner |
| 5 | "DPP for recommender diversification" | Diversity | Grounds mod-112 exercise-02 | Junior D |
| 6 | "Calibrated recommendations" (Steck 2018) | Fairness / calibration | A2 bet is upcoming | Senior A |
| 7 | "A survey of LLM-based recommender systems" (2024) | LLM + recsys | Watch-list item; informs cut | Mid-level E |
| 8 | "Scaling laws for recommender systems" (2024) | ML systems | Flip-trigger watch for the serving-cost model | Senior C |
| 9 | "Counterfactual evaluation of recsys" | LTR / counterfactual | M3 bet is upcoming | Mid-level F |
| 10 | Industry retrospective (e.g. Spotify / Pinterest tech blog with paper) | Applied | Grounds the planning conversation | Guest |
| 11 | "Exposure fairness: expected exposure" (Diaz et al. 2020) | Fairness | A3 bet is upcoming | Senior B |
| 12 | Retro + planning-feed session | — | Review action register; feed into next-quarter planning | Owner |

Note the alignment with the roadmap: each bet about to land
gets a paper reading in the quarter before. The rotation is
*paired* with the roadmap, not parallel to it.

## 3. Validation steps

1. **The charter fits on one page.** If it does not, it will
   not survive turnover.
2. **The rubric is signed and used.** A selection with no
   rubric scoring is a preference; weekly notes should cite the
   rubric.
3. **The action register is live.** A rotation two quarters in
   with zero entries is not feeding anything back; the owner
   runs a retro.
4. **Presenters rotate.** A rotation where the same two
   seniors present every week is a seminar, not a rotation.
5. **Summaries are posted within a week.** The summary is the
   knowledge artefact; a missing summary erases the session's
   reusable output.
6. **Topic index is current.** The index is the search surface
   for someone joining in six months.
7. **Monthly review happens.** The owner meets the planning
   lead monthly; the action register either moves entries to
   the roadmap or to the decline list.
8. **Health dashboard is published.** The dashboard makes the
   rotation falsifiable; without it, "the rotation is going
   well" is unprovable.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| One-page charter | Absent | Multi-page draft | Named purpose, scope, success measure, owner |
| Meeting cadence and format | Absent | Just a time | Cadence + per-minute format + attendance norms |
| Selection rubric | None | Weightless list | Weighted, dated, challengable |
| Presenter playbook | None | Checklist | Deliverables per stage + mentor pairing |
| Action register | Absent | Ad hoc notes | Typed entries, routed to downstream artefact |
| Feedback-into-roadmap mechanism | None | Suggestion mailbox | Monthly review with planning lead + archived decisions |
| Health dashboard | Absent | Vibes | Quarterly, with red-flag thresholds |
| Topic index | Absent | Flat list | Indexed by topic with freshness dates |
| Presenter rotation / growth | None | Same presenters | ≥1 first-timer per quarter; mentor pairing |
| Retro and course-correct cadence | Never | Annual | Quarterly retro with "in-crisis" trigger |

A reference-quality operation plan scores **≥ 14/20** with no zero rows.

## 5. Common mistakes

- **Running the rotation as a seminar.** A single staff
  engineer presenting every week is a lecture. The rotation's
  compounding value is that *the team* learns to present and
  read.
- **No selection rubric.** Papers get chosen by whoever is
  loudest in the backlog thread; the rotation drifts toward a
  single thematic area.
- **No action register.** The best discussion in the world
  evaporates by Friday without an artefact. Write it down.
- **Action register with no monthly review.** A register that
  nobody reviews gets no entries after week three.
- **No summaries.** Sessions become irrecoverable; new joiners
  cannot catch up on what the team already read.
- **Pre-reading that is "read the paper fully".** That is a
  target, not a norm; the norm must be reachable.
- **Running too many sessions.** More than one session a week
  burns out presenters. The rotation is a sustainable artefact,
  not a cram.
- **Mandatory attendance.** Trajectory over snapshots:
  measure consistent attendance, not one-off headcounts.
- **No health dashboard.** Without a dashboard, "it's going
  great" is unfalsifiable. Red-flag thresholds are what prompt a
  retro.
- **Letting the rotation drift from the roadmap.** A paper-
  reading group that never touches the engineering plan is a
  book club. Pair the rotation with the roadmap.
- **Confusing survey with research.** Surveys are fine
  occasionally but should not dominate; survey-heavy quarters
  leave the team without a *claim* to discuss.

## 6. References

- **The RecSys conference.** The primary publication venue for
  the field; the rotation's long-run default. <https://recsys.acm.org/>
- **SIGIR, KDD, WWW / TheWebConf, CIKM, WSDM.** Adjacent venues
  that regularly publish recsys work.
  <https://sigir.org/> · <https://www.kdd.org/> · <https://www2024.thewebconf.org/> ·
  <https://www.cikmconference.org/> · <https://www.wsdm-conference.org/>
- **arXiv — cs.IR (information retrieval).** Primary preprint
  feed; the rotation's weekly scanning channel. <https://arxiv.org/list/cs.IR/recent>
- **Papers with Code.** Reproducibility signal — a paper with a
  public implementation gets a higher rubric score.
  <https://paperswithcode.com/>
- **NIST AI Risk Management Framework — Govern function.**
  Research-watch is explicitly part of Govern; the rotation is
  one implementation of it. <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10.** Rotations covering
  security / robustness papers map against ML01–ML10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Threat-focused reading track; rotations that
  cover adversarial ML should walk the ATLAS matrix once a
  quarter. <https://atlas.mitre.org/>
- **Will Larson — *An Elegant Puzzle*, chapters on technical
  direction.** The staff-engineer framing of "run a learning
  system, not a learning event".
- [exercise-01 — multi-team roadmap](../exercise-01-multi-team-recsys-roadmap-authoring/SOLUTION.md)
  — the artefact the action register feeds.
- [exercise-02 — build-vs-adopt](../exercise-02-build-vs-adopt-defence-for-the-stack/SOLUTION.md)
  — the flip-triggers the rotation watches for.
- [exercise-04 — cross-audience briefings](../exercise-04-cross-audience-briefing-templates/SOLUTION.md)
  — the executive briefing that quotes the rotation's summary
  work.
- [exercise-05 — portfolio risk register](../exercise-05-portfolio-recsys-risk-register-authoring/SOLUTION.md)
  — the artefact where "watch" entries from the rotation live.
