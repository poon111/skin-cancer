# User guide

VST is a **student research project**, not an official school service. Language toggle (ไทย/EN) is at the top right; use ☰ on phones.

| Page | What it does | Tips |
|---|---|---|
| **Home** | Project summary, objectives, collection status, questionnaire button | The button is disabled until the school approval is recorded and the link set |
| **Overview** | Totals, average morning/afternoon delay, peak periods, method distribution, average pickup waiting | Filters: grade, date, method, survey phase (A/B/C). If a selection has < 5 respondents the page hides results |
| **Analytics** | Arrival/departure distributions (15-min), delay by method, severity, causes, occupancy, flexibility, acceptance | *Compare* lower vs upper secondary, baseline vs post-trial, or earlier vs later dates. Hidden bars = small groups |
| **Map** | Aggregate severity by *general area* on a school-approved map image | Admin uploads the image and places zones. Not live traffic; no individual locations |
| **Simulation** | Baseline vs scenario queue model | Edit every assumption; presets are only starting points; read the *SIMULATED* badge |
| **Recommendations** | Ranked rule-based advice | Each card: problem, evidence, solution, estimated impact, difficulty, limitations, approval needed |
| **Before/After** | Baseline (A) vs post-trial (C) with % change and target status | Needs ≥ 30 responses per group; shows simulation-only notice if no approved trial |
| **Report** | Auto-generated structured report | *Export PDF* opens the print dialog (choose "Save as PDF"); *Export CSV* = aggregates only |
| **Admin** | Connection, settings, surveys + QR, sync, validation, observation entry, reports | Live mode requires an admin token |

## Typical workflow
1. Study the school (website, map); fill *only verified facts* in Admin → Settings.
2. Create forms (docs/GOOGLE_FORMS_SETUP.md) → pilot → get approval → open forms → QR codes.
3. Collect 5 normal school days; check Admin → Validation daily; note unusual days.
4. Review Overview/Analytics; run Simulation scenarios; read Recommendations with the supervising teacher.
5. If the school approves a trial: tick *trial approved*, collect Form 3, read Before/After, export the report.

## Reading results safely
* **Measured** (survey) vs **Simulated** are always badged differently.
* Delay/wait are *reported ranges*; averages use range midpoints.
* Don't compare groups with a "hidden" label; don't say a simulated reduction "will happen".
* In demo mode everything is synthetic (purple banner).

## Troubleshooting
* *Too few responses*: broaden filters. * *Insufficient data for recommendations*: fewer than 30 baseline responses.
* *Unauthorized*: wrong token. * *Records missing*: Admin → Validation (rows may be rejected for invalid values) or a form question/choice was renamed (see GOOGLE_FORMS_SETUP §7).

## Data collector (students)
Open `#/collect/A` (once), `#/collect/B` (optional daily log, < 1 minute) or `#/collect/C` (after an approved trial). It is anonymous; tick the consent box, answer the starred questions, press Submit. Before school approval the page is a preview and Submit is disabled.
