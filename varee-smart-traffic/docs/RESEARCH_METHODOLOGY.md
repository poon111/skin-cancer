# Research Methodology

## 1. School study (before any data collection)
Use only verified sources: the official site <https://www.varee.ac.th/>, the official plan/contact page <https://www.varee.ac.th/th/newweb/contact.php>, and observations approved by the school. Record: existing pickup/drop-off system, surrounding roads, regulations, arrival/dismissal schedule. **Do not invent** entrance names, road dimensions, directions, capacities, population or rules — leave the corresponding Admin → Settings fields empty until confirmed (`null` in the code).

## 2. Population and sampling
Target: Mathayom 1–6 students; initial sample 200–300; the system scales to larger sets without code changes. Primary students/parents only with school approval. Results describe *respondents* and must not be generalised to the entire school.

## 3. Instruments
| Survey | Purpose | Frequency | Content |
|---|---|---|---|
| A / Form 1 | General transportation behaviour | once per respondent | grade, method, arrival/departure interval, delay ranges, pickup wait, occupancy, drop-off duration, severity, causes, area, flexibility, carpool interest, acceptance of 5 solutions |
| B / Form 2 | Daily experience (< 1 min) | optional, each observation day | date, interval, method, delay, wait, unusual conditions |
| C / Form 3 | Post-trial evaluation | after an *approved* trial | repeats A's baseline items + satisfaction + solution tried |

Anonymous (no sign-in, no e-mail, no free text identifiers). Surveys are kept distinct from daily observations; optional vehicle counts are separate records.
The full question list (Thai + English) is in `docs/QUESTIONNAIRE.md`. It was designed from the eight research questions plus distance/travel time (the earlier master-prompt questionnaire was not available), so compare it with any original before launch.

## 4. Collection schedule
Morning 07:00–08:00, afternoon 16:30–17:30 (from the original worksheet; adjustable in Admin and `config.gs`), 5 normal school days. Avoid exams, holidays and special events unless recorded (Survey B "unusual conditions"; the validator warns about weekend dates and dates outside the configured period).

## 5. Data handling
Ranges → midpoints (delay 0,3,8,13,18,25,35 min; drop-off 15,45,90,210,360 s). Validation flags invalid values, duplicates and out-of-window slots (never silently edits). Records returned by the API contain categories and a date only.

## 6. Demand analysis
15-minute intervals. Respondents per interval are counted from `arrival_slot`/`departure_slot`. **Vehicle demand** for an interval = Σ(1 / occupancy) over vehicle-using respondents (walk/bicycle/own motorcycle/public transit are excluded). This avoids equating students with vehicles and corrects the size bias that arises when each student in a shared vehicle reports it. Uncertainty sources: non-response, missing occupancy, partial participation of siblings/classmates, range midpoints. Scaling from respondents to the school population requires a **verified** population; otherwise the scale factor is an adjustable assumption. Observed vehicle counts, when approved and entered, calibrate the estimate (factor = Σobserved / Σestimated over matched intervals, ≥ 2 intervals).

## 7. Queue simulation
```
capacity per interval = service positions × (interval seconds ÷ average service seconds)
queue_t = max(0, queue_{t-1} + incoming_t − capacity)
wait_t  = queue_t ÷ capacity × interval minutes
```
Scenarios (all parameters visible/adjustable): voluntary redistribution of arrival times (participants × willing share move from above-average intervals into the emptiest *approved* intervals, by water-filling), reduced drop-off duration, higher occupancy for participants (vehicles × baseOcc/scenOcc), improved pickup coordination (shorter service time + shifts). Outputs are labelled **SIMULATED** and never described as guaranteed improvements.

## 8. Recommendation engine (rule-based, transparent)
Uses baseline Survey A. **No recommendations if n < minimum (default 30).**

| Rule | Trigger (configurable) | Recommendation |
|---|---|---|
| R1 | one 15-min interval holds ≥ 30 % of in-window arrivals **and** flexible share ≥ 15 % | investigate voluntary redistribution of arrivals |
| R1b | flexible share < 15 % | *no* mandatory schedule changes — note only |
| R2 | students per vehicle < 1.6 | evaluate voluntary shared transport with parental approval |
| R3 | mean drop-off ≥ 60 s | review separating short-term drop-off from waiting areas |
| R4 | mean pickup wait ≥ 10 min | review pickup coordination & scheduling |
| R5 | afternoon departures ≥ 30 % in one interval and flexibility adequate | discuss voluntary staggered dismissal |

Ranking score = 0.30·evidence + 0.25·impact + 0.20·feasibility + 0.10·cost (cheaper = higher) + 0.15·student acceptance (share rating 4–5, or carpool interest). Each item lists problem, evidence, solution, estimated impact (simulation-based, flagged as estimate), difficulty, limitations and the school approval required. AI-generated summaries (optional, future) may use aggregates only — never raw responses.

## 9. Before/after evaluation
Compare baseline (A) with post (C): mean delay, afternoon delay, pickup wait, drop-off duration, peak-demand index, severity, satisfaction (% rating ≥ 4). Percent change and a Welch 95 % CI of the difference (normal approx.) are computed from data; each group needs ≥ 30 responses. Targets show *met / not met* only when computed. Differences may reflect confounders (weather, events) and do not prove causation. Without an approved trial the app labels everything simulation/proposal.

## 10. Ethics and privacy
School approval and consent per school policy **before** collection; voluntary, anonymous participation; no identifiers; small-cell suppression (k = 5); raw sheet access limited to project members and the supervising teacher; public views aggregate-only; raw data never sent to external AI. See PRIVACY_POLICY.md.

## 11. Limitations
M1–M6 only; self-reported; ranges; occupancy-based vehicle estimates; short window (5 days); simulation assumptions; no live traffic data; results not generalisable beyond respondents.
