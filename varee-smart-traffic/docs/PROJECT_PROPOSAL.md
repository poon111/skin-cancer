# Project Proposal — Varee Smart Traffic (VST)

**English title:** Data-Driven Traffic Congestion Management System for Varee Chiangmai School
**ชื่อภาษาไทย:** ระบบวิเคราะห์และแก้ไขปัญหาการจราจรโรงเรียนวารีเชียงใหม่ด้วยข้อมูลและเทคโนโลยี
**Level:** Mathayom 4 · **Type:** student research and technology development project
**Status:** draft for the supervising teacher and school administration. *Student project — not an official school traffic-control service.*

## 1. Problem
Traffic around Varee Chiangmai School (59 Moo 6, Mahidol Road, Nong Hoi, Mueang, Chiang Mai 50000) becomes congested at arrival and dismissal. Solutions that need construction or large budgets are out of reach, so the team asks whether **changes in transport behaviour** could help — and needs real data to know which changes matter and which students would accept.

## 2. Research questions
1. When is congestion most severe? 2. Which transport methods generate most vehicle demand? 3. How long are students delayed? 4. How many students share a vehicle? 5. Which pickup/drop-off arrangements cause delay? 6. How many students can realistically adjust schedules? 7. Which solutions are most acceptable? 8. How much improvement might be achieved?

## 3. Objectives
* Collect anonymous data from 200–300 students (M1–M6) with Google Forms/Sheets.
* Build a dashboard (VST) that turns the data into evidence.
* Test low-cost ideas in a transparent queue simulation (clearly labelled as simulation).
* Produce ranked, rule-based recommendations, each with evidence, impact, difficulty, limits and required approval.
* If — and only if — the school approves a trial, evaluate before/after changes.

## 4. Research targets (not results)
−20 % average reported delay · −15 % peak vehicle demand · −20 % average drop-off duration · ≥ 80 % satisfaction among evaluated participants. VST computes the *actual* percentage change from collected data. Without an approved trial the project reports **simulation findings and proposals only**.

## 5. Method (summary — see RESEARCH_METHODOLOGY.md)
Survey A (once), Survey B (optional daily, < 1 min), Survey C (post-trial, repeats baseline questions). Windows 07:00–08:00 and 16:30–17:30 on five normal school days (adjustable; unusual days recorded). 15-minute intervals; vehicles estimated from occupancy; basic queue model; transparent rules.

## 6. Deliverables
Web app · Google Forms/Sheets scripts · demo dataset · simulation · recommendation engine · evaluation module · report generator · user guide · deployment guide · privacy policy · presentation outline.

## 7. Timeline (suggested)
| Week | Work |
|---|---|
| 1 | Study school website/map; meet supervising teacher; verify facts (entrances, schedules, regulations); request approval |
| 2 | Create forms (closed), pilot with team, fix wording, record approval, privacy/consent text |
| 3 | Distribute forms; 5 school days of Survey B; monitor validation |
| 4 | Analyse, simulate, discuss recommendations with teacher |
| 5 | Present to the school; (if approved) plan a small voluntary trial |
| 6+ | (if approved) trial → Survey C → before/after evaluation → final report |

## 8. Risks and mitigations
| Risk | Mitigation |
|---|---|
| No school approval | Run as simulation/proposal study only; app locks QR/launch until approval is recorded |
| Low or biased sample | Report n, show that only M1–M6 are covered, avoid generalising, suppress tiny groups |
| Self-reported ranges | State uncertainty; calibrate with approved vehicle counts |
| Privacy | Anonymous forms, no identifiers, aggregates only, k-anonymity |
| Over-claiming | "SIMULATED" badges; no live-traffic claims; targets ≠ results |

## 9. Cost
Free tools only: Google Forms/Sheets/Apps Script, free static hosting. No paid APIs.

## 10. Required approvals / information from the school
Written approval to survey students; consent procedure; verified entrance names, road/traffic rules, schedules, population, approved service positions; permission for vehicle counting (optional); permission to use the official map image.
