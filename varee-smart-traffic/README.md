# Varee Smart Traffic (VST)

**Data-Driven Traffic Congestion Management System for Varee Chiangmai School**
ระบบวิเคราะห์และแก้ไขปัญหาการจราจรโรงเรียนวารีเชียงใหม่ด้วยข้อมูลและเทคโนโลยี

> A **Mathayom 4 student research project** — *not* an official school traffic-control service.
> School: Varee Chiangmai School, 59 Moo 6, Mahidol Road, Nong Hoi, Mueang Chiang Mai 50000 · <https://www.varee.ac.th/> · official map/contact page: <https://www.varee.ac.th/th/newweb/contact.php>

VST collects anonymous transportation data from students (Google Forms → Google Sheets), analyses *why* congestion happens, tests low-cost behavioural fixes in a transparent simulation, ranks evidence-based recommendations with rules, and evaluates before/after results if the school approves a trial.

## Status at a glance

| Area | State |
|---|---|
| Web app (9 pages, TH/EN, responsive) | ✅ built, tested |
| Analytics, privacy suppression, simulation, rule-based recommendations, before/after evaluation, report (PDF/CSV) | ✅ built, unit-tested (Vitest) and e2e-tested (Playwright) |
| Google Apps Script (forms, sheets, API, validation) | ✅ written and syntax/logic-checked locally; **must be run by the team in their Google account** |
| Synthetic demo data | ✅ clearly labelled, never mixed with real data |
| Built-in anonymous data collector (`#/collect/A|B|C`) → Apps Script → Sheets | ✅ built; closed until `openCollection()` after school approval |
| Real Google Forms / Sheets / QR codes | ⏳ **blocked on a Google account + school approval** (see below) |
| Verified school facts (entrances, road sizes, population, capacity, regulations) | ⏳ **not invented** – configurable and empty until the school confirms |

## Easiest path — everything on Google
Follow **docs/APPS_SCRIPT_ONLY_SETUP.md**: create a Sheet → Extensions → Apps Script → paste the files (incl. the built `google-apps-script/index.html`) → run `setupAll()` → Deploy as Web app. The website, the questionnaires and the data all stay in your Google account.

## Quick start
```bash
npm install
npm run dev            # http://localhost:5173 – DEMO mode with synthetic data
npm test               # unit tests (Vitest)
npm run build && npm run test:e2e   # Playwright (set PW_CHROMIUM_PATH if needed)
```
Live mode: deploy `google-apps-script/` (see `docs/GOOGLE_FORMS_SETUP.md`), copy the `/exec` URL into `.env.local` as `VITE_API_URL`, rebuild, then sign in with a member/admin token (see `docs/DEPLOYMENT_GUIDE.md`).

## Folder structure
```
src/ components/ pages/ services/ analytics/ simulation/ recommendations/ types/ utils/ config/ assets/
google-apps-script/ config.gs createForms.gs setupSheets.gs api.gs validation.gs appsscript.json
data/ demo-data.csv (synthetic) data-dictionary.md
tests/ unit/ e2e/
docs/ PROJECT_PROPOSAL.md RESEARCH_METHODOLOGY.md GOOGLE_FORMS_SETUP.md DEPLOYMENT_GUIDE.md USER_GUIDE.md PRIVACY_POLICY.md PRESENTATION_OUTLINE.md
```

## What is blocked and why (needs the team / school)
1. **Creating the real Google Forms + Sheet** – requires running `setupAll()` in the team's Google account (authorisation can't be done from here). Forms are created *closed*.
2. **Questionnaire text** – the "previous master prompt" questionnaire was not available in this session. Form 1 was built from the eight research questions in the brief; compare it with the original and edit `config.gs` if it differs.
3. **School approval** – forms must not be opened, shared or turned into QR codes before approval (the app locks QR generation until approval is recorded in Admin).
4. **Verified facts** – entrance names, road widths, traffic directions, vehicle capacity, student population, service positions, regulations, arrival/dismissal times. The app stores `null` for these; the simulation uses clearly-labelled *adjustable assumptions* until confirmed.
5. **Map image** – the official map was not bundled (unverified/rights). An administrator uploads a school-approved image in *Map → Configure zones*.
6. **Hosting** – a free static host (GitHub Pages / Netlify / Cloudflare Pages) needs the team's account.

## Design principles
* Never invent school facts; unverified = configurable and visibly flagged.
* Simulated ≠ measured: every simulation output is badged *SIMULATED*; research targets (−20 % delay, −15 % peak demand, −20 % drop-off time, ≥ 80 % satisfaction) are targets, not results.
* Privacy by design: anonymous forms, no identifiers, aggregates only, small-cell suppression (k = 5), no raw data to external AI.
* Simple enough for students to maintain: React + Vite + Tailwind, pure-function analytics, Google Sheets as the database.

Licence/ownership: student project; decide a licence with the supervising teacher before publishing the repository.
