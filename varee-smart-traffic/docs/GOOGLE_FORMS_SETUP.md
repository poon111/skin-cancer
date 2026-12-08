# Google Forms & Sheets setup

> Needs a Google account (ideally a school/teacher-supervised account). **Do not publish or share any form before the school approves.**

## 1. Create the script project
1. Go to <https://script.google.com> → *New project* → name it `VST`.
2. Enable *Project Settings → Show "appsscript.json"* and paste `google-apps-script/appsscript.json`.
3. Create files `config`, `createForms`, `setupSheets`, `api`, `validation` (`.gs`) and paste the matching files from `google-apps-script/`. (Optional: use `clasp push`; `.clasp.json` is git-ignored.)

## 2. Verify the placeholders in `config.gs`
* `VST.AREAS` — replace the generic labels with **verified** area names from the official school map. Keep the keys (`area_*`) unless you also update Admin → Settings → Areas.
* `VST.MORNING` / `VST.AFTERNOON` — adjust if the school schedule differs.
* Compare Form 1's questions with the original questionnaire from the master prompt; edit `formDefs_()` if needed.

## 3. Create everything
Run `setupAll()` (authorise). It creates:
* one spreadsheet **VST Data** with sheets `Form1_Responses`, `Form2_Responses`, `Form3_Responses`, `Observations`, `Meta` (every form is linked automatically);
* **Form 1** แบบสำรวจพฤติกรรมการเดินทางของนักเรียนโรงเรียนวารีเชียงใหม่
* **Form 2** แบบบันทึกประสบการณ์การจราจรประจำวัน (< 1 minute: date, interval, method, delay, wait, unusual conditions)
* **Form 3** แบบประเมินผลหลังการทดลองใช้แนวทางแก้ไขปัญหาการจราจร (repeats Form 1's baseline questions + satisfaction)

All forms are **anonymous** (no e-mail, no sign-in), carry a consent checkbox (Forms 1 and 3), and start **closed** (`setAcceptingResponses(false)`). Run `showFormLinks()` to see the respondent URLs. Run `restrictSpreadsheet()` so the sheet is private.

## 4. Pilot (teacher-supervised, team only)
Temporarily call `openForms()` only if the supervising teacher agrees to a team-only pilot, submit a few test answers, check them in the sheet, then **delete test rows and call `closeForms()`**. Never mix pilot rows into real data.

## 5. After written school approval
1. Record the approval (who/when/conditions) in the web app: Admin → Surveys → paste the three form links, tick *School has approved*, add the note.
2. Run `openForms()`.
3. Admin → Surveys now shows **QR codes** (PNG) for printing/posters. QR codes are intentionally unavailable before approval.

## 6. Security properties
* Tokens: Project Settings → **Script properties** → add `ADMIN_TOKEN` and `MEMBER_TOKEN` (long random strings, e.g. 32+ chars). They are checked server-side with a constant-time compare and never appear in the repository or browser bundle.
* API output contains no timestamps/e-mails/free text; rows failing validation are excluded and counted.
* The spreadsheet stays private; the Web app *executes as you* so the dashboard never needs Sheets credentials.

## 7. If you edit a form later
The API maps columns by **question title** and answers by **choice label**. If you rename a question or choice in the Forms editor, update `config.gs` identically, otherwise that column will be ignored/rejected (see `validateAll()` and Admin → Validation).

## 8. Built-in data collector (alternative to Google Forms links)
The web app also contains the three surveys at `#/collect/A`, `#/collect/B`, `#/collect/C` (same questions, same keys). Submissions go to the Apps Script `submit` action and are appended to the same `Form1/2/3_Responses` sheets, so analytics treat both sources identically.
* **Closed by default.** Run `openCollection()` in Apps Script only after written school approval (`closeCollection()` stops it instantly). The web app also needs live mode + the approval box ticked in Admin → Surveys, otherwise it shows a preview with Submit disabled.
* Server-side checks: consent required, every answer must be one of the allowed choices, unknown fields ignored, a daily cap (3000), script lock against concurrent writes. No names/IDs/e-mail/timestamps are returned by the read API.
* Admin → Surveys shows QR codes for these in-app links once approval is recorded.
* The endpoint is public by design (students must be able to submit without signing in); the only protection is the open/closed switch and validation, so close it when collection ends.
