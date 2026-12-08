# Deployment guide

## Requirements
Node 20+ (22 tested), npm, a Google account for Apps Script, a free static host.

## 1. Local
```bash
cd varee-smart-traffic
npm install
cp .env.example .env.local     # leave VITE_API_URL empty for demo mode
npm run dev
npm test && npm run build && npm run test:e2e
```
(If Playwright cannot find a browser: `PW_CHROMIUM_PATH=/path/to/chromium npm run test:e2e`.)

## 2. Deploy the Apps Script API
1. Complete `GOOGLE_FORMS_SETUP.md` (script project, `setupAll()`, tokens in Script properties).
2. *Deploy → New deployment → Web app* — **Execute as: Me**, **Who has access: Anyone** (the API itself rejects requests without a valid token; `status` exposes only three counts and a date).
3. Copy the URL ending in `/exec`. After any code change create a *new version* of the deployment.

## 3. Build the frontend for live mode
```bash
echo "VITE_API_URL=https://script.google.com/macros/s/XXXX/exec" > .env.local
npm run build            # output in dist/
```
`VITE_*` values are public — never put tokens or Google credentials there.

## 4. Host (free options)
* **GitHub Pages**: `VITE_BASE=/<repo>/ npm run build`, publish `dist/` (e.g. `gh-pages` branch or Actions). The app uses hash routing, so no server rewrites are needed.
* **Netlify / Cloudflare Pages / Vercel**: build command `npm run build`, output `dist`, base `/`.

## 5. First run in live mode
1. Open the site → Admin → *Connection* → switch to **Live**; sign in with `MEMBER_TOKEN` (analytics) or `ADMIN_TOKEN` (administration). Tokens live in `sessionStorage` only.
2. Admin → Settings: enter only verified facts; windows, collection dates, thresholds.
3. Admin → Surveys: links + approval note → QR codes.
4. Admin → Sync / Validation after responses arrive.

## 6. Operations
* Data are read live from Sheets on each load/refresh (Admin → Sync).
* Rotating a token: change the Script property; sign in again.
* Backups: File → Make a copy of the spreadsheet weekly; export aggregates via Report → CSV.
* Keep synthetic demo only for presentations (demo mode shows a purple banner; live mode drops `synthetic` rows).

## 7. Limits to remember
Apps Script quotas (≈ 20k URL fetch/day, 6 min runtime) are far above the needs of ≤ a few thousand responses. Map images uploaded in Admin are stored in that browser's `localStorage` (per device); export zone layouts by screenshot or re-upload on the presenting device.
