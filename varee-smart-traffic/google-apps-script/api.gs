/**
 * Web-app API for the Varee Smart Traffic dashboard.
 *  - GET  (no params)         -> serves the web app (HTML file "index")
 *  - GET  ?action=status      -> public aggregate counts + public config
 *  - google.script.run.vstApi(json) (used by the page) or POST {action, token, payload}
 *      status | submit (public) | ping | records | getSettings | getObservations | saveSettings* | addObservation* | sync*   (* = admin only)
 *
 * Secrets live ONLY in Script Properties: ADMIN_TOKEN, MEMBER_TOKEN. Nothing secret is sent to the browser.
 * Response-level rows contain NO timestamp, e-mail or free text – only categorical answers and the date.
 */
function doGet(e) {
  var action = e && e.parameter && e.parameter.action;
  if (action === 'status') return json_(handle_({ action: 'status' }));
  // Default: serve the Varee Smart Traffic web app (file "index" = built single-file frontend)
  // ?p=collect/A opens a page directly (used by QR codes). Hash fragments are NOT passed into Apps Script pages.
  var route = String((e && e.parameter && e.parameter.p) || '').replace(/[^a-z\/]/g, '').slice(0, 30);
  return HtmlService.createHtmlOutputFromFile('index')
    .append('<script>window.__VST_ROUTE__=' + JSON.stringify(route) + ';</script>')
    .setTitle('Varee Smart Traffic')
    .addMetaTag('viewport', 'width=device-width, initial-scale=1')
    .setXFrameOptionsMode(HtmlService.XFrameOptionsMode.ALLOWALL);
}

/** Called by the web page through google.script.run (no CORS, no URL needed). */
function vstApi(requestJson) { return JSON.stringify(handle_(JSON.parse(requestJson))); }

/** Same API over plain HTTP (used only when the frontend is hosted elsewhere). */
function doPost(e) {
  try { return json_(handle_(JSON.parse(e.postData.contents))); }
  catch (err) { return json_({ error: String(err && err.message || err) }); }
}

/** Public (no token): status, submit.  Members: ping, records, getSettings, getObservations.  Admin: saveSettings, addObservation, sync. */
function handle_(body) {
  try {
    if (body.action === 'status') {
      var res = readAllRecords_(), counts = { A: 0, B: 0, C: 0 }, last = null;
      res.records.forEach(function (r) { counts[r.survey]++; if (!last || r.date > last) last = r.date; });
      // Non-sensitive public configuration so students' devices use the same windows/areas as the forms.
      return { counts: counts, lastDate: last, config: { webAppUrl: ScriptApp.getService().getUrl(), collectionOpen: PropertiesService.getScriptProperties().getProperty('COLLECTION_OPEN') === 'true', morning: VST.MORNING, afternoon: VST.AFTERNOON, intervalMin: VST.INTERVAL_MIN, areas: VST.AREAS.map(function (a) { return { key: a[0], label: a[1] }; }) } };
    }
    if (body.action === 'submit') return submit_(body.payload);   // public, anonymous, only while collection is open
    var role = roleFor_(body.token);
    if (!role) return { error: 'unauthorized' };
    var admin = role === 'admin';
    switch (body.action) {
      case 'ping': return { ok: true, role: role };
      case 'records': return { records: readAllRecords_().records, fetchedAt: new Date().toISOString() };
      case 'getSettings': return { settings: JSON.parse(PropertiesService.getScriptProperties().getProperty('SETTINGS_JSON') || 'null') };
      case 'getObservations': return { observations: readObservations_() };
      case 'saveSettings': requireAdmin_(admin); PropertiesService.getScriptProperties().setProperty('SETTINGS_JSON', JSON.stringify(body.payload)); return { ok: true };
      case 'addObservation': requireAdmin_(admin); addObservation_(body.payload); return { ok: true };
      case 'sync': requireAdmin_(admin); var s = readAllRecords_(); var c = { A: 0, B: 0, C: 0 }; s.records.forEach(function (x) { c[x.survey]++; }); return { ok: true, counts: c, rejected: s.rejected };
      default: return { error: 'unknown action' };
    }
  } catch (err) { return { error: String(err && err.message || err) }; }
}

function json_(o) { return ContentService.createTextOutput(JSON.stringify(o)).setMimeType(ContentService.MimeType.JSON); }
function requireAdmin_(ok) { if (!ok) throw new Error('admin only'); }

function safeEq_(a, b) {
  if (!a || !b || a.length !== b.length) return false;
  var d = 0; for (var i = 0; i < a.length; i++) d |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return d === 0;
}
function roleFor_(token) {
  var p = PropertiesService.getScriptProperties();
  if (safeEq_(token || '', p.getProperty('ADMIN_TOKEN') || '')) return 'admin';
  if (safeEq_(token || '', p.getProperty('MEMBER_TOKEN') || '')) return 'member';
  return null;
}

// ---------- reading & normalising responses ----------
function labelToValue_(q) { var m = {}; (q.choices || []).forEach(function (c) { m[c[1]] = c[0]; }); return m; }

function readAllRecords_() {
  var ss = getOrCreateSpreadsheet_(), defs = formDefs_();
  var records = [], rejected = 0, problems = [];
  ['A', 'B', 'C'].forEach(function (k) {
    var sh = ss.getSheetByName(VST.SHEETS[k]);
    if (!sh || sh.getLastRow() < 2) return;
    var data = sh.getDataRange().getValues();
    var head = data[0];
    var qs = defs[k].questions;
    for (var i = 1; i < data.length; i++) {
      var rec = normalise_(k, data[i], head, qs, i + 1);
      var pr = validateRecord_(rec, defs);
      if (pr.length) { rejected++; problems.push(k + ' row ' + (i + 1) + ': ' + pr.join(', ')); } else records.push(rec);
    }
  });
  return { records: records, rejected: rejected, problems: problems };
}

function dateOnly_(v) { return Utilities.formatDate(v instanceof Date ? v : new Date(v), VST.TZ, 'yyyy-MM-dd'); }

function normalise_(survey, row, head, qs, rowNo) {
  var get = function (q) { var idx = head.indexOf(q.title); return idx < 0 ? '' : row[idx]; };
  var f = {};
  qs.forEach(function (q) {
    var raw = get(q);
    if (raw === '' || raw === null || q.type === 'consent') return;
    if (q.type === 'choice') f[q.key] = labelToValue_(q)[String(raw)];
    else if (q.type === 'checkbox') { var m = labelToValue_(q); f[q.key] = String(raw).split(/,\s*/).map(function (s) { return m[s]; }).filter(Boolean); }
    else if (q.type === 'scale') f[q.key] = Number(raw);
    else if (q.type === 'date') f[q.key] = dateOnly_(raw);
  });
  // The Timestamp column is reduced to a date; the time itself is never returned.
  var ts = row[head.indexOf('Timestamp')] || row[0];
  var rec = { id: survey + '-' + rowNo, survey: survey, synthetic: false, date: f.date || dateOnly_(ts) };
  if (f.grade) rec.grade = f.grade;
  if (survey === 'B') {
    var parts = String(f.slot || '').split('|');
    rec.session = parts[0] === 'am' ? 'morning' : parts[0] === 'pm' ? 'afternoon' : undefined;
    if (rec.session === 'morning') { rec.arrivalSlot = parts[1]; rec.morningDelay = f.delay; }
    if (rec.session === 'afternoon') { rec.departureSlot = parts[1]; rec.afternoonDelay = f.delay; if (f.wait) rec.pickupWait = f.wait; }
    rec.method = f.method; rec.unusual = f.unusual;
    return rec;
  }
  rec.method = f.method; rec.pmMethod = f.pm_method; rec.distance = f.distance; rec.travelTime = f.travel_time; rec.dropoffPlace = f.dropoff_place; rec.arrivalSlot = f.arrival_slot; rec.departureSlot = f.departure_slot;
  rec.morningDelay = f.morning_delay; rec.afternoonDelay = f.afternoon_delay; rec.pickupWait = f.pickup_wait;
  if (f.occupancy) rec.occupancy = Number(f.occupancy);
  rec.dropoffDuration = f.dropoff_duration; rec.severity = f.severity; rec.causes = f.causes; rec.area = f.area;
  if (survey === 'A') {
    rec.flexArrival = f.flex_arrival; rec.carpool = f.carpool; rec.acceptance = {};
    SOLUTION_CHOICES.forEach(function (s) { if (f['acc_' + s[0]]) rec.acceptance[s[0]] = f['acc_' + s[0]]; });
  } else { rec.satisfaction = f.satisfaction; rec.solutionTried = f.solution_tried; }
  return rec;
}

// ---------- observations (vehicle counts) ----------
function readObservations_() {
  var sh = getOrCreateSpreadsheet_().getSheetByName(VST.SHEETS.OBS);
  if (!sh || sh.getLastRow() < 2) return [];
  return sh.getDataRange().getValues().slice(1).map(function (r) { return { id: r[0], date: String(r[1]), period: r[2], slot: String(r[3]), vehicleCount: Number(r[4]), note: r[5] }; });
}
function addObservation_(o) {
  if (!o || !/^\d{4}-\d{2}-\d{2}$/.test(o.date) || !(o.vehicleCount >= 0)) throw new Error('invalid observation');
  getOrCreateSpreadsheet_().getSheetByName(VST.SHEETS.OBS).appendRow([o.id, o.date, o.period, o.slot, o.vehicleCount, String(o.note || '').slice(0, 200)]);
}

// ---------- built-in anonymous data collector ----------
var DAILY_SUBMIT_CAP = 3000;   // simple abuse guard across all surveys

/** Run ONLY after written school approval; closeCollection() stops the in-app collector at once. */
function openCollection() { PropertiesService.getScriptProperties().setProperty('COLLECTION_OPEN', 'true'); }
function closeCollection() { PropertiesService.getScriptProperties().setProperty('COLLECTION_OPEN', 'false'); }

function ensureSheet_(ss, k, qs) {
  var sh = ss.getSheetByName(VST.SHEETS[k]);
  if (!sh) { sh = ss.insertSheet(VST.SHEETS[k]); sh.appendRow(['Timestamp'].concat(qs.map(function (q) { return q.title; }))); sh.setFrozenRows(1); }
  return sh;
}

/** payload = { survey: 'A'|'B'|'C', answers: { key: value | [values] | number } }. Unknown keys are ignored. */
function submit_(payload) {
  var props = PropertiesService.getScriptProperties();
  if (props.getProperty('COLLECTION_OPEN') !== 'true') throw new Error('collection is closed');
  var k = payload && payload.survey, defs = formDefs_();
  if (!defs[k]) throw new Error('unknown survey');
  var qs = defs[k].questions, ans = payload.answers || {}, cells = [];
  var lock = LockService.getScriptLock(); lock.waitLock(10000);
  try {
    var cache = CacheService.getScriptCache(), dayKey = 'n_' + Utilities.formatDate(new Date(), VST.TZ, 'yyyyMMdd');
    var n = Number(cache.get(dayKey) || 0);
    if (n >= DAILY_SUBMIT_CAP) throw new Error('daily limit reached');
    qs.forEach(function (q) {
      var v = ans[q.key];
      if (q.type === 'consent') { if (v !== 'yes') throw new Error('consent required'); cells.push('ยินยอม'); return; }
      var empty = v === undefined || v === null || v === '' || (Array.isArray(v) && !v.length);
      if (empty) { if (q.required) throw new Error('missing: ' + q.key); cells.push(''); return; }
      if (q.type === 'choice') { var m = {}; q.choices.forEach(function (c) { m[c[0]] = c[1]; }); if (!m[String(v)]) throw new Error('invalid: ' + q.key); cells.push(m[String(v)]); }
      else if (q.type === 'checkbox') {
        var mm = {}; q.choices.forEach(function (c) { mm[c[0]] = c[1]; });
        if (!Array.isArray(v) || v.some(function (x) { return !mm[String(x)]; })) throw new Error('invalid: ' + q.key);
        cells.push(v.map(function (x) { return mm[String(x)]; }).join(', '));
      }
      else if (q.type === 'scale') { var num = Number(v); if (!(num >= q.low && num <= q.high)) throw new Error('invalid: ' + q.key); cells.push(num); }
      else if (q.type === 'date') { if (!/^\d{4}-\d{2}-\d{2}$/.test(String(v))) throw new Error('invalid: ' + q.key); cells.push(String(v)); }
    });
    ensureSheet_(getOrCreateSpreadsheet_(), k, qs).appendRow([new Date()].concat(cells));
    cache.put(dayKey, String(n + 1), 90000);
  } finally { lock.releaseLock(); }
  return { ok: true };
}
