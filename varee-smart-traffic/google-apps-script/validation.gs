/** Server-side validation of normalised records. Invalid rows are excluded from the API output. */
function allowedValues_(defs, key) {
  var all = [];
  ['A', 'B', 'C'].forEach(function (s) {
    defs[s].questions.forEach(function (q) { if (q.key === key && q.choices) all = all.concat(q.choices.map(function (c) { return c[0]; })); });
  });
  return all;
}

function validateRecord_(r, defs) {
  var p = [];
  var enumCheck = function (field, key) { if (r[field] !== undefined && allowedValues_(defs, key).indexOf(String(r[field])) < 0) p.push('invalid ' + field); };
  if (!/^\d{4}-\d{2}-\d{2}$/.test(r.date || '')) p.push('invalid date');
  enumCheck('grade', 'grade'); enumCheck('method', 'method'); enumCheck('morningDelay', 'morning_delay'); enumCheck('afternoonDelay', 'afternoon_delay'); enumCheck('pickupWait', 'pickup_wait');
  if (r.survey === 'A' && (!r.grade || !r.method || r.severity === undefined)) p.push('missing required fields');
  if (r.severity !== undefined && (r.severity < 1 || r.severity > 5)) p.push('severity out of range');
  if (r.occupancy !== undefined && (r.occupancy < 1 || r.occupancy > 5)) p.push('occupancy out of range');
  return p;
}

/** Manual check from the editor: logs counts of valid / rejected rows per form. */
function validateAll() {
  var res = readAllRecords_();
  Logger.log(JSON.stringify({ valid: res.records.length, rejected: res.rejected, problems: res.problems.slice(0, 50) }));
  return res;
}
