/** Creates / finds the project spreadsheet and its helper sheets. */
function getOrCreateSpreadsheet_() {
  var props = PropertiesService.getScriptProperties();
  var id = props.getProperty('SPREADSHEET_ID');
  if (id) return SpreadsheetApp.openById(id);
  // Script opened from a Sheet (Extensions → Apps Script): use THAT sheet.
  var bound = SpreadsheetApp.getActiveSpreadsheet();
  var ss = bound || SpreadsheetApp.create(VST.SPREADSHEET_NAME);
  props.setProperty('SPREADSHEET_ID', ss.getId());
  if (!ss.getSheetByName(VST.SHEETS.OBS)) {
    var obs = ss.insertSheet(VST.SHEETS.OBS);
    obs.appendRow(['id', 'date', 'period', 'slot', 'vehicleCount', 'note']);
    obs.setFrozenRows(1);
  }
  if (!ss.getSheetByName(VST.SHEETS.META)) {
    var meta = ss.insertSheet(VST.SHEETS.META);
    meta.appendRow(['key', 'value']);
    meta.appendRow(['created', new Date().toISOString()]);
    meta.appendRow(['note', 'Raw form responses are restricted to project members and supervising teachers. Do not share this spreadsheet publicly.']);
  }
  return ss;
}

function removeDefaultSheet_(ss) {
  var s = ss.getSheetByName('Sheet1') || ss.getSheetByName('ชีต1');
  if (s && s.getLastRow() > 0) return; // never delete a sheet that has data
  if (s && ss.getSheets().length > 1) ss.deleteSheet(s);
}

/**
 * Run once: creates the spreadsheet and forms, and prints the next steps.
 * Then set ADMIN_TOKEN and MEMBER_TOKEN in Project Settings → Script properties
 * (long random strings; NEVER commit them to the repository).
 */
function setupAll() {
  createAllForms();
  var props = PropertiesService.getScriptProperties();
  if (!props.getProperty('ADMIN_TOKEN')) Logger.log('TODO: add Script property ADMIN_TOKEN');
  if (!props.getProperty('MEMBER_TOKEN')) Logger.log('TODO: add Script property MEMBER_TOKEN');
  Logger.log('In-app collector stays CLOSED until you run openCollection() after written school approval.');
  Logger.log('Next: deploy as Web app (Execute as: Me, Access: Anyone) and copy the /exec URL to VITE_API_URL.');
}

/** Restrict the spreadsheet to explicit editors only (run by the owner). */
function restrictSpreadsheet() {
  var f = DriveApp.getFileById(PropertiesService.getScriptProperties().getProperty('SPREADSHEET_ID'));
  f.setSharing(DriveApp.Access.PRIVATE, DriveApp.Permission.NONE);
}
