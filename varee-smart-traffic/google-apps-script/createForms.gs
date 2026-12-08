/**
 * Creates the three Google Forms and links them to ONE Google Sheet.
 * Run `createAllForms()` once from the Apps Script editor (authorise when asked).
 *
 * Safety: forms are created CLOSED (not accepting responses) and anonymous.
 * Do NOT run openForms() or share links until the school has approved distribution.
 */
function createAllForms() {
  var props = PropertiesService.getScriptProperties();
  var ss = getOrCreateSpreadsheet_();
  var defs = formDefs_();
  var out = {};
  ['A', 'B', 'C'].forEach(function (k) {
    if (props.getProperty('FORM_' + k + '_ID')) { out[k] = 'exists: ' + FormApp.openById(props.getProperty('FORM_' + k + '_ID')).getEditUrl(); return; }
    var before = ss.getSheets().map(function (s) { return s.getSheetId(); });
    var form = buildForm_(defs[k]);
    form.setDestination(FormApp.DestinationType.SPREADSHEET, ss.getId());
    SpreadsheetApp.flush();
    ss.getSheets().forEach(function (s) { if (before.indexOf(s.getSheetId()) < 0) s.setName(VST.SHEETS[k]); });
    props.setProperty('FORM_' + k + '_ID', form.getId());
    props.setProperty('FORM_' + k + '_URL', form.getPublishedUrl());
    out[k] = form.getEditUrl();
  });
  removeDefaultSheet_(ss);
  Logger.log('Forms created (CLOSED). Edit URLs: ' + JSON.stringify(out));
  Logger.log('Spreadsheet: ' + ss.getUrl());
  return out;
}

function buildForm_(def) {
  var form = FormApp.create(def.title);
  form.setDescription(def.description);
  form.setCollectEmail(false);
  form.setRequireLogin(false);
  form.setLimitOneResponsePerUser(false);   // no sign-in => anonymous
  form.setAllowResponseEdits(false);
  form.setShowLinkToRespondAgain(false);
  form.setProgressBar(true);
  form.setConfirmationMessage('ขอบคุณที่ตอบแบบสำรวจ ข้อมูลของคุณช่วยให้โรงเรียนจราจรดีขึ้น');
  form.setAcceptingResponses(false);        // closed until the school approves
  def.questions.forEach(function (q) {
    if (q.section && def.questions.indexOf(q) > 0) form.addPageBreakItem().setTitle(q.section);
    addQuestion_(form, q);
  });
  return form;
}

function addQuestion_(form, q) {
  var item;
  var labels = (q.choices || []).map(function (c) { return c[1]; });
  if (q.type === 'choice') { item = form.addMultipleChoiceItem(); item.setChoiceValues(labels); }
  else if (q.type === 'checkbox') { item = form.addCheckboxItem(); item.setChoiceValues(labels); }
  else if (q.type === 'scale') { item = form.addScaleItem(); item.setBounds(q.low, q.high).setLabels(q.lowLabel, q.highLabel); }
  else if (q.type === 'date') { item = form.addDateItem(); }
  else if (q.type === 'consent') { item = form.addCheckboxItem(); item.setChoiceValues(['ยินยอม']); item.setHelpText(q.help); }
  item.setTitle(q.title).setRequired(!!q.required);
  return item;
}

/** Call ONLY after written school approval. */
function openForms() {
  var props = PropertiesService.getScriptProperties();
  ['A', 'B', 'C'].forEach(function (k) { FormApp.openById(props.getProperty('FORM_' + k + '_ID')).setAcceptingResponses(true); });
  Logger.log('Forms are now accepting responses.');
}
function closeForms() {
  var props = PropertiesService.getScriptProperties();
  ['A', 'B', 'C'].forEach(function (k) { FormApp.openById(props.getProperty('FORM_' + k + '_ID')).setAcceptingResponses(false); });
}
/** Logs the public respondent URLs (paste them into the web app → Admin → Surveys). */
function showFormLinks() {
  var props = PropertiesService.getScriptProperties();
  ['A', 'B', 'C'].forEach(function (k) { Logger.log('Form ' + k + ': ' + props.getProperty('FORM_' + k + '_URL')); });
}
