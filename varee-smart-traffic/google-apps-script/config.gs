/**
 * VST shared configuration + form definitions (single source of truth for
 * createForms.gs, api.gs and validation.gs).
 *
 * IMPORTANT: Values below that describe the school (area names, observation windows)
 * are PLACEHOLDERS until verified with the school. Do not invent facts: edit, then
 * re-create the forms (or edit the existing forms and keep the labels identical).
 */
var VST = {
  TZ: 'Asia/Bangkok',
  INTERVAL_MIN: 15,
  MORNING: { start: '07:00', end: '08:00' },    // from the original project worksheet – adjustable
  AFTERNOON: { start: '16:30', end: '17:30' },  // from the original project worksheet – adjustable
  SPREADSHEET_NAME: 'VST Data - Varee Smart Traffic (ข้อมูลโครงงาน)',
  SHEETS: { A: 'Form1_Responses', B: 'Form2_Responses', C: 'Form3_Responses', OBS: 'Observations', META: 'Meta' },
  // Congestion areas shown in Form 1/3 and the map. Replace labels with verified names.
  AREAS: [
    ['area_front_road', 'ถนนหน้าโรงเรียน (ตรวจสอบชื่อ)'],
    ['area_gate', 'บริเวณทางเข้า-ออกโรงเรียน (ตรวจสอบชื่อ)'],
    ['area_dropoff', 'จุดรับ-ส่งนักเรียน (ตรวจสอบชื่อ)'],
    ['area_junction', 'ทางแยกใกล้โรงเรียน (ตรวจสอบชื่อ)'],
    ['area_unsure', 'ไม่แน่ใจ / อื่น ๆ']
  ],
  CONSENT_TEXT: 'ฉันเข้าใจว่าแบบสำรวจนี้ไม่ระบุตัวตน (ไม่เก็บชื่อ รหัสนักเรียน ที่อยู่ เบอร์โทร ทะเบียนรถ หรือพิกัด GPS) ใช้เพื่อโครงงานนักเรียนวิเคราะห์การจราจร และฉันสมัครใจตอบ'
};

function hhmm_(min) { var h = Math.floor(min / 60), m = min % 60; return (h < 10 ? '0' : '') + h + ':' + (m < 10 ? '0' : '') + m; }
function toMin_(s) { var p = s.split(':'); return +p[0] * 60 + +p[1]; }

/** Slot choices: [['before', ...], ['07:00','07:00–07:15'], ..., ['after', ...]] */
function slotChoices_(w, prefix) {
  var out = [['before', 'ก่อน ' + w.start]];
  for (var t = toMin_(w.start); t + VST.INTERVAL_MIN <= toMin_(w.end); t += VST.INTERVAL_MIN) {
    out.push([hhmm_(t), (prefix || '') + hhmm_(t) + '–' + hhmm_(t + VST.INTERVAL_MIN)]);
  }
  out.push(['after', 'หลัง ' + w.end]);
  return out;
}

var TIME_CHOICES = [['0', 'ไม่ล่าช้า'], ['1-5', '1–5 นาที'], ['6-10', '6–10 นาที'], ['11-15', '11–15 นาที'], ['16-20', '16–20 นาที'], ['21-30', '21–30 นาที'], ['30+', 'มากกว่า 30 นาที']];
var GRADE_CHOICES = [['M1', 'มัธยมศึกษาปีที่ 1'], ['M2', 'มัธยมศึกษาปีที่ 2'], ['M3', 'มัธยมศึกษาปีที่ 3'], ['M4', 'มัธยมศึกษาปีที่ 4'], ['M5', 'มัธยมศึกษาปีที่ 5'], ['M6', 'มัธยมศึกษาปีที่ 6']];
var METHOD_CHOICES = [
  ['walk', 'เดิน'], ['bicycle', 'จักรยาน'], ['motorcycle_self', 'ขี่จักรยานยนต์เอง'], ['parent_car', 'ผู้ปกครอง/ญาติขับรถยนต์มาส่ง'],
  ['parent_motorcycle', 'ผู้ปกครอง/ญาติขับจักรยานยนต์มาส่ง'], ['private_van', 'รถตู้/รถรับส่งนักเรียน'], ['songthaew', 'รถสองแถว'],
  ['public_transit', 'ขนส่งสาธารณะ'], ['taxi_app', 'แท็กซี่/แอปเรียกรถ'], ['other', 'อื่น ๆ']
];
var OCC_CHOICES = [['1', '1 คน (เฉพาะฉัน)'], ['2', '2 คน'], ['3', '3 คน'], ['4', '4 คน'], ['5', '5 คนขึ้นไป']];
var DROP_CHOICES = [['lt30', 'น้อยกว่า 30 วินาที'], ['30-60', '30–60 วินาที'], ['60-120', '1–2 นาที'], ['120-300', '2–5 นาที'], ['gt300', 'มากกว่า 5 นาที']];
var CAUSE_CHOICES = [
  ['many_vehicles', 'จำนวนรถมากในช่วงเวลาเดียวกัน'], ['double_parking', 'จอดรถซ้อนคัน/จอดในจุดห้ามจอด'], ['narrow_road', 'ถนนหรือทางเข้าแคบ'],
  ['slow_dropoff', 'ใช้เวลารับ-ส่งนักเรียนนาน'], ['junction_signal', 'ทางแยก/สัญญาณไฟใกล้โรงเรียน'], ['pickup_crowd', 'ผู้ปกครองรอรับหน้าโรงเรียนหนาแน่น'],
  ['weather', 'สภาพอากาศ (เช่น ฝนตก)'], ['events_roadworks', 'กิจกรรม/งานก่อสร้าง/อุบัติเหตุ'], ['other', 'อื่น ๆ']
];
var FLEX_CHOICES = [['no', 'ปรับเวลาไม่ได้'], ['15', 'ปรับได้ไม่เกิน 15 นาที'], ['30', 'ปรับได้ไม่เกิน 30 นาที'], ['45', 'ปรับได้มากกว่า 30 นาที']];
var YMN_CHOICES = [['yes', 'สนใจ'], ['maybe', 'อาจจะ (ขึ้นกับเงื่อนไข)'], ['no', 'ไม่สนใจ']];
var UNUSUAL_CHOICES = [['none', 'ปกติ'], ['rain', 'ฝนตก'], ['exam', 'มีการสอบ'], ['school_event', 'กิจกรรมพิเศษของโรงเรียน'], ['accident_roadworks', 'อุบัติเหตุ/ก่อสร้างบนถนน'], ['other', 'อื่น ๆ']];
var SOLUTION_CHOICES = [
  ['stagger_arrival', 'กระจายเวลามาถึงโรงเรียน (สมัครใจ)'], ['shared_ride', 'เดินทางร่วมกัน (ได้รับความยินยอมจากผู้ปกครอง)'],
  ['separate_zones', 'แยกจุดส่งสั้น ๆ ออกจากจุดรอ'], ['pickup_coordination', 'ประสานเวลารับกลับบ้าน'], ['stagger_dismissal', 'กระจายเวลาออกจากโรงเรียน (สมัครใจ)']
];
var DIST_CHOICES = [['lt1', 'น้อยกว่า 1 กม.'], ['1-3', '1–3 กม.'], ['3-5', '3–5 กม.'], ['5-10', '5–10 กม.'], ['gt10', 'มากกว่า 10 กม.']];
var TRAVEL_CHOICES = [['lt10', 'น้อยกว่า 10 นาที'], ['10-20', '10–20 นาที'], ['20-30', '20–30 นาที'], ['30-45', '30–45 นาที'], ['gt45', 'มากกว่า 45 นาที']];
var PLACE_CHOICES = [['inside_school', 'จอดส่งภายในบริเวณโรงเรียน'], ['at_gate', 'จอดส่งที่ประตู/ริมถนนหน้าโรงเรียน'], ['side_street', 'จอดส่งที่ถนนข้างเคียงแล้วเดินเข้าโรงเรียน'], ['far_walk', 'ลงรถไกลจากโรงเรียนแล้วเดินมา'], ['not_applicable', 'ไม่เกี่ยวข้อง (เดิน/ขี่เอง)']];
var TRIED_CHOICES = SOLUTION_CHOICES.concat([['none', 'ไม่ทราบ / ไม่ได้เข้าร่วม']]);

/**
 * Question definition: key (matches the web app field), type, title (Thai, also the sheet header),
 * choices [[value,label]], required.  type: choice | checkbox | scale | date | consent
 */
function formDefs_() {
  var am = slotChoices_(VST.MORNING), pm = slotChoices_(VST.AFTERNOON);
  var amB = slotChoices_(VST.MORNING, 'เช้า ').map(function (c) { return ['am|' + c[0], c[1]]; });
  var pmB = slotChoices_(VST.AFTERNOON, 'บ่าย ').map(function (c) { return ['pm|' + c[0], c[1]]; });
  var consent = { key: 'consent', type: 'consent', title: 'การยินยอมเข้าร่วม', help: VST.CONSENT_TEXT, required: true };
  var baseline = function () { return [
    { key: 'grade', section: 'ส่วนที่ 1 ข้อมูลทั่วไป', type: 'choice', title: 'ระดับชั้น', choices: GRADE_CHOICES, required: true },
    { key: 'distance', type: 'choice', title: 'บ้านอยู่ห่างจากโรงเรียนประมาณเท่าใด', choices: DIST_CHOICES, required: true },
    { key: 'method', section: 'ส่วนที่ 2 การเดินทาง', type: 'choice', title: 'วิธีเดินทางมาโรงเรียนหลักตอนเช้า', choices: METHOD_CHOICES, required: true },
    { key: 'pm_method', type: 'choice', title: 'วิธีเดินทางกลับบ้านหลักตอนเย็น', choices: METHOD_CHOICES, required: true },
    { key: 'travel_time', type: 'choice', title: 'ปกติใช้เวลาเดินทางจากบ้านถึงโรงเรียน (รวมเวลาที่ติดขัด) นานเท่าใด', choices: TRAVEL_CHOICES, required: true },
    { key: 'arrival_slot', section: 'ส่วนที่ 3 เวลาและความล่าช้า', type: 'choice', title: 'ปกติมาถึงโรงเรียนช่วงเวลาใด', choices: am, required: true },
    { key: 'departure_slot', type: 'choice', title: 'ปกติออกจากโรงเรียนช่วงเวลาใด', choices: pm, required: true },
    { key: 'morning_delay', type: 'choice', title: 'ช่วงเช้า คุณเสียเวลาเพราะการจราจรติดขัดหน้าโรงเรียนเฉลี่ยกี่นาที', choices: TIME_CHOICES, required: true },
    { key: 'afternoon_delay', type: 'choice', title: 'ช่วงบ่าย คุณเสียเวลาเพราะการจราจรติดขัดหน้าโรงเรียนเฉลี่ยกี่นาที', choices: TIME_CHOICES, required: true },
    { key: 'pickup_wait', type: 'choice', title: 'ช่วงบ่าย รอรถมารับเฉลี่ยกี่นาที (ถ้าไม่มีคนมารับให้เลือก "ไม่ล่าช้า")', choices: TIME_CHOICES, required: true },
    { key: 'occupancy', section: 'ส่วนที่ 4 การรับ-ส่งนักเรียน', type: 'choice', title: 'ถ้ามีรถมาส่ง/รับ: มีนักเรียนโรงเรียนนี้ในรถคันเดียวกันรวมตัวคุณกี่คน (ข้ามได้ถ้าเดิน/จักรยาน)', choices: OCC_CHOICES, required: false },
    { key: 'dropoff_place', type: 'choice', title: 'ปกติลงรถ/ขึ้นรถที่ใด', choices: PLACE_CHOICES, required: false },
    { key: 'dropoff_duration', type: 'choice', title: 'ถ้ามีรถมาส่ง: ใช้เวลาจอดส่งหน้าโรงเรียนประมาณเท่าใด (ข้ามได้)', choices: DROP_CHOICES, required: false },
    { key: 'severity', section: 'ส่วนที่ 5 ความคิดเห็นเรื่องการจราจร', type: 'scale', title: 'โดยรวม การจราจรหน้าโรงเรียนติดขัดมากเพียงใด (1 = น้อยมาก, 5 = มากที่สุด)', low: 1, high: 5, lowLabel: 'น้อยมาก', highLabel: 'มากที่สุด', required: true },
    { key: 'causes', type: 'checkbox', title: 'คุณคิดว่าสาเหตุของการจราจรติดขัดคืออะไร (เลือกได้หลายข้อ)', choices: CAUSE_CHOICES, required: true },
    { key: 'area', type: 'choice', title: 'บริเวณที่ติดขัดมากที่สุด', choices: VST.AREAS, required: true }
  ]; };
  var a = [consent].concat(baseline(), [
    { key: 'flex_arrival', section: 'ส่วนที่ 6 ความยืดหยุ่นและแนวทางแก้ปัญหา', type: 'choice', title: 'ถ้าโรงเรียนอนุญาต คุณ/ครอบครัวสามารถปรับเวลามาถึงโรงเรียนได้มากที่สุดเท่าใด', choices: FLEX_CHOICES, required: true },
    { key: 'carpool', type: 'choice', title: 'สนใจเดินทางร่วมกับเพื่อนนักเรียนโดยได้รับความยินยอมจากผู้ปกครองหรือไม่', choices: YMN_CHOICES, required: true }
  ], SOLUTION_CHOICES.map(function (s) {
    return { key: 'acc_' + s[0], type: 'scale', title: 'คุณยอมรับแนวทางนี้เพียงใด: ' + s[1] + ' (1 = ไม่ยอมรับ, 5 = ยอมรับมาก)', low: 1, high: 5, lowLabel: 'ไม่ยอมรับ', highLabel: 'ยอมรับมาก', required: true };
  }));
  var b = [
    { key: 'date', section: 'บันทึกประจำวัน', type: 'date', title: 'วันที่', required: true },
    { key: 'slot', type: 'choice', title: 'ช่วงเวลาที่มาถึง/ออกจากโรงเรียน', choices: amB.concat(pmB), required: true },
    { key: 'method', type: 'choice', title: 'วิธีเดินทางวันนี้', choices: METHOD_CHOICES, required: true },
    { key: 'delay', type: 'choice', title: 'เสียเวลาเพราะการจราจรติดขัดกี่นาที', choices: TIME_CHOICES, required: true },
    { key: 'wait', type: 'choice', title: 'ถ้าเป็นช่วงบ่าย: รอรถรับกี่นาที (ข้ามได้)', choices: TIME_CHOICES, required: false },
    { key: 'unusual', type: 'checkbox', title: 'วันนี้มีเหตุการณ์ผิดปกติหรือไม่', choices: UNUSUAL_CHOICES, required: true },
    { key: 'grade', type: 'choice', title: 'ระดับชั้น (ไม่บังคับ)', choices: GRADE_CHOICES, required: false }
  ];
  var c = [consent].concat(baseline(), [
    { key: 'satisfaction', section: 'ส่วนที่ 6 ผลหลังการทดลอง', type: 'scale', title: 'โดยรวมพึงพอใจกับแนวทางที่ทดลองใช้เพียงใด (1 = ไม่พอใจ, 5 = พอใจมาก)', low: 1, high: 5, lowLabel: 'ไม่พอใจ', highLabel: 'พอใจมาก', required: true },
    { key: 'solution_tried', type: 'choice', title: 'แนวทางที่คุณเข้าร่วมทดลอง', choices: TRIED_CHOICES, required: true }
  ]);
  return {
    A: { title: 'แบบสำรวจพฤติกรรมการเดินทางของนักเรียนโรงเรียนวารีเชียงใหม่', description: 'โครงงานนักเรียน Varee Smart Traffic (ไม่ใช่บริการทางการของโรงเรียน) แบบสำรวจนี้ไม่ระบุตัวตน ตอบครั้งเดียว ใช้เวลาประมาณ 5 นาที', questions: a },
    B: { title: 'แบบบันทึกประสบการณ์การจราจรประจำวัน', description: 'ตอบสั้น ๆ ไม่ถึง 1 นาที ไม่ระบุตัวตน (ไม่บังคับ)', questions: b },
    C: { title: 'แบบประเมินผลหลังการทดลองใช้แนวทางแก้ไขปัญหาการจราจร', description: 'คำถามพื้นฐานชุดเดียวกับแบบสำรวจแรก เพื่อเปรียบเทียบก่อน-หลัง ไม่ระบุตัวตน', questions: c }
  };
}
