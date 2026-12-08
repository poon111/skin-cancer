import type { Settings, SurveyId } from '../types';
import { CAUSES, DISTANCES, DROP_BUCKETS, FLEX, GRADES, METHODS, PLACES, TRAVEL_TIMES, SOLUTIONS, TIME_BUCKETS, UNUSUAL } from '../utils/buckets';
import { slotLabel, slotsWithEdges, windowSlots } from '../utils/time';

export interface Opt { value: string; th: string; en: string }
export interface Q {
  key: string; type: 'choice' | 'multi' | 'scale' | 'date' | 'consent';
  th: string; en: string; required: boolean; options?: Opt[]; section?: { th: string; en: string }; lowTh?: string; highTh?: string; lowEn?: string; highEn?: string;
}
/** Keys and option values are identical to google-apps-script/config.gs so web and Forms submissions share one schema. */
export const CONSENT_TH = 'ฉันเข้าใจว่าแบบสำรวจนี้ไม่ระบุตัวตน (ไม่เก็บชื่อ รหัสนักเรียน ที่อยู่ เบอร์โทร ทะเบียนรถ หรือพิกัด GPS) ใช้เพื่อโครงงานนักเรียนวิเคราะห์การจราจร และฉันสมัครใจตอบ';
export const CONSENT_EN = 'I understand this survey is anonymous (no name, student ID, address, phone, licence plate or GPS), is used for a student traffic research project, and I take part voluntarily.';

const time: Opt[] = TIME_BUCKETS.map((b) => ({ value: b.key, th: b.th, en: b.en }));
const slotOpts = (w: Settings['morningWindow'], s: Settings, prefix = ''): Opt[] => slotsWithEdges(w, s.intervalMin).map((x) => ({ value: prefix + x, th: slotLabel(x, s.intervalMin, 'th'), en: slotLabel(x, s.intervalMin, 'en') }));

export function surveyDefs(s: Settings): Record<SurveyId, { th: string; en: string; questions: Q[] }> {
  const consent: Q = { key: 'consent', type: 'consent', th: CONSENT_TH, en: CONSENT_EN, required: true };
  const sec = (th: string, en: string) => ({ th, en });
  const baseline: Q[] = [
    { key: 'grade', section: sec('ส่วนที่ 1 ข้อมูลทั่วไป', 'Part 1 · About you'), type: 'choice', th: 'ระดับชั้น', en: 'Grade', required: true, options: GRADES.map((g) => ({ value: g, th: g.replace('M', 'มัธยมศึกษาปีที่ '), en: g.replace('M', 'Mathayom ') })) },
    { key: 'distance', type: 'choice', th: 'บ้านอยู่ห่างจากโรงเรียนประมาณเท่าใด', en: 'How far is your home from school?', required: true, options: DISTANCES.map((x) => ({ value: x.key, th: x.th, en: x.en })) },
    { key: 'method', section: sec('ส่วนที่ 2 การเดินทาง', 'Part 2 · How you travel'), type: 'choice', th: 'วิธีเดินทางมาโรงเรียนหลักตอนเช้า', en: 'Main way you travel to school in the morning', required: true, options: METHODS.map((m) => ({ value: m.key, th: m.th, en: m.en })) },
    { key: 'pm_method', type: 'choice', th: 'วิธีเดินทางกลับบ้านหลักตอนเย็น', en: 'Main way you travel home in the afternoon', required: true, options: METHODS.map((m) => ({ value: m.key, th: m.th, en: m.en })) },
    { key: 'travel_time', type: 'choice', th: 'ปกติใช้เวลาเดินทางจากบ้านถึงโรงเรียน (รวมเวลาที่ติดขัด) นานเท่าใด', en: 'Usual door-to-door travel time to school (including congestion)', required: true, options: TRAVEL_TIMES.map((x) => ({ value: x.key, th: x.th, en: x.en })) },
    { key: 'arrival_slot', section: sec('ส่วนที่ 3 เวลาและความล่าช้า', 'Part 3 · Timing and delays'), type: 'choice', th: 'ปกติมาถึงโรงเรียนช่วงเวลาใด', en: 'When do you usually arrive at school?', required: true, options: slotOpts(s.morningWindow, s) },
    { key: 'departure_slot', type: 'choice', th: 'ปกติออกจากโรงเรียนช่วงเวลาใด', en: 'When do you usually leave school?', required: true, options: slotOpts(s.afternoonWindow, s) },
    { key: 'morning_delay', type: 'choice', th: 'ช่วงเช้า คุณเสียเวลาเพราะการจราจรติดขัดหน้าโรงเรียนเฉลี่ยกี่นาที', en: 'Morning: average minutes lost to traffic near school', required: true, options: time },
    { key: 'afternoon_delay', type: 'choice', th: 'ช่วงบ่าย คุณเสียเวลาเพราะการจราจรติดขัดหน้าโรงเรียนเฉลี่ยกี่นาที', en: 'Afternoon: average minutes lost to traffic near school', required: true, options: time },
    { key: 'pickup_wait', type: 'choice', th: 'ช่วงบ่าย รอรถมารับเฉลี่ยกี่นาที (ถ้าไม่มีคนมารับให้เลือก "ไม่ล่าช้า")', en: 'Afternoon: average minutes waiting for pickup ("No delay" if none)', required: true, options: time },
    { key: 'occupancy', section: sec('ส่วนที่ 4 การรับ-ส่งนักเรียน', 'Part 4 · Pick-up and drop-off'), type: 'choice', th: 'ถ้ามีรถมาส่ง/รับ: มีนักเรียนโรงเรียนนี้ในรถคันเดียวกันรวมตัวคุณกี่คน (ข้ามได้ถ้าเดิน/จักรยาน)', en: 'If a vehicle brings you: how many students of this school ride in it, including you? (skip if walking/cycling)', required: false, options: ['1', '2', '3', '4', '5'].map((n) => ({ value: n, th: n === '5' ? '5 คนขึ้นไป' : `${n} คน`, en: n === '5' ? '5 or more' : n })) },
    { key: 'dropoff_place', type: 'choice', th: 'ปกติลงรถ/ขึ้นรถที่ใด', en: 'Where do you usually get out of / into the vehicle?', required: false, options: PLACES.map((x) => ({ value: x.key, th: x.th, en: x.en })) },
    { key: 'dropoff_duration', type: 'choice', th: 'ถ้ามีรถมาส่ง: ใช้เวลาจอดส่งหน้าโรงเรียนประมาณเท่าใด (ข้ามได้)', en: 'If dropped off: how long does the vehicle stop? (optional)', required: false, options: DROP_BUCKETS.map((b) => ({ value: b.key, th: b.th, en: b.en })) },
    { key: 'severity', section: sec('ส่วนที่ 5 ความคิดเห็นเรื่องการจราจร', 'Part 5 · Your view of the traffic'), type: 'scale', th: 'โดยรวม การจราจรหน้าโรงเรียนติดขัดมากเพียงใด', en: 'Overall, how congested is traffic near the school?', required: true, lowTh: 'น้อยมาก', highTh: 'มากที่สุด', lowEn: 'Very little', highEn: 'Extremely' },
    { key: 'causes', type: 'multi', th: 'คุณคิดว่าสาเหตุของการจราจรติดขัดคืออะไร (เลือกได้หลายข้อ)', en: 'What causes the congestion? (select all that apply)', required: true, options: CAUSES.map((c) => ({ value: c.key, th: c.th, en: c.en })) },
    { key: 'area', type: 'choice', th: 'บริเวณที่ติดขัดมากที่สุด', en: 'Where is it most congested?', required: true, options: s.areas.map((a) => ({ value: a.key, th: a.label, en: a.label })) },
  ];
  const acc: Q[] = SOLUTIONS.map((x) => ({ key: `acc_${x.key}`, type: 'scale', th: `คุณยอมรับแนวทางนี้เพียงใด: ${x.th}`, en: `How acceptable is: ${x.en}`, required: true, lowTh: 'ไม่ยอมรับ', highTh: 'ยอมรับมาก', lowEn: 'Not acceptable', highEn: 'Very acceptable' }));
  const am = windowSlots(s.morningWindow, s.intervalMin), pm = windowSlots(s.afternoonWindow, s.intervalMin);
  return {
    A: {
      th: 'แบบสำรวจพฤติกรรมการเดินทางของนักเรียนโรงเรียนวารีเชียงใหม่', en: 'Travel behaviour survey (Varee Chiangmai School students)',
      questions: [consent, ...baseline,
        { key: 'flex_arrival', section: sec('ส่วนที่ 6 ความยืดหยุ่นและแนวทางแก้ปัญหา', 'Part 6 · Flexibility and ideas'), type: 'choice', th: 'ถ้าโรงเรียนอนุญาต คุณ/ครอบครัวปรับเวลามาถึงได้มากที่สุดเท่าใด', en: 'If the school allowed it, how much could you shift your arrival time?', required: true, options: FLEX.map((f) => ({ value: f.key, th: f.th, en: f.en })) },
        { key: 'carpool', type: 'choice', th: 'สนใจเดินทางร่วมกับเพื่อนโดยได้รับความยินยอมจากผู้ปกครองหรือไม่', en: 'Interested in sharing rides with classmates (with parental approval)?', required: true, options: [{ value: 'yes', th: 'สนใจ', en: 'Yes' }, { value: 'maybe', th: 'อาจจะ (ขึ้นกับเงื่อนไข)', en: 'Maybe' }, { value: 'no', th: 'ไม่สนใจ', en: 'No' }] },
        ...acc],
    },
    B: {
      th: 'แบบบันทึกประสบการณ์การจราจรประจำวัน', en: 'Daily traffic experience log',
      questions: [
        { key: 'date', section: sec('บันทึกประจำวัน', 'Daily log'), type: 'date', th: 'วันที่', en: 'Date', required: true },
        { key: 'slot', type: 'choice', th: 'ช่วงเวลาที่มาถึง/ออกจากโรงเรียน', en: 'Interval when you arrived/left', required: true, options: [
          ...slotOpts(s.morningWindow, s, 'am|').filter((o) => o.value === 'am|before' || o.value === 'am|after' || am.includes(o.value.slice(3))).map((o) => ({ ...o, th: `เช้า ${o.th}`, en: `AM ${o.en}` })),
          ...slotOpts(s.afternoonWindow, s, 'pm|').filter((o) => o.value === 'pm|before' || o.value === 'pm|after' || pm.includes(o.value.slice(3))).map((o) => ({ ...o, th: `บ่าย ${o.th}`, en: `PM ${o.en}` }))] },
        { key: 'method', type: 'choice', th: 'วิธีเดินทางวันนี้', en: 'Transport today', required: true, options: METHODS.map((m) => ({ value: m.key, th: m.th, en: m.en })) },
        { key: 'delay', type: 'choice', th: 'เสียเวลาเพราะการจราจรติดขัดกี่นาที', en: 'Minutes lost to traffic', required: true, options: time },
        { key: 'wait', type: 'choice', th: 'ถ้าเป็นช่วงบ่าย: รอรถรับกี่นาที (ข้ามได้)', en: 'Afternoon only: minutes waiting for pickup (optional)', required: false, options: time },
        { key: 'unusual', type: 'multi', th: 'วันนี้มีเหตุการณ์ผิดปกติหรือไม่', en: 'Anything unusual today?', required: true, options: UNUSUAL.map((u) => ({ value: u.key, th: u.th, en: u.en })) },
        { key: 'grade', type: 'choice', th: 'ระดับชั้น (ไม่บังคับ)', en: 'Grade (optional)', required: false, options: GRADES.map((g) => ({ value: g, th: g.replace('M', 'ม.'), en: g })) },
      ],
    },
    C: {
      th: 'แบบประเมินผลหลังการทดลองใช้แนวทางแก้ไขปัญหาการจราจร', en: 'Post-trial evaluation',
      questions: [consent, ...baseline,
        { key: 'satisfaction', section: sec('ส่วนที่ 6 ผลหลังการทดลอง', 'Part 6 · After the trial'), type: 'scale', th: 'โดยรวมพึงพอใจกับแนวทางที่ทดลองใช้เพียงใด', en: 'How satisfied are you with the trialled solution?', required: true, lowTh: 'ไม่พอใจ', highTh: 'พอใจมาก', lowEn: 'Not satisfied', highEn: 'Very satisfied' },
        { key: 'solution_tried', type: 'choice', th: 'แนวทางที่คุณเข้าร่วมทดลอง', en: 'Solution you took part in', required: true, options: [...SOLUTIONS.map((x) => ({ value: x.key, th: x.th, en: x.en })), { value: 'none', th: 'ไม่ทราบ / ไม่ได้เข้าร่วม', en: 'Not sure / did not take part' }] }],
    },
  };
}
export type Answers = Record<string, string | string[] | number>;
export const missingRequired = (qs: Q[], a: Answers) => qs.filter((q) => q.required && (a[q.key] === undefined || a[q.key] === '' || (Array.isArray(a[q.key]) && (a[q.key] as string[]).length === 0) || (q.type === 'consent' && a[q.key] !== 'yes'))).map((q) => q.key);
