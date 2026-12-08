import type { Settings, TrafficRecord } from '../types';
import {
  acceptanceMeans, avgAfternoonDelay, avgMorningDelay, avgPickupWait, carpoolShare, causeDistribution, flexibilityDistribution, flexibleShare,
  delayByPlace, distanceDistribution, methodDistribution, peakSlot, severityDistribution, slotDistribution, vehicleOccupancy,
} from './aggregate';
import { evaluate } from './evaluation';
import { generateRecommendations } from '../recommendations/engine';
import { OFFICIAL } from '../config/defaults';
import { fmt } from '../utils/stats';

export interface ReportSection { title: string; paragraphs: string[]; bullets?: string[]; table?: { head: string[]; rows: string[][] } }
export interface Report { title: string; subtitle: string; banner?: string; sections: ReportSection[]; csv: Record<string, string | number>[] }

export function buildReport(records: TrafficRecord[], s: Settings, mode: 'demo' | 'live', lang: 'th' | 'en'): Report {
  const T = (th: string, en: string) => (lang === 'th' ? th : en);
  const k = s.suppressionK;
  const A = records.filter((r) => r.survey === 'A'), B = records.filter((r) => r.survey === 'B'), C = records.filter((r) => r.survey === 'C');
  const csv: Report['csv'] = [];
  const add = (section: string, metric: string, category: string, value: number | string, n: number) => csv.push({ section, metric, category, value: typeof value === 'number' ? Math.round(value * 100) / 100 : value, n });
  const enough = A.length >= k;

  const arr = slotDistribution(A, 'arrival', s, lang), dep = slotDistribution(A, 'departure', s, lang);
  const pa = peakSlot(arr), pd = peakSlot(dep);
  const methods = methodDistribution(A, k, lang);
  const sev = severityDistribution(A, k);
  const causes = causeDistribution(A, k, lang).filter((c) => !c.suppressed && c.count > 0).slice(0, 5);
  const flex = flexibilityDistribution(A, k, lang);
  const acc = acceptanceMeans(A, k, lang);
  const occ = vehicleOccupancy(A);
  const mDelay = avgMorningDelay(A), aDelay = avgAfternoonDelay(A), wait = avgPickupWait(A);

  if (enough) {
    add('overview', 'responses_A', 'all', A.length, A.length); add('overview', 'responses_B', 'all', B.length, B.length); add('overview', 'responses_C', 'all', C.length, C.length);
    add('overview', 'avg_morning_delay_min', 'A', mDelay ?? '', A.length); add('overview', 'avg_afternoon_delay_min', 'A', aDelay ?? '', A.length); add('overview', 'avg_pickup_wait_min', 'A', wait ?? '', A.length);
    if (occ) add('overview', 'students_per_vehicle', 'A', occ, A.length);
    acc.forEach((a) => { if (a.positive !== undefined) add('acceptance', 'pct_rating_4_5', a.label, a.positive * 100, a.n); });
    distanceDistribution(A, k, lang).forEach((m) => add('distance', 'share_pct', m.label, m.suppressed ? 'suppressed' : m.pct, m.suppressed ? 0 : m.count));
    delayByPlace(A, k, lang).forEach((x) => { if (x.morning !== undefined) add('delay_by_dropoff_place', 'avg_morning_delay_min', x.label, x.morning, x.n); });
    methods.forEach((m) => add('methods', 'share_pct', m.label, m.suppressed ? 'suppressed' : m.pct, m.suppressed ? 0 : m.count));
    arr.forEach((m) => add('arrival', 'share_pct', m.label, m.suppressed ? 'suppressed' : m.pct, m.suppressed ? 0 : m.count));
    dep.forEach((m) => add('departure', 'share_pct', m.label, m.suppressed ? 'suppressed' : m.pct, m.suppressed ? 0 : m.count));
    sev.forEach((m) => add('severity', 'share_pct', m.label, m.suppressed ? 'suppressed' : m.pct, m.suppressed ? 0 : m.count));
    flex.forEach((m) => add('flexibility', 'share_pct', m.label, m.suppressed ? 'suppressed' : m.pct, m.suppressed ? 0 : m.count));
  }

  const rec = generateRecommendations(records, s, lang);
  const ev = evaluate(A, C, s, lang);
  ev.metrics.forEach((m) => { if (!m.insufficient) { add('evaluation', `${m.key}_before`, 'A', m.before ?? '', m.nBefore); add('evaluation', `${m.key}_after`, 'C', m.after ?? '', m.nAfter); add('evaluation', `${m.key}_change_pct`, 'A→C', m.changePct ?? '', m.nAfter); } });

  const sections: ReportSection[] = [
    { title: T('1. ที่มาและความสำคัญ', '1. Background'), paragraphs: [
      T(`โรงเรียนวารีเชียงใหม่ (${OFFICIAL.address}) ประสบปัญหาการจราจรติดขัดในช่วงรับ-ส่งนักเรียน โครงงานนี้เป็นโครงงานวิจัยและพัฒนาของนักเรียนชั้นมัธยมศึกษาปีที่ 4 ไม่ใช่บริการควบคุมการจราจรอย่างเป็นทางการของโรงเรียน`, `Varee Chiangmai School (${OFFICIAL.address}) experiences congestion around arrival and dismissal. This is a Mathayom 4 student research project, not an official school traffic-control service.`),
      T('ข้อมูลเฉพาะของโรงเรียนที่ยังไม่ได้รับการยืนยัน (ชื่อประตู ขนาดถนน ทิศทางจราจร ความจุ จำนวนนักเรียน กฎจราจร) ไม่ได้ถูกสมมติในรายงานนี้', 'School-specific facts that are not yet verified (entrance names, road dimensions, traffic directions, capacity, student population, regulations) are not assumed in this report.'),
    ] },
    { title: T('2. วัตถุประสงค์', '2. Objectives'), paragraphs: [], bullets: [
      T('ช่วงเวลาที่การจราจรติดขัดรุนแรงที่สุด', 'When congestion is most severe'), T('วิธีเดินทางที่ก่อให้เกิดความต้องการรถมากที่สุด', 'Which methods drive vehicle demand'), T('ระยะเวลาความล่าช้าที่นักเรียนประสบ', 'How long students are delayed'),
      T('จำนวนนักเรียนต่อรถหนึ่งคัน', 'Students per vehicle'), T('รูปแบบการรับ-ส่งที่ทำให้ล่าช้า', 'Which pickup/drop-off arrangements cause delays'), T('สัดส่วนนักเรียนที่ปรับเวลาเดินทางได้', 'How many can adjust schedules'),
      T('แนวทางที่นักเรียนยอมรับ', 'Which solutions are acceptable'), T('ผลการปรับปรุงที่เป็นไปได้', 'How much improvement may be possible') ] },
    { title: T('3. วิธีการดำเนินงาน', '3. Methodology'), paragraphs: [
      T(`เก็บข้อมูลแบบไม่ระบุตัวตนด้วย Google Forms 3 ชุด: A (พฤติกรรมการเดินทาง ตอบครั้งเดียว), B (บันทึกประจำวัน ไม่บังคับ), C (ประเมินหลังทดลอง) กลุ่มเป้าหมาย ม.1–ม.6 จำนวน 200–300 คน ช่วงสังเกตเช้า ${s.morningWindow.start}–${s.morningWindow.end} บ่าย ${s.afternoonWindow.start}–${s.afternoonWindow.end} เป็นเวลา 5 วันเรียนปกติ`, `Anonymous data were collected with three Google Forms: A (travel behaviour, once), B (optional daily log), C (post-trial evaluation). Target: 200–300 students in M1–M6. Observation windows ${s.morningWindow.start}–${s.morningWindow.end} and ${s.afternoonWindow.start}–${s.afternoonWindow.end} over five normal school days.`),
      T(`ความล่าช้าและเวลารอเก็บเป็นช่วง และแปลงเป็นค่ากึ่งกลางช่วง; จำนวนรถประมาณจาก Σ(1/จำนวนนักเรียนต่อคัน); กลุ่มที่มีผู้ตอบน้อยกว่า ${k} คนถูกซ่อน`, `Delay and waiting are collected as ranges and converted to midpoints; vehicles are estimated as Σ(1/students per vehicle); groups with fewer than ${k} respondents are suppressed.`),
      T('แบบจำลองคิว: คิวที่เหลือ = max(0, คิวก่อนหน้า + รถเข้า − รถที่ให้บริการได้) ช่วงละ 15 นาที ผลเป็นการจำลองเท่านั้น', 'Queue model: remaining queue = max(0, previous queue + incoming − served) per 15-minute interval. Results are simulated only.'),
    ] },
    { title: T('4. ผลการสำรวจ', '4. Findings'), paragraphs: enough ? [
      T(`แบบสำรวจพื้นฐาน (A) ${A.length} ฉบับ, บันทึกประจำวัน (B) ${B.length}, หลังทดลอง (C) ${C.length}`, `Baseline (A) ${A.length}, daily logs (B) ${B.length}, post-trial (C) ${C.length} responses.`),
      T(`ความล่าช้าเฉลี่ยช่วงเช้า ${fmt(mDelay)} นาที ช่วงบ่าย ${fmt(aDelay)} นาที เวลารอรับเฉลี่ย ${fmt(wait)} นาที`, `Average morning delay ${fmt(mDelay)} min, afternoon ${fmt(aDelay)} min, pickup waiting ${fmt(wait)} min.`),
      T(`ช่วงมาถึงที่หนาแน่นที่สุด: ${pa?.label ?? '–'}; ช่วงออกที่หนาแน่นที่สุด: ${pd?.label ?? '–'}; นักเรียนต่อคัน (ผู้ใช้ยานพาหนะ): ${fmt(occ, 2)}`, `Busiest arrival interval: ${pa?.label ?? '–'}; busiest departure: ${pd?.label ?? '–'}; students per vehicle: ${fmt(occ, 2)}.`),
      T(`นักเรียนที่ปรับเวลามาถึงได้: ${fmt((flexibleShare(A) ?? NaN) * 100, 0)}%; สนใจเดินทางร่วมกัน (ใช่/อาจจะ): ${fmt((carpoolShare(A) ?? NaN) * 100, 0)}%`, `Able to adjust arrival: ${fmt((flexibleShare(A) ?? NaN) * 100, 0)}%; open to shared rides (yes/maybe): ${fmt((carpoolShare(A) ?? NaN) * 100, 0)}%.`),
      T(`รูปแบบจุดลงรถกับความล่าช้าช่วงเช้า (นาที): ${delayByPlace(A, k, lang).filter((x) => x.morning !== undefined).map((x) => `${x.label} ${fmt(x.morning)}`).join('; ') || '–'}`, `Morning delay by drop-off arrangement (min): ${delayByPlace(A, k, lang).filter((x) => x.morning !== undefined).map((x) => `${x.label} ${fmt(x.morning)}`).join('; ') || '–'}`),
      T(`ความยอมรับแนวทาง (% ให้คะแนน 4–5): ${acc.filter((a) => a.positive !== undefined).map((a) => `${a.label} ${((a.positive as number) * 100).toFixed(0)}%`).join('; ') || '–'}`, `Acceptance (% rating 4–5): ${acc.filter((a) => a.positive !== undefined).map((a) => `${a.label} ${((a.positive as number) * 100).toFixed(0)}%`).join('; ') || '–'}`),
      T(`สาเหตุที่รายงานบ่อย: ${causes.map((c) => `${c.label} (${c.pct.toFixed(0)}%)`).join('; ') || '–'}`, `Most-reported causes: ${causes.map((c) => `${c.label} (${c.pct.toFixed(0)}%)`).join('; ') || '–'}`),
    ] : [T('ข้อมูลยังไม่เพียงพอสำหรับการรายงานผล', 'Not enough data to report findings yet.')],
    table: enough ? { head: [T('วิธีเดินทาง', 'Method'), T('สัดส่วน (%)', 'Share (%)'), 'n'], rows: methods.filter((m) => m.count > 0 || m.suppressed).map((m) => [m.label, m.suppressed ? T('ซ่อน (n น้อย)', 'hidden (small n)') : m.pct.toFixed(1), m.suppressed ? '–' : String(m.count)]) } : undefined },
    { title: T('5. ข้อเสนอแนะ', '5. Recommendations'), paragraphs: rec.sufficient ? (rec.recs.length ? [] : rec.notes) : [rec.reason ?? ''],
      bullets: rec.sufficient ? rec.recs.map((r, i) => `#${i + 1} ${r.problem} → ${r.solution} (${T('ผลโดยประมาณ', 'estimated impact')}: ${r.estimatedImpact}; ${T('ต้องได้รับอนุมัติ', 'approval')}: ${r.approval})`) : undefined },
    { title: T('6. การประเมินก่อน-หลัง', '6. Before-and-after evaluation'),
      paragraphs: ev.hasPost && s.trialApproved ? [T('เปรียบเทียบข้อมูลพื้นฐาน (A) กับหลังทดลอง (C) ที่โรงเรียนอนุมัติ', 'Baseline (A) compared with post-trial (C) data from a school-approved trial.')] : [T('ยังไม่มีการทดลองจริงที่ได้รับอนุมัติ ผลที่เกี่ยวข้องเป็นผลจำลองและข้อเสนอแนะเท่านั้น', 'No school-approved real-world trial has been recorded. Related results are simulation findings and proposals only.')],
      table: ev.hasPost && s.trialApproved ? { head: [T('ตัวชี้วัด', 'Metric'), T('ก่อน', 'Before'), T('หลัง', 'After'), T('เปลี่ยนแปลง %', 'Change %'), T('เป้าหมาย', 'Target')], rows: ev.metrics.map((m) => [m.label, fmt(m.before, 1), fmt(m.after, 1), m.changePct === undefined ? T('ข้อมูลไม่พอ', 'insufficient') : `${m.changePct.toFixed(1)}%`, m.targetPct === undefined ? '–' : `${m.targetMet === undefined ? '?' : m.targetMet ? '✓' : '✗'} (${m.targetPct}%)`]) } : undefined },
    { title: T('7. ข้อจำกัด', '7. Limitations'), paragraphs: [], bullets: [
      T('กลุ่มตัวอย่างเป็นนักเรียน ม.1–ม.6 เท่านั้น ไม่แทนพฤติกรรมของทั้งโรงเรียน', 'Respondents are M1–M6 students only and do not represent the whole school.'),
      T('ข้อมูลเป็นการรายงานด้วยตนเอง และเป็นช่วงเวลา ไม่ใช่การวัดตรง', 'Self-reported, range-based data rather than direct measurement.'),
      T('จำนวนรถเป็นค่าประมาณจากจำนวนนักเรียนต่อคัน', 'Vehicle counts are estimated from occupancy.'),
      T('ผลจำลองไม่ใช่การรับประกันผลจริง', 'Simulated results are not guaranteed real-world improvements.'),
      T('เป้าหมาย (ลดความล่าช้า 20% ลดความต้องการรถสูงสุด 15% ลดเวลารับส่ง 20% ความพึงพอใจ ≥ 80%) เป็นเป้าหมายการวิจัย ไม่ใช่ผลที่ยืนยันแล้ว', 'Targets (−20% delay, −15% peak demand, −20% drop-off duration, ≥ 80% satisfaction) are research targets, not confirmed results.'),
    ] },
    { title: T('8. สรุป', '8. Conclusion'), paragraphs: [mode === 'demo'
      ? T('รายงานนี้สร้างจากข้อมูลสังเคราะห์เพื่อสาธิตระบบเท่านั้น จึงไม่มีข้อสรุปเกี่ยวกับโรงเรียนวารีเชียงใหม่', 'This report was produced from synthetic data to demonstrate the system; it supports NO conclusions about Varee Chiangmai School.')
      : enough ? T('ระบบแสดงให้เห็นว่าข้อมูลการเดินทางจริงของนักเรียนช่วยสนับสนุนการตัดสินใจเพื่อลดการจราจรติดขัดได้ โดยข้อเสนอแนะทั้งหมดต้องได้รับอนุมัติจากโรงเรียนก่อนนำไปใช้', 'Real student transportation data can support practical decisions to reduce congestion; all recommendations need school approval before use.')
        : T('ยังไม่มีข้อมูลเพียงพอสำหรับข้อสรุป', 'Not enough data for conclusions yet.')] },
  ];
  return {
    title: 'Varee Smart Traffic — ' + T('รายงานโครงงาน', 'Project Report'),
    subtitle: T('ระบบวิเคราะห์และแก้ไขปัญหาการจราจรโรงเรียนวารีเชียงใหม่ด้วยข้อมูลและเทคโนโลยี', 'Data-Driven Traffic Congestion Management System for Varee Chiangmai School'),
    banner: mode === 'demo' ? T('ข้อมูลสังเคราะห์สำหรับสาธิต — ไม่ใช่ผลการวิจัยจริง', 'SYNTHETIC DEMO DATA — NOT RESEARCH FINDINGS') : undefined,
    sections, csv,
  };
}
