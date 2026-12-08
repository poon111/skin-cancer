import type { Settings, TrafficRecord } from '../types';
import {
  acceptanceMeans, avgDropoffSec, avgPickupWait, carpoolShare, flexibleShare, slotDistribution,
  vehicleDemand, vehicleOccupancy,
} from '../analytics/aggregate';
import { simulate, type Scenario } from '../simulation/model';

export interface Recommendation {
  id: string;
  problem: string;
  evidence: string[];
  solution: string;
  estimatedImpact: string;
  difficulty: 'low' | 'medium' | 'high';
  limitations: string[];
  approval: string;
  /** component scores 0..1 */
  scores: { evidence: number; impact: number; feasibility: number; cost: number; acceptance: number };
  score: number;
  voluntaryOnly: boolean;
}
export interface RecResult {
  sufficient: boolean;
  reason?: string;
  n: number;
  recs: Recommendation[];
  notes: string[];
}

/** Transparent ranking weights (documented in docs/RESEARCH_METHODOLOGY.md). */
export const WEIGHTS = { evidence: 0.3, impact: 0.25, feasibility: 0.2, cost: 0.1, acceptance: 0.15 };
const clamp = (x: number) => Math.max(0, Math.min(1, x));
const pct = (x: number, d = 0) => `${(x * 100).toFixed(d)}%`;

function rank(r: Omit<Recommendation, 'score'>): Recommendation {
  const s = r.scores;
  const score = s.evidence * WEIGHTS.evidence + s.impact * WEIGHTS.impact + s.feasibility * WEIGHTS.feasibility + s.cost * WEIGHTS.cost + s.acceptance * WEIGHTS.acceptance;
  return { ...r, score };
}


/**
 * Rule-based recommendation engine. Uses baseline (Survey A) records only.
 * Returns no recommendations when the dataset is smaller than `settings.minSample`.
 */
export function generateRecommendations(all: TrafficRecord[], s: Settings, lang: 'th' | 'en' = 'th'): RecResult {
  const T = (th: string, en: string) => (lang === 'th' ? th : en);
  const rs = all.filter((r) => r.survey === 'A');
  const n = rs.length;
  if (n < s.minSample) {
    return { sufficient: false, n, recs: [], notes: [], reason: T(`ข้อมูลไม่เพียงพอ: มีแบบสำรวจพื้นฐาน ${n} ฉบับ (ต้องการอย่างน้อย ${s.minSample})`, `Insufficient data: ${n} baseline responses (minimum ${s.minSample}).`) };
  }
  const recs: Recommendation[] = [];
  const notes: string[] = [];
  const th = s.thresholds;
  const sat = clamp(n / 300); // evidence grows with sample size, saturating at 300
  const acc = Object.fromEntries(acceptanceMeans(rs, s.suppressionK).map((a) => [a.key, a.positive ?? 0.4]));
  const flex = flexibleShare(rs);
  const arr = vehicleDemand(rs, 'arrival', s);
  const baseOcc = vehicleOccupancy(rs) ?? 1;
  const vehTotal = arr.reduce((a, b) => a + b.vehicles, 0);

  // R1: concentrated arrivals -> voluntary staggering (only if some students can shift)
  const arrDist = slotDistribution(rs, 'arrival', s);
  const inWin = arrDist.filter((d) => d.key !== 'before' && d.key !== 'after');
  const inWinTotal = inWin.reduce((a, d) => a + d.count, 0);
  const top = inWin.reduce((a, d) => (d.count > a.count ? d : a), inWin[0]);
  if (inWinTotal > 0 && top && top.count / inWinTotal >= th.peakShare) {
    const share = top.count / inWinTotal;
    if (flex !== undefined && flex < th.minFlexShare) {
      notes.push(T(`นักเรียนเพียง ${pct(flex)} ที่ปรับเวลามาถึงได้ จึงไม่แนะนำให้บังคับเปลี่ยนเวลา`, `Only ${pct(flex)} of students can adjust arrival time, so mandatory schedule changes are NOT recommended.`));
    } else {
      const base = { slots: arr.map((a) => a.slot), baseVehicles: arr.map((a) => a.vehicles), baseOccupancy: baseOcc, servicePositions: 1, baseServiceSec: 60, intervalMin: s.intervalMin };
      const sc: Scenario = { name: 'stagger', participationPct: 100, shiftWillingPct: (flex ?? 0.3) * 100, scenarioOccupancy: baseOcc, serviceSec: 60, allowedIntervals: arr.map(() => true) };
      const b = simulate(base), x = simulate(base, sc);
      const red = b.peakDemand > 0 ? (1 - x.peakDemand / b.peakDemand) * 100 : 0;
      recs.push(rank({
        id: 'stagger-arrival',
        problem: T(`นักเรียนมาถึงกระจุกตัวในช่วง ${top.label} (${pct(share)} ของผู้ที่มาถึงในช่วงสังเกต)`, `Arrivals are concentrated in ${top.label} (${pct(share)} of in-window arrivals).`),
        evidence: [
          T(`แบบสำรวจพื้นฐาน n = ${n}; ช่วงที่หนาแน่นที่สุด ${top.label}`, `Baseline survey n = ${n}; busiest interval ${top.label}`),
          T(`นักเรียนที่ปรับเวลามาถึงได้: ${flex === undefined ? 'ไม่มีข้อมูล' : pct(flex)}`, `Students able to adjust arrival: ${flex === undefined ? 'no data' : pct(flex)}`),
        ],
        solution: T('ตรวจสอบว่านักเรียนที่สมัครใจสามารถกระจายเวลามาถึงไปยังช่วงเวลาอื่นที่โรงเรียนอนุญาตได้หรือไม่', 'Investigate whether willing students can spread arrivals to other school-approved periods.'),
        estimatedImpact: T(`จากแบบจำลอง: ความต้องการรถสูงสุดอาจลดลงได้ประมาณ ${red.toFixed(0)}% หากนักเรียนที่ปรับเวลาได้ทั้งหมดร่วมมือ (ค่าประมาณ ไม่ใช่ผลการวัด)`, `Simulation: peak vehicle demand could fall by about ${red.toFixed(0)}% if all flexible students took part (estimate, not a measured result).`),
        difficulty: 'medium',
        limitations: [T('ขึ้นอยู่กับความสมัครใจและเวลาทำงานของผู้ปกครอง', 'Depends on voluntary participation and parents’ work schedules'), T('ใช้ข้อมูลนักเรียน ม.1–ม.6 เท่านั้น', 'Based on Mathayom 1–6 respondents only')],
        approval: T('ต้องได้รับอนุมัติจากโรงเรียนก่อนทดลองจริง (ช่วงเวลาที่อนุญาตและการดูแลนักเรียน)', 'School approval required before a real trial (approved periods and student supervision).'),
        scores: { evidence: clamp(sat * (0.5 + share)), impact: clamp(red / 30), feasibility: 0.6, cost: 0.9, acceptance: acc.stagger_arrival },
        voluntaryOnly: true,
      }));
    }
  }

  // R2: low occupancy
  const vehUsers = rs.filter((r) => r.occupancy && ['parent_car', 'parent_motorcycle', 'taxi_app', 'private_van', 'songthaew'].includes(r.method ?? ''));
  if (vehUsers.length >= s.minSample / 2 && baseOcc < th.lowOccupancy) {
    const cp = carpoolShare(rs);
    const target = Math.min(2.2, baseOcc + 0.5);
    const redVeh = (1 - baseOcc / target) * 100;
    recs.push(rank({
      id: 'shared-ride',
      problem: T(`จำนวนนักเรียนต่อคันต่ำ (เฉลี่ย ${baseOcc.toFixed(2)} คน/คัน)`, `Low vehicle occupancy (${baseOcc.toFixed(2)} students per vehicle).`),
      evidence: [T(`ผู้ใช้ยานพาหนะที่ตอบ ${vehUsers.length} คน`, `${vehUsers.length} vehicle-using respondents`), T(`สนใจเดินทางร่วมกัน (ใช่/อาจจะ): ${cp === undefined ? 'ไม่มีข้อมูล' : pct(cp)}`, `Open to shared rides (yes/maybe): ${cp === undefined ? 'no data' : pct(cp)}`)],
      solution: T('ประเมินการเดินทางร่วมกันโดยสมัครใจ โดยได้รับความยินยอมจากผู้ปกครอง', 'Evaluate voluntary shared transportation with parental approval.'),
      estimatedImpact: T(`หากเพิ่มเป็น ${target.toFixed(1)} คน/คัน จำนวนรถอาจลดลงได้ประมาณ ${redVeh.toFixed(0)}% (ค่าประมาณ)`, `Raising occupancy to ${target.toFixed(1)} could cut vehicles by about ${redVeh.toFixed(0)}% (estimate).`),
      difficulty: 'medium',
      limitations: [T('ประเด็นความปลอดภัยและความรับผิดชอบ ต้องมีความยินยอมจากผู้ปกครอง', 'Safety and liability require parental consent'), T('ความจุที่นั่งและเส้นทางของแต่ละครอบครัวต่างกัน', 'Families differ in routes and seat capacity')],
      approval: T('ต้องได้รับอนุมัติจากโรงเรียนและความยินยอมของผู้ปกครอง', 'School approval and parental consent required.'),
      scores: { evidence: clamp(sat * (1 - baseOcc / 2.5) + 0.2), impact: clamp(redVeh / 30), feasibility: 0.45, cost: 0.9, acceptance: cp ?? acc.shared_ride },
      voluntaryOnly: true,
    }));
  }

  // R3: long drop-off duration
  const drop = avgDropoffSec(rs);
  if (drop !== undefined && drop >= th.dropoffSec) {
    recs.push(rank({
      id: 'separate-zones',
      problem: T(`ใช้เวลารับ-ส่งนักเรียนนาน (เฉลี่ยประมาณ ${drop.toFixed(0)} วินาที)`, `Long drop-off duration (about ${drop.toFixed(0)} s on average).`),
      evidence: [T(`ผู้ตอบที่ใช้ยานพาหนะ n = ${rs.filter((r) => r.dropoffDuration).length}`, `Vehicle-using respondents n = ${rs.filter((r) => r.dropoffDuration).length}`), T(`เกณฑ์ที่ตั้งไว้: ${th.dropoffSec} วินาที`, `Configured threshold: ${th.dropoffSec} s`)],
      solution: T('พิจารณาแยกพื้นที่ส่งนักเรียนระยะสั้นออกจากพื้นที่รอ', 'Review separating short-term drop-off areas from waiting areas.'),
      estimatedImpact: T('หากลดเวลารับ-ส่ง 20% ความจุของจุดบริการจะเพิ่มประมาณ 25% (คำนวณจากแบบจำลอง)', 'A 20% shorter drop-off raises zone capacity by about 25% (model arithmetic).'),
      difficulty: 'medium',
      limitations: [T('ขึ้นกับพื้นที่ที่โรงเรียนอนุญาต และอาจต้องมีเจ้าหน้าที่ดูแล', 'Depends on space the school permits; may need supervision'), T('ระยะเวลาเป็นค่าประมาณจากช่วงที่นักเรียนรายงาน', 'Durations are estimated from reported ranges')],
      approval: T('ต้องได้รับอนุมัติจากโรงเรียน (การใช้พื้นที่และความปลอดภัย)', 'School approval required (use of space and safety).'),
      scores: { evidence: clamp(sat * (drop / 120)), impact: clamp(0.25 / 0.3), feasibility: 0.5, cost: 0.6, acceptance: acc.separate_zones },
      voluntaryOnly: false,
    }));
  }

  // R4: pickup waiting time
  const wait = avgPickupWait(rs);
  if (wait !== undefined && wait >= th.pickupWaitMin) {
    recs.push(rank({
      id: 'pickup-coordination',
      problem: T(`ผู้ปกครองรอรับช่วงบ่ายนาน (เฉลี่ยประมาณ ${wait.toFixed(1)} นาที)`, `Long afternoon pickup waiting (about ${wait.toFixed(1)} min on average).`),
      evidence: [T(`ผู้ตอบ n = ${rs.filter((r) => r.pickupWait).length}`, `Respondents n = ${rs.filter((r) => r.pickupWait).length}`), T(`เกณฑ์ที่ตั้งไว้: ${th.pickupWaitMin} นาที`, `Configured threshold: ${th.pickupWaitMin} min`)],
      solution: T('ทบทวนการประสานงานและกำหนดเวลารับกลับบ้าน', 'Review pickup coordination and scheduling.'),
      estimatedImpact: T('ประเมินผลได้จากการเปรียบเทียบก่อน-หลัง (ยังไม่มีค่าประมาณเชิงตัวเลขจนกว่าจะมีข้อมูลทดลอง)', 'Measure through before/after comparison (no numeric estimate until trial data exist).'),
      difficulty: 'low',
      limitations: [T('ขึ้นกับความร่วมมือของผู้ปกครองและตารางเลิกเรียน', 'Depends on parent cooperation and dismissal timetable')],
      approval: T('ต้องได้รับอนุมัติจากโรงเรียนก่อนเปลี่ยนวิธีรับนักเรียน', 'School approval required before changing pickup procedures.'),
      scores: { evidence: clamp(sat * (wait / 20)), impact: 0.5, feasibility: 0.75, cost: 0.9, acceptance: acc.pickup_coordination },
      voluntaryOnly: false,
    }));
  }

  // R5: afternoon peak concentration (dismissal)
  const depDist = slotDistribution(rs, 'departure', s);
  const dIn = depDist.filter((d) => d.key !== 'before' && d.key !== 'after');
  const dTot = dIn.reduce((a, d) => a + d.count, 0);
  const dTop = dIn.reduce((a, d) => (d.count > a.count ? d : a), dIn[0]);
  if (dTot > 0 && dTop && dTop.count / dTot >= th.peakShare && (flex === undefined || flex >= th.minFlexShare)) {
    recs.push(rank({
      id: 'stagger-dismissal',
      problem: T(`การออกจากโรงเรียนกระจุกตัวในช่วง ${dTop.label} (${pct(dTop.count / dTot)})`, `Departures are concentrated in ${dTop.label} (${pct(dTop.count / dTot)}).`),
      evidence: [T(`แบบสำรวจพื้นฐาน n = ${n}`, `Baseline survey n = ${n}`)],
      solution: T('หารือกับโรงเรียนว่าจะกระจายเวลากลับบ้านโดยสมัครใจได้หรือไม่ (เช่น กิจกรรมหลังเลิกเรียน)', 'Discuss with the school whether voluntary staggered departure is possible (e.g. after-school activities).'),
      estimatedImpact: T('ยังไม่มีค่าประมาณเชิงตัวเลข ควรทดสอบในหน้าจำลอง', 'No numeric estimate; test in the Simulation page.'),
      difficulty: 'high',
      limitations: [T('เกี่ยวข้องกับตารางเรียนและกิจกรรมของโรงเรียน', 'Touches the school timetable and activities')],
      approval: T('ต้องได้รับอนุมัติจากโรงเรียน', 'School approval required.'),
      scores: { evidence: clamp(sat * (0.5 + dTop.count / dTot)), impact: 0.4, feasibility: 0.3, cost: 0.8, acceptance: acc.stagger_dismissal },
      voluntaryOnly: true,
    }));
  }
  void vehTotal;
  if (!recs.length) notes.push(T('ข้อมูลปัจจุบันไม่เข้าเงื่อนไขของกฎใด ๆ ที่ตั้งไว้ จึงยังไม่มีข้อเสนอแนะ', 'Current data trigger none of the configured rules, so there are no recommendations yet.'));
  recs.sort((a, b) => b.score - a.score);
  return { sufficient: true, n, recs, notes };
}
