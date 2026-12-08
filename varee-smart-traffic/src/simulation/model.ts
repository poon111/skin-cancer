/**
 * Basic queue simulation of the drop-off / pick-up zone (15-minute intervals).
 *   Remaining queue_t = max(0, queue_{t-1} + incoming_t - served_t)
 *   served capacity   = servicePositions * (interval seconds / average service duration)
 * RESULTS ARE SIMULATED ESTIMATES, NOT MEASUREMENTS, AND ARE NOT GUARANTEED REAL-WORLD IMPROVEMENTS.
 */
export interface Scenario {
  name: string;
  participationPct: number; // % of vehicles/students following the scenario (0–100)
  shiftWillingPct: number; // % of participants willing to change arrival time (0–100)
  scenarioOccupancy: number; // students per vehicle for participants
  serviceSec: number; // average service (drop-off/pick-up) duration per vehicle, seconds
  allowedIntervals: boolean[]; // which intervals students may shift into (approved periods)
}
export interface SimInput {
  slots: string[];
  baseVehicles: number[]; // estimated vehicles per interval in the real (scaled) population
  baseOccupancy: number; // students per vehicle in the baseline
  servicePositions: number; // approved service positions (must be verified by the school)
  baseServiceSec: number;
  intervalMin: number;
  trailing?: number; // extra empty intervals to let the queue clear (default 8)
}
export interface SimRow { slot: string; incoming: number; capacity: number; served: number; queueEnd: number; waitMin: number }
export interface SimResult {
  rows: SimRow[];
  demand: number[];
  peakDemand: number;
  peakQueue: number;
  maxWaitMin: number;
  avgWaitMin: number;
  clearIntervals: number; // intervals after the window until queue is empty (0 = cleared in window)
  totalVehicles: number;
}

export const capacityPerInterval = (positions: number, serviceSec: number, intervalMin: number) =>
  serviceSec > 0 ? (positions * intervalMin * 60) / serviceSec : 0;

/** Water-filling: add `pool` vehicles to allowed intervals, lowest levels first. */
export function waterFill(levels: number[], allowed: boolean[], pool: number): number[] {
  const out = [...levels];
  const idx = out.map((_, i) => i).filter((i) => allowed[i]);
  if (!idx.length || pool <= 0) return out;
  let lo = Math.min(...idx.map((i) => out[i])), hi = Math.max(...idx.map((i) => out[i])) + pool;
  for (let it = 0; it < 60; it++) {
    const mid = (lo + hi) / 2;
    const used = idx.reduce((a, i) => a + Math.max(0, mid - out[i]), 0);
    if (used > pool) hi = mid; else lo = mid;
  }
  for (const i of idx) out[i] = Math.max(out[i], lo);
  return out;
}

/** Apply a scenario to baseline demand. Shifts come only from above-average (peak) intervals. */
export function applyScenario(input: SimInput, sc: Scenario): number[] {
  const p = sc.participationPct / 100, w = sc.shiftWillingPct / 100;
  const v = input.baseVehicles;
  const avg = v.length ? v.reduce((a, b) => a + b, 0) / v.length : 0;
  const f = p * w;
  const removed = v.map((x) => (x > avg ? f * x : 0));
  const pool = removed.reduce((a, b) => a + b, 0);
  const kept = v.map((x, i) => x - removed[i]);
  const shifted = waterFill(kept, sc.allowedIntervals.length === v.length ? sc.allowedIntervals : v.map(() => true), pool);
  const occRatio = sc.scenarioOccupancy > input.baseOccupancy ? input.baseOccupancy / sc.scenarioOccupancy : 1;
  return shifted.map((x) => x * (1 - p + p * occRatio));
}

export function runQueue(demand: number[], slots: string[], capacity: number, intervalMin: number, trailing = 8): SimResult {
  const rows: SimRow[] = [];
  let q = 0;
  const n = demand.length;
  for (let t = 0; t < n + trailing; t++) {
    const incoming = t < n ? demand[t] : 0;
    const served = Math.min(capacity, q + incoming);
    q = Math.max(0, q + incoming - capacity);
    rows.push({ slot: t < n ? slots[t] : `+${t - n + 1}`, incoming, capacity, served, queueEnd: q, waitMin: capacity > 0 ? (q / capacity) * intervalMin : 0 });
    if (t >= n - 1 && q < 1e-9) break;
  }
  const totalVehicles = demand.reduce((a, b) => a + b, 0);
  const vehMin = rows.reduce((a, r) => a + r.queueEnd * intervalMin, 0);
  const lastNonZero = rows.map((r) => r.queueEnd > 1e-9).lastIndexOf(true);
  return {
    rows, demand, peakDemand: Math.max(0, ...demand), peakQueue: Math.max(0, ...rows.map((r) => r.queueEnd)),
    maxWaitMin: Math.max(0, ...rows.map((r) => r.waitMin)), avgWaitMin: totalVehicles > 0 ? vehMin / totalVehicles : 0,
    clearIntervals: Math.max(0, lastNonZero + 1 - n), totalVehicles,
  };
}

export function simulate(input: SimInput, sc?: Scenario): SimResult {
  const demand = sc ? applyScenario(input, sc) : input.baseVehicles;
  const sec = sc ? sc.serviceSec : input.baseServiceSec;
  return runQueue(demand, input.slots, capacityPerInterval(input.servicePositions, sec, input.intervalMin), input.intervalMin, input.trailing ?? 8);
}

/** Calibration: ratio of observed vehicle counts to estimated counts over matching intervals. */
export function calibrationFactor(observed: { slot: string; count: number }[], slots: string[], est: number[]) {
  let o = 0, e = 0, n = 0;
  for (const ob of observed) {
    const i = slots.indexOf(ob.slot);
    if (i >= 0) { o += ob.count; e += est[i]; n++; }
  }
  return n >= 2 && e > 0 ? { factor: o / e, matched: n } : undefined;
}

export const reduction = (base: number, scen: number) => (base > 0 ? ((base - scen) / base) * 100 : 0);

export interface PresetBase { occupancy: number; serviceSec: number }
/** Starting points only – every value stays adjustable and is an assumption, not a prediction. */
export const PRESETS: { key: string; th: string; en: string; patch: (b: PresetBase) => Partial<Scenario> }[] = [
  { key: 'redistribute', th: 'กระจายเวลามาถึงโดยสมัครใจ', en: 'Voluntary redistribution of arrival times', patch: (b) => ({ participationPct: 60, shiftWillingPct: 30, scenarioOccupancy: b.occupancy, serviceSec: b.serviceSec }) },
  { key: 'dropoff', th: 'ลดเวลารับ-ส่ง (ลด 20%)', en: 'Reduced drop-off duration (-20%)', patch: (b) => ({ participationPct: 0, shiftWillingPct: 0, scenarioOccupancy: b.occupancy, serviceSec: Math.round(b.serviceSec * 0.8) }) },
  { key: 'occupancy', th: 'เพิ่มจำนวนนักเรียนต่อคัน', en: 'Increased vehicle occupancy', patch: (b) => ({ participationPct: 30, shiftWillingPct: 0, scenarioOccupancy: Math.max(b.occupancy + 0.7, 2.2), serviceSec: b.serviceSec }) },
  { key: 'pickup', th: 'ประสานการรับกลับบ้านให้ดีขึ้น', en: 'Improved pickup coordination', patch: (b) => ({ participationPct: 50, shiftWillingPct: 20, scenarioOccupancy: b.occupancy, serviceSec: Math.round(b.serviceSec * 0.9) }) },
];
