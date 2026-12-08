import type { DistItem, Filters, Settings, TrafficRecord } from '../types';
import { CAUSES, DISTANCES, FLEX, GRADES, METHODS, PLACES, SOLUTIONS, TRAVEL_TIMES, dropMid, isVehicleMethod, timeMid } from '../utils/buckets';
import { suppressCounts } from '../utils/privacy';
import { mean } from '../utils/stats';
import { slotLabel, slotsWithEdges, windowSlots } from '../utils/time';

export const defaultFilters: Filters = { grade: 'all', date: 'all', method: 'all', survey: 'all' };

export function filterRecords(rs: TrafficRecord[], f: Filters): TrafficRecord[] {
  return rs.filter((r) =>
    (f.grade === 'all' || r.grade === f.grade) &&
    (f.date === 'all' || r.date === f.date) &&
    (f.method === 'all' || r.method === f.method) &&
    (f.survey === 'all' || r.survey === f.survey));
}

const countBy = (rs: TrafficRecord[], get: (r: TrafficRecord) => string | undefined) => {
  const m = new Map<string, number>();
  for (const r of rs) { const k = get(r); if (k !== undefined) m.set(k, (m.get(k) ?? 0) + 1); }
  return m;
};

export function distribution(rs: TrafficRecord[], order: { key: string; label: string }[], get: (r: TrafficRecord) => string | undefined, k: number): DistItem[] {
  const m = countBy(rs, get);
  return suppressCounts(order.map((o) => ({ ...o, count: m.get(o.key) ?? 0 })), k);
}

export const methodDistribution = (rs: TrafficRecord[], k: number, lang: 'th' | 'en' = 'th') =>
  distribution(rs, METHODS.map((m) => ({ key: m.key, label: m[lang] })), (r) => r.method, k);

/** Arrival uses survey A/C `arrivalSlot` and Survey B morning records. */
export function slotDistribution(rs: TrafficRecord[], kind: 'arrival' | 'departure', s: Settings, lang: 'th' | 'en' = 'th') {
  const w = kind === 'arrival' ? s.morningWindow : s.afternoonWindow;
  const order = slotsWithEdges(w, s.intervalMin).map((x) => ({ key: x, label: slotLabel(x, s.intervalMin, lang) }));
  return distribution(rs, order, (r) => (kind === 'arrival' ? r.arrivalSlot : r.departureSlot), s.suppressionK);
}

export function peakSlot(dist: DistItem[]) {
  const inWindow = dist.filter((d) => d.key !== 'before' && d.key !== 'after' && !d.suppressed);
  const best = inWindow.reduce<DistItem | undefined>((a, d) => (!a || d.count > a.count ? d : a), undefined);
  return best && best.count > 0 ? best : undefined;
}

const meanOf = (rs: TrafficRecord[], f: (r: TrafficRecord) => number | undefined) => mean(rs.map(f).filter((x): x is number => x !== undefined));
export const avgMorningDelay = (rs: TrafficRecord[]) => meanOf(rs, (r) => timeMid(r.morningDelay));
export const avgAfternoonDelay = (rs: TrafficRecord[]) => meanOf(rs, (r) => timeMid(r.afternoonDelay));
export const avgPickupWait = (rs: TrafficRecord[]) => meanOf(rs, (r) => timeMid(r.pickupWait));
export const avgDropoffSec = (rs: TrafficRecord[]) => meanOf(rs, (r) => dropMid(r.dropoffDuration));
export const avgSeverity = (rs: TrafficRecord[]) => meanOf(rs, (r) => r.severity);
export const countWith = (rs: TrafficRecord[], f: (r: TrafficRecord) => unknown) => rs.filter((r) => f(r) !== undefined).length;

/** Mean students per vehicle among vehicle users: harmonic estimate = n / sum(1/occupancy). */
export function vehicleOccupancy(rs: TrafficRecord[]) {
  const v = rs.filter((r) => isVehicleMethod(r.method) && r.occupancy);
  if (!v.length) return undefined;
  return v.length / v.reduce((a, r) => a + 1 / (r.occupancy as number), 0);
}

export function occupancyDistribution(rs: TrafficRecord[], k: number): DistItem[] {
  const v = rs.filter((r) => isVehicleMethod(r.method) && r.occupancy);
  const order = [1, 2, 3, 4, 5].map((n) => ({ key: String(n), label: n === 5 ? '5+' : String(n) }));
  return distribution(v, order, (r) => String(r.occupancy), k);
}

export function severityDistribution(rs: TrafficRecord[], k: number) {
  const order = [1, 2, 3, 4, 5].map((n) => ({ key: String(n), label: String(n) }));
  return distribution(rs, order, (r) => (r.severity ? String(r.severity) : undefined), k);
}

/** Multi-select causes: share of respondents (who answered) naming each cause. */
export function causeDistribution(rs: TrafficRecord[], k: number, lang: 'th' | 'en' = 'th') {
  const answered = rs.filter((r) => r.causes !== undefined);
  return CAUSES.map((c) => {
    const n = answered.filter((r) => r.causes!.includes(c.key)).length;
    const hide = answered.length < k || (n > 0 && n < k);
    return { key: c.key, label: c[lang], count: hide ? 0 : n, pct: hide || !answered.length ? 0 : (n / answered.length) * 100, suppressed: hide } as DistItem;
  }).sort((a, b) => b.count - a.count);
}

export const flexibilityDistribution = (rs: TrafficRecord[], k: number, lang: 'th' | 'en' = 'th') =>
  distribution(rs, FLEX.map((f) => ({ key: f.key, label: f[lang] })), (r) => r.flexArrival, k);

export function flexibleShare(rs: TrafficRecord[]) {
  const a = rs.filter((r) => r.flexArrival);
  return a.length ? a.filter((r) => r.flexArrival !== 'no').length / a.length : undefined;
}
export function carpoolShare(rs: TrafficRecord[]) {
  const a = rs.filter((r) => r.carpool);
  return a.length ? a.filter((r) => r.carpool === 'yes' || r.carpool === 'maybe').length / a.length : undefined;
}

export function delayByMethod(rs: TrafficRecord[], k: number, lang: 'th' | 'en' = 'th') {
  return METHODS.map((m) => {
    const g = rs.filter((r) => r.method === m.key && r.morningDelay !== undefined);
    return { key: m.key, label: m[lang], n: g.length, morning: g.length >= k ? avgMorningDelay(g) : undefined, afternoon: g.length >= k ? avgAfternoonDelay(rs.filter((r) => r.method === m.key)) : undefined };
  }).filter((x) => x.n > 0);
}

export function acceptanceMeans(rs: TrafficRecord[], k: number, lang: 'th' | 'en' = 'th') {
  return SOLUTIONS.map((s) => {
    const v = rs.map((r) => r.acceptance?.[s.key]).filter((x): x is 1 | 2 | 3 | 4 | 5 => !!x);
    return { key: s.key, label: s[lang], n: v.length, mean: v.length >= k ? mean(v) : undefined, positive: v.length >= k ? v.filter((x) => x >= 4).length / v.length : undefined };
  });
}

export function areaSeverity(rs: TrafficRecord[], k: number) {
  const out: Record<string, { n: number; meanSeverity?: number }> = {};
  for (const r of rs) if (r.area) (out[r.area] ??= { n: 0 }).n++;
  for (const key of Object.keys(out)) {
    const g = rs.filter((r) => r.area === key);
    out[key].meanSeverity = out[key].n >= k ? avgSeverity(g) : undefined;
  }
  return out;
}

/** Estimated vehicles per 15-min interval (sample scale): each student in a vehicle with k students counts as 1/k vehicle. */
export function vehicleDemand(rs: TrafficRecord[], kind: 'arrival' | 'departure', s: Settings) {
  const w = kind === 'arrival' ? s.morningWindow : s.afternoonWindow;
  const slots = windowSlots(w, s.intervalMin);
  const students = new Map<string, number>(), vehicles = new Map<string, number>();
  for (const r of rs) {
    const slot = kind === 'arrival' ? r.arrivalSlot : r.departureSlot;
    if (!slot || !slots.includes(slot) || !isVehicleMethod(r.method) || !r.occupancy) continue;
    students.set(slot, (students.get(slot) ?? 0) + 1);
    vehicles.set(slot, (vehicles.get(slot) ?? 0) + 1 / r.occupancy);
  }
  return slots.map((slot) => ({ slot, respondents: students.get(slot) ?? 0, vehicles: vehicles.get(slot) ?? 0 }));
}

export const uniqueDates = (rs: TrafficRecord[]) => Array.from(new Set(rs.map((r) => r.date))).sort();
export const gradeBand = (g?: string) => (g ? (GRADES.slice(0, 3).includes(g as never) ? 'M1–M3' : 'M4–M6') : undefined);

export function overview(rs: TrafficRecord[], s: Settings, lang: 'th' | 'en' = 'th') {
  const arr = slotDistribution(rs, 'arrival', s, lang), dep = slotDistribution(rs, 'departure', s, lang);
  const k = s.suppressionK;
  const show = rs.length >= k;
  return {
    total: rs.length,
    byPhase: { A: rs.filter((r) => r.survey === 'A').length, B: rs.filter((r) => r.survey === 'B').length, C: rs.filter((r) => r.survey === 'C').length },
    avgMorningDelay: show ? avgMorningDelay(rs) : undefined,
    avgAfternoonDelay: show ? avgAfternoonDelay(rs) : undefined,
    avgPickupWait: show ? avgPickupWait(rs) : undefined,
    peakArrival: peakSlot(arr), peakDeparture: peakSlot(dep),
    methods: methodDistribution(rs, k, lang),
  };
}

export const distanceDistribution = (rs: TrafficRecord[], k: number, lang: 'th' | 'en' = 'th') =>
  distribution(rs, DISTANCES.map((d) => ({ key: d.key, label: d[lang] })), (r) => r.distance, k);
export const travelTimeDistribution = (rs: TrafficRecord[], k: number, lang: 'th' | 'en' = 'th') =>
  distribution(rs, TRAVEL_TIMES.map((d) => ({ key: d.key, label: d[lang] })), (r) => r.travelTime, k);
export const placeDistribution = (rs: TrafficRecord[], k: number, lang: 'th' | 'en' = 'th') =>
  distribution(rs.filter((r) => isVehicleMethod(r.method)), PLACES.filter((p) => p.key !== 'not_applicable').map((d) => ({ key: d.key, label: d[lang] })), (r) => r.dropoffPlace, k);

/** Which drop-off arrangements go with longer delays (vehicle users only; groups below k hidden). */
export function delayByPlace(rs: TrafficRecord[], k: number, lang: 'th' | 'en' = 'th') {
  return PLACES.filter((p) => p.key !== 'not_applicable').map((p) => {
    const g = rs.filter((r) => isVehicleMethod(r.method) && r.dropoffPlace === p.key && r.morningDelay !== undefined);
    return { key: p.key, label: p[lang], n: g.length, morning: g.length >= k ? avgMorningDelay(g) : undefined, dropoffSec: g.length >= k ? avgDropoffSec(g) : undefined };
  }).filter((x) => x.n > 0);
}
