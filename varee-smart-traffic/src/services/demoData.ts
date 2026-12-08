import type { DistanceKey, PlaceKey, TravelKey, DropBucket, Grade, Method, SolutionKey, TimeBucket, TrafficRecord, UnusualKey, CauseKey, FlexKey } from '../types';
import { GRADES, isVehicleMethod } from '../utils/buckets';
import { windowSlots } from '../utils/time';

/**
 * SYNTHETIC DEMONSTRATION DATA.
 * Generated with a fixed seed so the app can be shown before real survey responses exist.
 * Every record has `synthetic: true`. These numbers are NOT measurements of Varee Chiangmai School.
 */
function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const bucketTime = (m: number): TimeBucket => (m < 0.5 ? '0' : m <= 5 ? '1-5' : m <= 10 ? '6-10' : m <= 15 ? '11-15' : m <= 20 ? '16-20' : m <= 30 ? '21-30' : '30+');
const bucketDrop = (s: number): DropBucket => (s < 30 ? 'lt30' : s < 60 ? '30-60' : s < 120 ? '60-120' : s < 300 ? '120-300' : 'gt300');

export const DEMO_MORNING = { start: '07:00', end: '08:00' };
export const DEMO_AFTERNOON = { start: '16:30', end: '17:30' };

interface GenOpts { n: number; survey: 'A' | 'C'; seed: number; improve: number; dates: string[] }

function generate(o: GenOpts): TrafficRecord[] {
  const r = rng(o.seed);
  const pick = <T,>(items: [T, number][]): T => {
    const tot = items.reduce((a, [, w]) => a + w, 0);
    let x = r() * tot;
    for (const [v, w] of items) { x -= w; if (x <= 0) return v; }
    return items[items.length - 1][0];
  };
  const gauss = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  const am = windowSlots(DEMO_MORNING), pm = windowSlots(DEMO_AFTERNOON);
  const imp = o.improve; // 0 = baseline, 1 = strong improvement
  // baseline peak concentrated in the 3rd interval; improvement spreads it
  const amW = (peak: number): [string, number][] => [['before', 0.10 + 0.05 * imp], [am[0], 0.16 + 0.05 * imp], [am[1], 0.2 + 0.03 * imp], [am[2], peak], [am[3], 0.14 + 0.03 * imp], ['after', 0.04]];
  const pmW = (peak: number): [string, number][] => [['before', 0.06], [pm[0], 0.2], [pm[1], peak], [pm[2], 0.22], [pm[3], 0.14], ['after', 0.06 + 0.05 * imp]];
  const out: TrafficRecord[] = [];
  for (let i = 0; i < o.n; i++) {
    const method = pick<Method>([['parent_car', 28], ['parent_motorcycle', 22], ['motorcycle_self', 6], ['private_van', 8], ['songthaew', 6], ['taxi_app', 4], ['walk', 8], ['bicycle', 3], ['public_transit', 8], ['other', 7]]);
    const veh = isVehicleMethod(method);
    const arrivalSlot = pick(amW(0.3 - 0.12 * imp));
    const departureSlot = pick(pmW(0.32 - 0.1 * imp));
    const peakA = arrivalSlot === am[2] ? 1 : arrivalSlot === am[1] || arrivalSlot === am[3] ? 0.5 : 0;
    const peakD = departureSlot === pm[1] ? 1 : departureSlot === pm[0] || departureSlot === pm[2] ? 0.5 : 0;
    const scale = 1 - 0.28 * imp;
    const morningDelay = bucketTime(Math.max(0, (veh ? 5 : 2) * scale + 9 * peakA * scale + gauss() * 3));
    const afternoonDelay = bucketTime(Math.max(0, (veh ? 5 : 2) * scale + 8 * peakD * scale + gauss() * 3));
    const pickupWait = veh ? bucketTime(Math.max(0, (7 + 6 * peakD) * (1 - 0.3 * imp) + gauss() * 3)) : '0';
    let occupancy = 1;
    if (veh) {
      const occ = method === 'private_van' ? [[3, 25], [4, 35], [5, 40]] : method === 'songthaew' ? [[3, 30], [4, 30], [5, 40]] : method === 'parent_motorcycle' ? [[1, 70 - 20 * imp], [2, 30 + 20 * imp]] : [[1, 48 - 20 * imp], [2, 34 + 10 * imp], [3, 14 + 6 * imp], [4, 4 + 4 * imp]];
      occupancy = pick(occ.map(([v, w]) => [v, w] as [number, number]));
    }
    const dropSec = veh ? Math.max(8, (65 + 22 * peakA) * (1 - 0.25 * imp) + gauss() * 20) : undefined;
    const sevBase = 2.2 + 1.5 * peakA - 0.5 * imp + gauss() * 0.7;
    const severity = Math.min(5, Math.max(1, Math.round(sevBase))) as 1 | 2 | 3 | 4 | 5;
    const causes: CauseKey[] = [];
    const cp: [CauseKey, number][] = [['many_vehicles', 0.7], ['double_parking', 0.45], ['slow_dropoff', 0.4], ['narrow_road', 0.3], ['pickup_crowd', 0.35], ['junction_signal', 0.25], ['weather', 0.12], ['events_roadworks', 0.06]];
    for (const [c, p] of cp) if (r() < p) causes.push(c);
    const flexArrival = pick<FlexKey>([['no', 40], ['15', 28], ['30', 22], ['45', 10]]);
    const lk = (b: number) => Math.min(5, Math.max(1, Math.round(b + gauss() * 0.9))) as 1 | 2 | 3 | 4 | 5;
    const acceptance: Partial<Record<SolutionKey, 1 | 2 | 3 | 4 | 5>> = {
      stagger_arrival: lk(3.0), shared_ride: lk(2.6), separate_zones: lk(3.9), pickup_coordination: lk(3.7), stagger_dismissal: lk(3.1),
    };
    const distance = pick<DistanceKey>(method === 'walk' ? [['lt1', 80], ['1-3', 20]] : method === 'bicycle' ? [['lt1', 50], ['1-3', 50]] : [['lt1', 8], ['1-3', 30], ['3-5', 30], ['5-10', 22], ['gt10', 10]]);
    const dIdx = ['lt1', '1-3', '3-5', '5-10', 'gt10'].indexOf(distance);
    const travelTime = (['lt10', '10-20', '20-30', '30-45', 'gt45'] as TravelKey[])[Math.min(4, Math.max(0, Math.round(dIdx * 0.8 + peakA * 0.8 + gauss() * 0.5)))];
    const pmMethod = r() < 0.85 ? method : pick<Method>([['parent_car', 30], ['parent_motorcycle', 25], ['public_transit', 20], ['walk', 15], ['other', 10]]);
    const dropoffPlace = veh ? pick<PlaceKey>([['at_gate', 52], ['inside_school', 22], ['side_street', 16], ['far_walk', 10]]) : 'not_applicable';
    const rec: TrafficRecord = {
      pmMethod, distance, travelTime, dropoffPlace,
      id: `${o.survey}-DEMO-${String(i + 1).padStart(4, '0')}`, survey: o.survey, synthetic: true, date: o.dates[i % o.dates.length],
      grade: GRADES[Math.floor(r() * 6)] as Grade, method, arrivalSlot, departureSlot, morningDelay, afternoonDelay, pickupWait,
      occupancy: veh ? occupancy : undefined, dropoffDuration: dropSec ? bucketDrop(dropSec) : undefined, severity, causes,
      area: pick([['area_front_road', 38], ['area_gate', 28], ['area_dropoff', 22], ['area_junction', 8], ['area_unsure', 4]]),
      flexArrival, carpool: pick([['yes', 22], ['maybe', 40], ['no', 38]]), acceptance,
    };
    if (o.survey === 'C') {
      rec.satisfaction = Math.min(5, Math.max(1, Math.round(3.9 + gauss() * 0.8))) as 1 | 2 | 3 | 4 | 5;
      rec.solutionTried = 'DEMO scenario (synthetic)';
      rec.flexArrival = undefined; rec.carpool = undefined; rec.acceptance = undefined;
    }
    out.push(rec);
  }
  return out;
}

function generateDaily(seed: number, dates: string[]): TrafficRecord[] {
  const r = rng(seed);
  const am = windowSlots(DEMO_MORNING), pm = windowSlots(DEMO_AFTERNOON);
  const out: TrafficRecord[] = [];
  let k = 0;
  dates.forEach((date, di) => {
    (['morning', 'afternoon'] as const).forEach((session) => {
      for (let j = 0; j < 14; j++) {
        const slots = session === 'morning' ? am : pm;
        const si = Math.min(slots.length - 1, Math.floor(r() * r() * 2 * slots.length * 0.9 + (session === 'morning' ? 1 : 0.6)));
        const slot = slots[Math.min(si, slots.length - 1)];
        const method: Method = r() < 0.55 ? 'parent_car' : r() < 0.6 ? 'parent_motorcycle' : r() < 0.5 ? 'private_van' : 'walk';
        const rainy = di === 2; // one synthetic rainy day to illustrate unusual conditions
        const peak = si === 2 || si === 1 ? 1 : 0.4;
        const delay = Math.max(0, 4 + 7 * peak + (rainy ? 4 : 0) + (r() - 0.5) * 6);
        const unusual: UnusualKey[] = [rainy ? 'rain' : 'none'];
        out.push({
          id: `B-DEMO-${String(++k).padStart(4, '0')}`, survey: 'B', synthetic: true, date, session, method,
          grade: GRADES[Math.floor(r() * 6)] as Grade,
          arrivalSlot: session === 'morning' ? slot : undefined, departureSlot: session === 'afternoon' ? slot : undefined,
          morningDelay: session === 'morning' ? bucketTime(delay) : undefined, afternoonDelay: session === 'afternoon' ? bucketTime(delay) : undefined,
          pickupWait: session === 'afternoon' ? bucketTime(Math.max(0, delay - 1)) : undefined, unusual,
        });
      }
    });
  });
  return out;
}

export const DEMO_DATES_BASELINE = ['2026-01-12', '2026-01-13', '2026-01-14', '2026-01-15', '2026-01-16'];
export const DEMO_DATES_POST = ['2026-02-02', '2026-02-03', '2026-02-04', '2026-02-05', '2026-02-06'];

let cache: TrafficRecord[] | null = null;
export function demoRecords(): TrafficRecord[] {
  if (!cache) {
    cache = [
      ...generate({ n: 240, survey: 'A', seed: 20260112, improve: 0, dates: DEMO_DATES_BASELINE }),
      ...generateDaily(20260113, DEMO_DATES_BASELINE),
      ...generate({ n: 140, survey: 'C', seed: 20260202, improve: 1, dates: DEMO_DATES_POST }),
    ];
  }
  return cache;
}
