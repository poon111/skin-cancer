import type { TrafficRecord, SolutionKey } from '../types';
import { SOLUTIONS } from './buckets';

export const CSV_COLUMNS = [
  'id', 'survey', 'synthetic', 'date', 'grade', 'method', 'pm_method', 'distance', 'travel_time', 'dropoff_place', 'session', 'arrival_slot', 'departure_slot',
  'morning_delay', 'afternoon_delay', 'pickup_wait', 'occupancy', 'dropoff_duration', 'severity',
  'causes', 'area', 'flex_arrival', 'carpool',
  ...SOLUTIONS.map((s) => `acc_${s.key}`),
  'unusual', 'satisfaction', 'solution_tried',
];

export function recordToRow(r: TrafficRecord): Record<string, unknown> {
  const row: Record<string, unknown> = {
    id: r.id, survey: r.survey, synthetic: r.synthetic ? 'TRUE' : 'FALSE', date: r.date, grade: r.grade, method: r.method, pm_method: r.pmMethod, distance: r.distance, travel_time: r.travelTime, dropoff_place: r.dropoffPlace,
    session: r.session, arrival_slot: r.arrivalSlot, departure_slot: r.departureSlot, morning_delay: r.morningDelay,
    afternoon_delay: r.afternoonDelay, pickup_wait: r.pickupWait, occupancy: r.occupancy, dropoff_duration: r.dropoffDuration,
    severity: r.severity, causes: r.causes?.join('|'), area: r.area, flex_arrival: r.flexArrival, carpool: r.carpool,
    unusual: r.unusual?.join('|'), satisfaction: r.satisfaction, solution_tried: r.solutionTried,
  };
  for (const s of SOLUTIONS) row[`acc_${s.key}`] = r.acceptance?.[s.key];
  return row;
}

const num = (s?: string) => (s === undefined || s === '' ? undefined : Number(s));
const str = (s?: string) => (s === undefined || s === '' ? undefined : s);

export function rowToRecord(row: Record<string, string>): TrafficRecord {
  const acceptance: Partial<Record<SolutionKey, 1 | 2 | 3 | 4 | 5>> = {};
  for (const s of SOLUTIONS) {
    const v = num(row[`acc_${s.key}`]);
    if (v) acceptance[s.key] = v as 1 | 2 | 3 | 4 | 5;
  }
  return {
    id: row.id, survey: row.survey as TrafficRecord['survey'], synthetic: row.synthetic === 'TRUE', date: row.date,
    grade: str(row.grade) as TrafficRecord['grade'], method: str(row.method) as TrafficRecord['method'],
    pmMethod: str(row.pm_method) as TrafficRecord['pmMethod'], distance: str(row.distance) as TrafficRecord['distance'], travelTime: str(row.travel_time) as TrafficRecord['travelTime'], dropoffPlace: str(row.dropoff_place) as TrafficRecord['dropoffPlace'],
    session: str(row.session) as TrafficRecord['session'], arrivalSlot: str(row.arrival_slot), departureSlot: str(row.departure_slot),
    morningDelay: str(row.morning_delay) as TrafficRecord['morningDelay'], afternoonDelay: str(row.afternoon_delay) as TrafficRecord['afternoonDelay'],
    pickupWait: str(row.pickup_wait) as TrafficRecord['pickupWait'], occupancy: num(row.occupancy),
    dropoffDuration: str(row.dropoff_duration) as TrafficRecord['dropoffDuration'], severity: num(row.severity) as TrafficRecord['severity'],
    causes: row.causes ? (row.causes.split('|') as TrafficRecord['causes']) : undefined, area: str(row.area),
    flexArrival: str(row.flex_arrival) as TrafficRecord['flexArrival'], carpool: str(row.carpool) as TrafficRecord['carpool'],
    acceptance: Object.keys(acceptance).length ? acceptance : undefined,
    unusual: row.unusual ? (row.unusual.split('|') as TrafficRecord['unusual']) : undefined,
    satisfaction: num(row.satisfaction) as TrafficRecord['satisfaction'], solutionTried: str(row.solution_tried),
  };
}
