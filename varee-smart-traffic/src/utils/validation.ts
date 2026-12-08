import type { Settings, TrafficRecord } from '../types';
import { DISTANCES, GRADES, METHODS, PLACES, TIME_BUCKETS, TRAVEL_TIMES } from './buckets';
import { slotsWithEdges } from './time';

export interface Issue { id: string; level: 'error' | 'warning'; message: string }

/** Data-quality checks for de-identified records. Flags problems, never edits data. */
export function validateRecords(rs: TrafficRecord[], s: Settings): { issues: Issue[]; ok: number; synthetic: number } {
  const issues: Issue[] = [];
  const methods = METHODS.map((m) => m.key as string);
  const buckets = TIME_BUCKETS.map((b) => b.key as string);
  const am = slotsWithEdges(s.morningWindow, s.intervalMin), pm = slotsWithEdges(s.afternoonWindow, s.intervalMin);
  const seen = new Set<string>();
  const ids = new Set<string>();
  const bad = new Set<string>();
  const add = (r: TrafficRecord, level: Issue['level'], message: string) => { issues.push({ id: r.id, level, message }); if (level === 'error') bad.add(r.id); };
  for (const r of rs) {
    if (ids.has(r.id)) add(r, 'error', 'Duplicate record id'); ids.add(r.id);
    if (!/^\d{4}-\d{2}-\d{2}$/.test(r.date)) add(r, 'error', 'Invalid date');
    else {
      const dow = new Date(r.date + 'T00:00:00').getDay();
      if ((dow === 0 || dow === 6) && !r.unusual?.some((u) => u !== 'none')) add(r, 'warning', 'Weekend date without an "unusual conditions" note');
      const { start, end } = s.collectionDates;
      if (start && end && (r.date < start || r.date > end)) add(r, 'warning', 'Date outside the configured collection period');
    }
    if (r.grade && !GRADES.includes(r.grade)) add(r, 'error', 'Unknown grade');
    if (r.method && !methods.includes(r.method)) add(r, 'error', 'Unknown transportation method');
    if (r.pmMethod && !methods.includes(r.pmMethod)) add(r, 'error', 'Unknown afternoon method');
    if (r.distance && !DISTANCES.some((x) => x.key === r.distance)) add(r, 'error', 'Unknown distance range');
    if (r.travelTime && !TRAVEL_TIMES.some((x) => x.key === r.travelTime)) add(r, 'error', 'Unknown travel-time range');
    if (r.dropoffPlace && !PLACES.some((x) => x.key === r.dropoffPlace)) add(r, 'error', 'Unknown drop-off place');
    for (const f of [r.morningDelay, r.afternoonDelay, r.pickupWait]) if (f && !buckets.includes(f)) add(r, 'error', 'Invalid time range value');
    if (r.arrivalSlot && !am.includes(r.arrivalSlot)) add(r, 'error', 'Arrival slot not in morning window options');
    if (r.departureSlot && !pm.includes(r.departureSlot)) add(r, 'error', 'Departure slot not in afternoon window options');
    if (r.occupancy !== undefined && (r.occupancy < 1 || r.occupancy > 5)) add(r, 'error', 'Occupancy out of range 1–5');
    if (r.severity !== undefined && (r.severity < 1 || r.severity > 5)) add(r, 'error', 'Severity out of range 1–5');
    if (r.survey === 'A' && (!r.grade || !r.method || r.severity === undefined)) add(r, 'warning', 'Survey A missing grade, method or severity');
    if (r.survey === 'B' && (!r.session || !r.method)) add(r, 'error', 'Survey B missing session or method');
    if (r.survey === 'C' && r.satisfaction === undefined) add(r, 'warning', 'Survey C missing satisfaction');
    if (r.method === 'walk' && (r.occupancy ?? 1) > 1) add(r, 'warning', 'Walking with occupancy > 1');
    if (r.survey === 'A') {
      const fp = JSON.stringify({ ...r, id: '', date: '' });
      if (seen.has(fp)) add(r, 'warning', 'Possible duplicate response (identical answers)'); seen.add(fp);
    }
  }
  return { issues, ok: rs.length - bad.size, synthetic: rs.filter((r) => r.synthetic).length };
}
