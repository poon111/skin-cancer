import { describe, expect, it } from 'vitest';
import { DEFAULT_SETTINGS } from '../../src/config/defaults';
import { demoRecords } from '../../src/services/demoData';
import { avgMorningDelay, filterRecords, defaultFilters, slotDistribution, vehicleDemand, vehicleOccupancy } from '../../src/analytics/aggregate';
import { suppressCounts } from '../../src/utils/privacy';
import { parseCSV, toCSV } from '../../src/utils/csv';
import { CSV_COLUMNS, recordToRow, rowToRecord } from '../../src/utils/records';
import { applyScenario, calibrationFactor, capacityPerInterval, runQueue, simulate, waterFill } from '../../src/simulation/model';
import { generateRecommendations } from '../../src/recommendations/engine';
import { evaluate } from '../../src/analytics/evaluation';
import { validateRecords } from '../../src/utils/validation';
import { windowSlots } from '../../src/utils/time';
import { delayByPlace, distanceDistribution, placeDistribution } from '../../src/analytics/aggregate';
import type { TrafficRecord } from '../../src/types';

const S = DEFAULT_SETTINGS;
const all = demoRecords();

describe('time & privacy', () => {
  it('builds 15-minute slots from observation windows', () => {
    expect(windowSlots(S.morningWindow)).toEqual(['07:00', '07:15', '07:30', '07:45']);
    expect(windowSlots(S.afternoonWindow)).toEqual(['16:30', '16:45', '17:00', '17:15']);
  });
  it('suppresses small cells and tiny totals', () => {
    const r = suppressCounts([{ key: 'a', label: 'a', count: 3 }, { key: 'b', label: 'b', count: 20 }], 5);
    expect(r[0].suppressed).toBe(true); expect(r[1].suppressed).toBe(false);
    expect(suppressCounts([{ key: 'a', label: 'a', count: 2 }, { key: 'b', label: 'b', count: 2 }], 5).every((x) => x.suppressed)).toBe(true);
  });
});

describe('demo data', () => {
  it('is entirely labelled synthetic', () => { expect(all.every((r) => r.synthetic)).toBe(true); expect(all.length).toBeGreaterThan(300); });
  it('round-trips through CSV', () => {
    const rows = parseCSV(toCSV(all.map(recordToRow), CSV_COLUMNS)).map(rowToRecord);
    expect(rows.length).toBe(all.length);
    expect(rows[5]).toEqual(JSON.parse(JSON.stringify(all[5])));
  });
  it('passes validation without errors', () => {
    expect(validateRecords(all, S).issues.filter((i) => i.level === 'error')).toEqual([]);
  });
});

describe('analytics', () => {
  const a = all.filter((r) => r.survey === 'A');
  it('filters', () => { expect(filterRecords(all, { ...defaultFilters, survey: 'A' }).length).toBe(a.length); });
  it('arrival distribution sums to responses with a slot', () => {
    const d = slotDistribution(a, 'arrival', S);
    expect(d.reduce((x, y) => x + y.count, 0)).toBe(a.length);
  });
  it('does not equate students with vehicles', () => {
    const d = vehicleDemand(a, 'arrival', S);
    const stu = d.reduce((x, y) => x + y.respondents, 0), veh = d.reduce((x, y) => x + y.vehicles, 0);
    expect(veh).toBeLessThan(stu);
    expect(vehicleOccupancy(a)).toBeGreaterThan(1);
  });
  it('averages delay from range midpoints', () => {
    const rs = [{ morningDelay: '6-10' }, { morningDelay: '16-20' }] as TrafficRecord[];
    expect(avgMorningDelay(rs)).toBe(13);
  });
});

describe('simulation', () => {
  it('queue follows max(0, prev + in - served)', () => {
    const r = runQueue([10, 10, 0, 0], ['a', 'b', 'c', 'd'], 6, 15);
    expect(r.rows.map((x) => Math.round(x.queueEnd))).toEqual([4, 8, 2, 0]);
  });
  it('capacity = positions * interval seconds / service seconds', () => { expect(capacityPerInterval(2, 60, 15)).toBe(30); });
  it('water filling conserves vehicles and respects allowed intervals', () => {
    const out = waterFill([10, 2, 2, 2], [true, true, true, false], 6);
    expect(out[3]).toBe(2); expect(out.reduce((x, y) => x + y, 0)).toBeCloseTo(22, 3);
  });
  it('voluntary redistribution lowers peak but conserves total', () => {
    const base = { slots: ['a', 'b', 'c', 'd'], baseVehicles: [10, 30, 50, 10], baseOccupancy: 1.5, servicePositions: 1, baseServiceSec: 60, intervalMin: 15 };
    const sc = { name: 'x', participationPct: 100, shiftWillingPct: 50, scenarioOccupancy: 1.5, serviceSec: 60, allowedIntervals: [true, true, true, true] };
    const d = applyScenario(base, sc);
    expect(Math.max(...d)).toBeLessThan(50);
    expect(d.reduce((x, y) => x + y, 0)).toBeCloseTo(100, 3);
    expect(simulate(base, sc).peakQueue).toBeLessThanOrEqual(simulate(base).peakQueue);
  });
  it('higher occupancy reduces vehicles', () => {
    const base = { slots: ['a', 'b'], baseVehicles: [20, 20], baseOccupancy: 1.5, servicePositions: 1, baseServiceSec: 60, intervalMin: 15 };
    const d = applyScenario(base, { name: 'o', participationPct: 50, shiftWillingPct: 0, scenarioOccupancy: 3, serviceSec: 60, allowedIntervals: [true, true] });
    expect(d[0]).toBeCloseTo(15, 3);
  });
  it('calibrates against observed counts', () => {
    expect(calibrationFactor([{ slot: 'a', count: 30 }, { slot: 'b', count: 30 }], ['a', 'b'], [20, 20])?.factor).toBeCloseTo(1.5);
    expect(calibrationFactor([{ slot: 'a', count: 30 }], ['a', 'b'], [20, 20])).toBeUndefined();
  });
});

describe('recommendations', () => {
  it('refuses to recommend with insufficient data', () => {
    const r = generateRecommendations(all.filter((x) => x.survey === 'A').slice(0, 10), S);
    expect(r.sufficient).toBe(false); expect(r.recs).toEqual([]);
  });
  it('produces ranked, fully-specified recommendations for the demo baseline', () => {
    const r = generateRecommendations(all, S);
    expect(r.sufficient).toBe(true); expect(r.recs.length).toBeGreaterThan(0);
    for (const x of r.recs) { expect(x.evidence.length).toBeGreaterThan(0); expect(x.limitations.length).toBeGreaterThan(0); expect(x.approval).toBeTruthy(); }
    const sc = r.recs.map((x) => x.score); expect([...sc].sort((a, b) => b - a)).toEqual(sc);
  });
  it('does not recommend mandatory schedule changes when students cannot adjust', () => {
    const rigid = all.filter((x) => x.survey === 'A').map((x) => ({ ...x, flexArrival: 'no' as const }));
    const r = generateRecommendations(rigid, S);
    expect(r.recs.find((x) => x.id === 'stagger-arrival')).toBeUndefined();
    expect(r.notes.join(' ')).toMatch(/ไม่แนะนำให้บังคับ/);
  });
});

describe('evaluation', () => {
  it('computes percentage changes and target status from data', () => {
    const e = evaluate(all.filter((r) => r.survey === 'A'), all.filter((r) => r.survey === 'C'), S);
    const m = e.metrics.find((x) => x.key === 'morningDelay')!;
    expect(m.changePct).toBeLessThan(0);
    expect(typeof m.targetMet).toBe('boolean');
    expect(e.satisfaction).toBeGreaterThan(0);
  });
  it('reports no change without post data', () => {
    const e = evaluate(all.filter((r) => r.survey === 'A'), [], S);
    expect(e.hasPost).toBe(false); expect(e.metrics.every((m) => m.changePct === undefined)).toBe(true);
  });
});

describe('new questionnaire fields', () => {
  const a = all.filter((r) => r.survey === 'A');
  it('demo baseline includes distance, travel time, afternoon method and drop-off place', () => {
    expect(a.every((r) => r.distance && r.travelTime && r.pmMethod && r.dropoffPlace)).toBe(true);
    expect(distanceDistribution(a, 5).reduce((x, y) => x + y.count, 0)).toBe(a.length);
  });
  it('drop-off arrangement analysis only covers vehicle users and hides small groups', () => {
    const p = placeDistribution(a, 5);
    expect(p.find((x) => x.key === ('not_applicable' as string))).toBeUndefined();
    for (const x of delayByPlace(a, 5)) expect(x.n === 0 || x.morning === undefined || x.n >= 5).toBe(true);
  });
});
