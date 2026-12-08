import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { describe, expect, it } from 'vitest';

/** Loads the Apps Script sources in a sandbox to check that sheet rows normalise into the app's record shape. */
function load() {
  const dir = new URL('../../google-apps-script/', import.meta.url);
  const code = ['config.gs', 'validation.gs', 'api.gs'].map((f) => readFileSync(new URL(f, dir), 'utf8')).join('\n');
  const ctx: Record<string, unknown> = { Utilities: { formatDate: (d: Date) => new Date(d).toISOString().slice(0, 10) } };
  vm.createContext(ctx);
  vm.runInContext(code, ctx);
  return ctx as Record<string, (...a: unknown[]) => any>;
}

describe('Apps Script normalisation', () => {
  it('maps Thai choice labels to record keys and validates', () => {
    const g = load();
    const defs = g.formDefs_();
    const qs = defs.A.questions as { key: string; title: string; choices?: [string, string][] }[];
    const label = (k: string, v: string) => qs.find((q) => q.key === k)!.choices!.find((c) => c[0] === v)![1];
    const head = ['Timestamp', ...qs.map((q) => q.title)];
    const row: unknown[] = [new Date('2026-01-12T07:20:00Z'), ...qs.map((q) => {
      switch (q.key) {
        case 'consent': return 'ยินยอม';
        case 'grade': return label('grade', 'M4'); case 'method': return label('method', 'parent_car');
        case 'arrival_slot': return label('arrival_slot', '07:30'); case 'departure_slot': return label('departure_slot', '17:00');
        case 'morning_delay': case 'afternoon_delay': case 'pickup_wait': return label(q.key, '6-10');
        case 'occupancy': return label('occupancy', '2'); case 'severity': return 4;
        case 'causes': return `${label('causes', 'many_vehicles')}, ${label('causes', 'double_parking')}`;
        case 'area': return label('area', 'area_gate'); case 'flex_arrival': return label('flex_arrival', '30'); case 'carpool': return label('carpool', 'maybe');
        default: return q.key.startsWith('acc_') ? 4 : '';
      }
    })];
    const rec = g.normalise_('A', row, head, qs, 2);
    expect(rec).toMatchObject({ id: 'A-2', survey: 'A', synthetic: false, grade: 'M4', method: 'parent_car', arrivalSlot: '07:30', occupancy: 2, severity: 4, causes: ['many_vehicles', 'double_parking'] });
    expect(JSON.stringify(rec)).not.toMatch(/T07:20/); // timestamps never leave the server
    expect(g.validateRecord_(rec, defs)).toEqual([]);
    expect(g.validateRecord_({ ...rec, severity: 9 }, defs)).toContain('severity out of range');
  });
  it('slot choices follow the configured windows', () => {
    const g = load();
    expect(g.slotChoices_({ start: '07:00', end: '08:00' }).map((c: string[]) => c[0])).toEqual(['before', '07:00', '07:15', '07:30', '07:45', 'after']);
  });
});
