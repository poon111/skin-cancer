import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { describe, expect, it } from 'vitest';
import { DEFAULT_SETTINGS } from '../../src/config/defaults';
import { surveyDefs } from '../../src/services/surveyDefs';

/** The in-app collector (TypeScript) and the Google Forms builder (config.gs) must describe the same questionnaire. */
describe('questionnaire definitions stay in sync (config.gs ↔ surveyDefs.ts)', () => {
  const ctx: Record<string, unknown> = {};
  vm.createContext(ctx);
  vm.runInContext(readFileSync(new URL('../../google-apps-script/config.gs', import.meta.url), 'utf8'), ctx);
  const gs = (ctx.formDefs_ as () => Record<string, { questions: { key: string; type: string; required: boolean; choices?: [string, string][] }[] }>)();
  const ts = surveyDefs(DEFAULT_SETTINGS);
  for (const k of ['A', 'B', 'C'] as const) {
    it(`survey ${k}: same keys, order, required flags and option values`, () => {
      expect(ts[k].questions.map((q) => q.key)).toEqual(gs[k].questions.map((q) => q.key));
      ts[k].questions.forEach((q, i) => {
        const g = gs[k].questions[i];
        expect(q.required, `${k}.${q.key} required`).toBe(g.required);
        if (g.choices && q.type !== 'consent') expect(q.options!.map((o) => o.value), `${k}.${q.key} options`).toEqual(g.choices.map((c) => c[0]));
      });
    });
  }
});
