import type { TimeWindow } from '../types';

export const toMin = (hhmm: string) => {
  const [h, m] = hhmm.split(':').map(Number);
  return h * 60 + m;
};
export const fromMin = (min: number) =>
  `${String(Math.floor(min / 60)).padStart(2, '0')}:${String(min % 60).padStart(2, '0')}`;

/** In-window interval starts, e.g. 07:00–08:00 @15 => 07:00, 07:15, 07:30, 07:45 */
export function windowSlots(w: TimeWindow, step = 15): string[] {
  const out: string[] = [];
  for (let t = toMin(w.start); t + step <= toMin(w.end); t += step) out.push(fromMin(t));
  return out;
}
/** Slots incl. open-ended 'before' / 'after' options used in the questionnaires. */
export const slotsWithEdges = (w: TimeWindow, step = 15) => ['before', ...windowSlots(w, step), 'after'];

export const slotLabel = (s: string, step = 15, lang: 'th' | 'en' = 'th') => {
  if (s === 'before') return lang === 'th' ? 'ก่อนช่วงสังเกต' : 'Before window';
  if (s === 'after') return lang === 'th' ? 'หลังช่วงสังเกต' : 'After window';
  return `${s}–${fromMin(toMin(s) + step)}`;
};
