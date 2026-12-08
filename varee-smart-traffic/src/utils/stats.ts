export const mean = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : undefined);
export const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0);
export const round = (x: number, d = 1) => Math.round(x * 10 ** d) / 10 ** d;
export const pctChange = (before: number, after: number) => (before === 0 ? undefined : ((after - before) / before) * 100);
export function variance(xs: number[]) {
  const m = mean(xs);
  if (m === undefined || xs.length < 2) return undefined;
  return sum(xs.map((x) => (x - m) ** 2)) / (xs.length - 1);
}
/** Welch 95% CI for difference of means (normal approximation; fine for n >= 30). */
export function diffCI(a: number[], b: number[]) {
  const ma = mean(a), mb = mean(b), va = variance(a), vb = variance(b);
  if (ma === undefined || mb === undefined || va === undefined || vb === undefined) return undefined;
  const se = Math.sqrt(va / a.length + vb / b.length);
  const d = mb - ma;
  return { diff: d, lo: d - 1.96 * se, hi: d + 1.96 * se };
}
export const fmt = (x: number | undefined | null, d = 1) => (x === undefined || x === null || Number.isNaN(x) ? '–' : x.toFixed(d));
