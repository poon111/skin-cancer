import type { DistItem } from '../types';

/**
 * Small-cell suppression: any group with fewer than k members is hidden to reduce
 * the risk of identifying individual students. If the total is below k, everything is hidden.
 */
export function suppressCounts(
  entries: { key: string; label: string; count: number }[],
  k: number,
): DistItem[] {
  const total = entries.reduce((a, e) => a + e.count, 0);
  const all = total < k;
  return entries.map((e) => {
    const hide = all || (e.count > 0 && e.count < k);
    return { key: e.key, label: e.label, count: hide ? 0 : e.count, pct: hide || total === 0 ? 0 : (e.count / total) * 100, suppressed: hide };
  });
}
export const canShowGroup = (n: number, k: number) => n >= k;
