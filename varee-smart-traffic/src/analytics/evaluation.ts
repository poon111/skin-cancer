import type { Settings, TrafficRecord } from '../types';
import { avgAfternoonDelay, avgDropoffSec, avgMorningDelay, avgPickupWait, avgSeverity, vehicleDemand } from './aggregate';
import { dropMid, timeMid } from '../utils/buckets';
import { diffCI, mean, pctChange } from '../utils/stats';

export interface Metric {
  key: string; label: string; unit: string;
  before?: number; after?: number; changePct?: number;
  /** negative change is an improvement unless higherIsBetter */
  higherIsBetter?: boolean;
  targetPct?: number; targetMet?: boolean;
  ci?: { lo: number; hi: number };
  nBefore: number; nAfter: number; insufficient: boolean;
}

const nums = (rs: TrafficRecord[], f: (r: TrafficRecord) => number | undefined) => rs.map(f).filter((x): x is number => x !== undefined);

/** Peak vehicle demand index = vehicles in busiest 15-min interval per 100 vehicle-user respondents. */
export function peakDemandIndex(rs: TrafficRecord[], s: Settings) {
  const d = vehicleDemand(rs, 'arrival', s);
  const respondents = d.reduce((a, b) => a + b.respondents, 0);
  if (!respondents) return undefined;
  return (Math.max(...d.map((x) => x.vehicles)) / respondents) * 100;
}

export function evaluate(baseline: TrafficRecord[], post: TrafficRecord[], s: Settings, lang: 'th' | 'en' = 'th') {
  const L = (th: string, en: string) => (lang === 'th' ? th : en);
  const min = s.minSample;
  const hasPost = post.length > 0;
  const mk = (key: string, label: string, unit: string, f: (r: TrafficRecord) => number | undefined, target?: number, higher = false): Metric => {
    const a = nums(baseline, f), b = nums(post, f);
    const before = mean(a), after = mean(b);
    const insufficient = a.length < min || b.length < min;
    const ch = !insufficient && before !== undefined && after !== undefined ? pctChange(before, after) : undefined;
    const ci = !insufficient ? diffCI(a, b) : undefined;
    return {
      key, label, unit, before: insufficient ? undefined : before, after: insufficient ? undefined : after, changePct: ch, higherIsBetter: higher,
      targetPct: target, targetMet: ch === undefined || target === undefined ? undefined : higher ? ch >= target : ch <= -target,
      ci: ci ? { lo: ci.lo, hi: ci.hi } : undefined, nBefore: a.length, nAfter: b.length, insufficient,
    };
  };
  const metrics: Metric[] = [
    mk('morningDelay', L('ความล่าช้าช่วงเช้า (เฉลี่ย)', 'Average morning delay'), L('นาที', 'min'), (r) => timeMid(r.morningDelay), s.targets.delayPct),
    mk('afternoonDelay', L('ความล่าช้าช่วงบ่าย (เฉลี่ย)', 'Average afternoon delay'), L('นาที', 'min'), (r) => timeMid(r.afternoonDelay)),
    mk('pickupWait', L('เวลารอรับช่วงบ่าย', 'Afternoon pickup waiting'), L('นาที', 'min'), (r) => timeMid(r.pickupWait)),
    mk('dropoff', L('ระยะเวลารับ-ส่ง', 'Drop-off duration'), L('วินาที', 's'), (r) => dropMid(r.dropoffDuration), s.targets.dropoffPct),
    mk('severity', L('ระดับความรุนแรงของการจราจรติดขัด (1–5)', 'Congestion severity (1–5)'), '', (r) => r.severity),
  ];
  const pb = peakDemandIndex(baseline, s), pa = peakDemandIndex(post, s);
  const pch = pb !== undefined && pa !== undefined && baseline.length >= min && post.length >= min ? pctChange(pb, pa) : undefined;
  metrics.splice(3, 0, {
    key: 'peak', label: L('ความต้องการรถสูงสุด (ดัชนี ต่อ 100 ผู้ตอบ)', 'Peak vehicle demand (index per 100 respondents)'), unit: L('ดัชนี', 'index'),
    before: pb, after: pa, changePct: pch, targetPct: s.targets.peakPct, targetMet: pch === undefined ? undefined : pch <= -s.targets.peakPct,
    nBefore: baseline.length, nAfter: post.length, insufficient: pch === undefined,
  });
  const sat = post.map((r) => r.satisfaction).filter((x): x is 1 | 2 | 3 | 4 | 5 => !!x);
  const satisfaction = sat.length >= min ? (sat.filter((x) => x >= 4).length / sat.length) * 100 : undefined;
  const severeShare = (rs: TrafficRecord[]) => { const v = nums(rs, (r) => r.severity); return v.length ? (v.filter((x) => x >= 4).length / v.length) * 100 : undefined; };
  return {
    hasPost, metrics, satisfaction, satisfactionN: sat.length, satisfactionTargetMet: satisfaction === undefined ? undefined : satisfaction >= s.targets.satisfactionPct,
    severeShare: { before: severeShare(baseline), after: severeShare(post) },
    simulationOnly: !s.trialApproved || !hasPost,
    quick: { morningBefore: avgMorningDelay(baseline), morningAfter: avgMorningDelay(post), afternoonBefore: avgAfternoonDelay(baseline), afternoonAfter: avgAfternoonDelay(post), waitBefore: avgPickupWait(baseline), waitAfter: avgPickupWait(post), dropBefore: avgDropoffSec(baseline), dropAfter: avgDropoffSec(post), sevBefore: avgSeverity(baseline), sevAfter: avgSeverity(post) },
  };
}
