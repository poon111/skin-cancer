import { useMemo, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Cell, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { ChartCard, COLORS, Page } from '../components/ui';
import { FilterBar } from '../components/FilterBar';
import { Gate } from '../components/Gate';
import {
  acceptanceMeans, causeDistribution, defaultFilters, delayByMethod, delayByPlace, distanceDistribution, placeDistribution, travelTimeDistribution, filterRecords, flexibilityDistribution, gradeBand,
  occupancyDistribution, severityDistribution, slotDistribution, uniqueDates,
} from '../analytics/aggregate';
import { useData } from '../services/DataContext';
import { useSettings } from '../services/settingsStore';
import { useT } from '../services/i18n';
import type { DistItem, TrafficRecord } from '../types';
import { MeasuredBadge } from '../components/Banners';

type Cmp = 'none' | 'grade' | 'phase' | 'period';

export default function Analytics() {
  const { t, lang } = useT();
  const s = useSettings();
  const { records } = useData();
  const [f, setF] = useState(defaultFilters);
  const [cmp, setCmp] = useState<Cmp>('none');
  const base = useMemo(() => filterRecords(records, f), [records, f]);
  const k = s.suppressionK;

  const groups: { name: string; rs: TrafficRecord[]; color: string }[] = useMemo(() => {
    if (cmp === 'grade') return [{ name: 'M1–M3', rs: base.filter((r) => gradeBand(r.grade) === 'M1–M3'), color: COLORS.primary }, { name: 'M4–M6', rs: base.filter((r) => gradeBand(r.grade) === 'M4–M6'), color: COLORS.secondary }];
    if (cmp === 'phase') return [{ name: t('ก่อนทดลอง (A)', 'Baseline (A)'), rs: base.filter((r) => r.survey === 'A'), color: COLORS.primary }, { name: t('หลังทดลอง (C)', 'Post-trial (C)'), rs: base.filter((r) => r.survey === 'C'), color: COLORS.ok }];
    if (cmp === 'period') {
      const ds = uniqueDates(base), mid = Math.ceil(ds.length / 2);
      return [{ name: t('ช่วงแรก', 'Earlier dates'), rs: base.filter((r) => ds.slice(0, mid).includes(r.date)), color: COLORS.primary }, { name: t('ช่วงหลัง', 'Later dates'), rs: base.filter((r) => ds.slice(mid).includes(r.date)), color: COLORS.secondary }];
    }
    return [{ name: t('ทั้งหมด', 'All'), rs: base, color: COLORS.primary }];
  }, [base, cmp, t]);

  /** merge several distributions (one per group) into recharts rows */
  const merge = (fn: (rs: TrafficRecord[]) => DistItem[], key: 'count' | 'pct' = 'pct') => {
    const ds = groups.map((g) => fn(g.rs));
    return ds[0].map((row, i) => ({ label: row.label, ...Object.fromEntries(groups.map((g, gi) => [g.name, ds[gi][i].suppressed ? 0 : Math.round(ds[gi][i][key] * 10) / 10])) }));
  };
  const supCount = (fn: (rs: TrafficRecord[]) => DistItem[]) => groups.reduce((a, g) => a + fn(g.rs).filter((d) => d.suppressed).length, 0);

  const arrFn = (rs: TrafficRecord[]) => slotDistribution(rs, 'arrival', s, lang);
  const depFn = (rs: TrafficRecord[]) => slotDistribution(rs, 'departure', s, lang);
  const sevFn = (rs: TrafficRecord[]) => severityDistribution(rs, k);
  const occFn = (rs: TrafficRecord[]) => occupancyDistribution(rs, k);
  const distFn = (rs: TrafficRecord[]) => distanceDistribution(rs, k, lang);
  const ttFn = (rs: TrafficRecord[]) => travelTimeDistribution(rs, k, lang);
  const placeFn = (rs: TrafficRecord[]) => placeDistribution(rs, k, lang);
  const flexFn = (rs: TrafficRecord[]) => flexibilityDistribution(rs, k, lang);
  const causeFn = (rs: TrafficRecord[]) => causeDistribution(rs, k, lang);

  const multiBar = (data: Record<string, unknown>[], unit = '%', layout: 'horizontal' | 'vertical' = 'horizontal', h = 'h-64') => (
    <div className={h}>
      <ResponsiveContainer>
        <BarChart data={data} layout={layout} margin={layout === 'vertical' ? { left: 30 } : undefined}>
          <CartesianGrid strokeDasharray="3 3" />
          {layout === 'vertical' ? (<><XAxis type="number" unit={unit} /><YAxis type="category" dataKey="label" width={190} tick={{ fontSize: 11 }} /></>) : (<><XAxis dataKey="label" tick={{ fontSize: 11 }} interval={0} angle={data.length > 6 ? -20 : 0} height={data.length > 6 ? 55 : 30} /><YAxis unit={unit} /></>)}
          <Tooltip />{groups.length > 1 && <Legend />}
          {groups.map((g) => <Bar key={g.name} dataKey={g.name} fill={g.color} />)}
        </BarChart>
      </ResponsiveContainer>
    </div>
  );

  const delayData = useMemo(() => {
    const per = groups.map((g) => delayByMethod(g.rs, k, lang));
    const keys = Array.from(new Set(per.flatMap((p) => p.map((x) => x.key))));
    return keys.map((key) => {
      const row: Record<string, unknown> = { label: per.flatMap((p) => p).find((x) => x.key === key)!.label };
      groups.forEach((g, i) => { const x = per[i].find((y) => y.key === key); row[g.name] = x?.morning !== undefined ? Math.round(x.morning * 10) / 10 : 0; });
      return row;
    });
  }, [groups, k, lang]);
  const placeDelayData = useMemo(() => {
    const per = groups.map((g) => delayByPlace(g.rs, k, lang));
    const keys = Array.from(new Set(per.flatMap((p) => p.map((x) => x.key))));
    return keys.map((key) => {
      const row: Record<string, unknown> = { label: per.flatMap((p) => p).find((x) => x.key === key)!.label };
      groups.forEach((g, i) => { const x = per[i].find((y) => y.key === key); row[g.name] = x?.morning !== undefined ? Math.round(x.morning * 10) / 10 : 0; });
      return row;
    });
  }, [groups, k, lang]);
  const accData = useMemo(() => acceptanceMeans(base, k, lang).filter((a) => a.positive !== undefined).map((a) => ({ label: a.label, pct: Math.round((a.positive as number) * 100) })), [base, k, lang]);

  return (
    <Page title={t('วิเคราะห์เชิงลึก', 'Detailed Analytics')} subtitle={t('เปรียบเทียบกลุ่มได้ โดยซ่อนกลุ่มที่มีผู้ตอบน้อยกว่าเกณฑ์เพื่อความเป็นส่วนตัว', 'Compare groups; groups below the privacy threshold are hidden.')}>
      <Gate>
        <FilterBar value={f} onChange={setF} dates={uniqueDates(records)} onReset={() => setF(defaultFilters)} />
        <div className="card flex flex-wrap items-center gap-3">
          <label className="label mb-0" htmlFor="cmp">{t('เปรียบเทียบ', 'Compare')}</label>
          <select id="cmp" className="input max-w-xs" value={cmp} onChange={(e) => setCmp(e.target.value as Cmp)}>
            <option value="none">{t('ไม่เปรียบเทียบ', 'No comparison')}</option>
            <option value="grade">{t('ม.ต้น vs ม.ปลาย', 'Lower vs upper secondary')}</option>
            <option value="phase">{t('ก่อน vs หลังทดลอง', 'Baseline vs post-trial')}</option>
            <option value="period">{t('ช่วงวันที่แรก vs หลัง', 'Earlier vs later dates')}</option>
          </select>
          <MeasuredBadge />
          <span className="text-xs text-slate-500">{groups.map((g) => `${g.name}: n=${g.rs.length}`).join(' · ')}</span>
        </div>
        {groups.some((g) => g.rs.length < k) ? (
          <div className="card text-sm text-slate-600">{t('บางกลุ่มมีผู้ตอบน้อยกว่าเกณฑ์ความเป็นส่วนตัว โปรดเลือกตัวกรองที่กว้างขึ้น', 'A group has fewer respondents than the privacy threshold. Please broaden the filters.')}</div>
        ) : (
          <div className="grid gap-4 lg:grid-cols-2" data-testid="analytics-grid">
            <ChartCard title={t('การกระจายเวลามาถึง (% ในแต่ละช่วง 15 นาที)', 'Arrival-time distribution (% per 15-min interval)')} suppressed={supCount(arrFn)}>{multiBar(merge(arrFn))}</ChartCard>
            <ChartCard title={t('การกระจายเวลาออกจากโรงเรียน', 'Departure-time distribution')} suppressed={supCount(depFn)}>{multiBar(merge(depFn))}</ChartCard>
            <ChartCard title={t('ความล่าช้าเฉลี่ยช่วงเช้าตามวิธีเดินทาง (นาที)', 'Average morning delay by method (min)')} note={t('ค่าเฉลี่ยคำนวณจากจุดกึ่งกลางของช่วงเวลาที่ตอบ', 'Means use midpoints of the reported ranges.')}>{multiBar(delayData, '', 'vertical', 'h-80')}</ChartCard>
            <ChartCard title={t('ระดับความรุนแรงของการจราจรติดขัด (1–5, %)', 'Congestion severity (1–5, %)')} suppressed={supCount(sevFn)}>
              <div className="h-64"><ResponsiveContainer><BarChart data={merge(sevFn)}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="label" /><YAxis unit="%" /><Tooltip />{groups.length > 1 && <Legend />}{groups.map((g) => <Bar key={g.name} dataKey={g.name} fill={g.color}>{groups.length === 1 && merge(sevFn).map((_, i) => <Cell key={i} fill={[COLORS.ok, COLORS.ok, COLORS.warn, COLORS.bad, COLORS.bad][i]} />)}</Bar>)}</BarChart></ResponsiveContainer></div>
            </ChartCard>
            <ChartCard title={t('สาเหตุที่นักเรียนรายงาน (% ของผู้ตอบ เลือกได้หลายข้อ)', 'Reported congestion causes (% of respondents, multi-select)')} suppressed={supCount(causeFn)}>{multiBar(merge(causeFn), '%', 'vertical', 'h-80')}</ChartCard>
            <ChartCard title={t('จำนวนนักเรียนต่อคัน (เฉพาะผู้ใช้ยานพาหนะ)', 'Vehicle occupancy (vehicle users)')} suppressed={supCount(occFn)} note={t('นับเฉพาะนักเรียนโรงเรียนนี้ในรถคันเดียวกัน', 'Counts students of this school in the same vehicle.')}>{multiBar(merge(occFn))}</ChartCard>
            <ChartCard title={t('ระยะทางจากบ้านถึงโรงเรียน (%)', 'Home-to-school distance (%)')} suppressed={supCount(distFn)}>{multiBar(merge(distFn))}</ChartCard>
            <ChartCard title={t('เวลาเดินทางจากบ้านถึงโรงเรียน (%)', 'Door-to-door travel time (%)')} suppressed={supCount(ttFn)}>{multiBar(merge(ttFn))}</ChartCard>
            <ChartCard title={t('จุดลงรถ/ขึ้นรถของผู้ใช้ยานพาหนะ (%)', 'Where vehicle users get out/in (%)')} suppressed={supCount(placeFn)}>{multiBar(merge(placeFn), '%', 'vertical')}</ChartCard>
            <ChartCard title={t('ความล่าช้าช่วงเช้าเฉลี่ยตามจุดลงรถ (นาที)', 'Average morning delay by drop-off arrangement (min)')} note={t('ช่วยตอบว่ารูปแบบรับ-ส่งแบบใดสัมพันธ์กับความล่าช้า (ไม่ใช่การพิสูจน์เหตุและผล)', 'Shows which arrangements go with longer delays (association, not proof of cause).')}>{multiBar(placeDelayData, '', 'vertical')}</ChartCard>
            <ChartCard title={t('ความยืดหยุ่นในการปรับเวลามาถึง', 'Transportation flexibility (arrival time)')} suppressed={supCount(flexFn)}>{multiBar(merge(flexFn))}</ChartCard>
            <ChartCard title={t('ความยอมรับแนวทางแก้ปัญหา (% ที่ให้คะแนน 4–5)', 'Acceptance of proposed solutions (% rating 4–5)')}>
              <div className="h-64"><ResponsiveContainer><BarChart data={accData} layout="vertical" margin={{ left: 30 }}><CartesianGrid strokeDasharray="3 3" /><XAxis type="number" unit="%" domain={[0, 100]} /><YAxis type="category" dataKey="label" width={210} tick={{ fontSize: 11 }} /><Tooltip /><Bar dataKey="pct" fill={COLORS.primary} /></BarChart></ResponsiveContainer></div>
            </ChartCard>
          </div>
        )}
      </Gate>
    </Page>
  );
}
