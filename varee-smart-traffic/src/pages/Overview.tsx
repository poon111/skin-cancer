import { useMemo, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Cell, Legend, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { ChartCard, COLORS, Page, Stat, delayColor } from '../components/ui';
import { FilterBar } from '../components/FilterBar';
import { Gate } from '../components/Gate';
import { defaultFilters, filterRecords, overview, uniqueDates } from '../analytics/aggregate';
import { useData } from '../services/DataContext';
import { useSettings } from '../services/settingsStore';
import { useT } from '../services/i18n';
import { fmt } from '../utils/stats';
import { MeasuredBadge } from '../components/Banners';

const PIE = ['#15458f', '#2f6fd6', '#7db3ff', '#16a34a', '#ea8a0c', '#dc2626', '#94a3b8', '#7c3aed', '#0891b2', '#64748b'];

export default function Overview() {
  const { t, lang } = useT();
  const s = useSettings();
  const { records } = useData();
  const [f, setF] = useState(defaultFilters);
  const rs = useMemo(() => filterRecords(records, f), [records, f]);
  const o = useMemo(() => overview(rs, s, lang), [rs, s, lang]);
  const methods = o.methods.filter((m) => !m.suppressed && m.count > 0);
  const hidden = o.methods.filter((m) => m.suppressed).length;
  return (
    <Page title={t('ภาพรวมการจราจร', 'Traffic Overview')} subtitle={t('สรุปจากแบบสำรวจนักเรียน (ไม่ใช่ข้อมูลจราจรแบบเรียลไทม์)', 'Summary of student survey responses (not live traffic data).')}>
      <Gate>
        <FilterBar value={f} onChange={setF} dates={uniqueDates(records)} onReset={() => setF(defaultFilters)} />
        <div className="flex items-center gap-2"><MeasuredBadge /><span className="text-xs text-slate-500">{t(`ผู้ตอบที่ตรงตัวกรอง ${o.total} ฉบับ`, `${o.total} responses match the filters`)}</span></div>
        {o.total < s.suppressionK ? (
          <div className="card text-sm text-slate-600" data-testid="too-few">{t('ผู้ตอบน้อยเกินไปที่จะแสดงผลโดยไม่เสี่ยงต่อการระบุตัวตน ลองเลือกตัวกรองที่กว้างขึ้น', 'Too few responses to display without privacy risk. Please broaden the filters.')}</div>
        ) : (
          <>
            <div className="grid grid-cols-2 gap-3 lg:grid-cols-4" data-testid="stats">
              <Stat label={t('จำนวนแบบสำรวจทั้งหมด', 'Total responses')} value={o.total} hint={`A ${o.byPhase.A} · B ${o.byPhase.B} · C ${o.byPhase.C}`} />
              <Stat label={t('ความล่าช้าเฉลี่ยช่วงเช้า', 'Avg morning delay')} value={`${fmt(o.avgMorningDelay)} ${t('นาที', 'min')}`} tone={delayColor(o.avgMorningDelay)} />
              <Stat label={t('ความล่าช้าเฉลี่ยช่วงบ่าย', 'Avg afternoon delay')} value={`${fmt(o.avgAfternoonDelay)} ${t('นาที', 'min')}`} tone={delayColor(o.avgAfternoonDelay)} />
              <Stat label={t('เวลารอรับเฉลี่ย', 'Avg pickup waiting')} value={`${fmt(o.avgPickupWait)} ${t('นาที', 'min')}`} tone={delayColor(o.avgPickupWait)} />
              <Stat label={t('ช่วงเช้าที่หนาแน่นสุด', 'Peak arrival period')} value={o.peakArrival?.label ?? '–'} hint={o.peakArrival ? `${o.peakArrival.pct.toFixed(0)}%` : undefined} />
              <Stat label={t('ช่วงบ่ายที่หนาแน่นสุด', 'Peak departure period')} value={o.peakDeparture?.label ?? '–'} hint={o.peakDeparture ? `${o.peakDeparture.pct.toFixed(0)}%` : undefined} />
            </div>
            <ChartCard title={t('สัดส่วนวิธีเดินทาง', 'Transportation method distribution')} suppressed={hidden}>
              <div className="h-80" data-testid="method-chart">
                <ResponsiveContainer>
                  <PieChart>
                    <Pie data={methods} dataKey="count" nameKey="label" outerRadius="75%" label={(e) => `${(e.pct as number).toFixed(0)}%`}>
                      {methods.map((_, i) => <Cell key={i} fill={PIE[i % PIE.length]} />)}
                    </Pie>
                    <Tooltip formatter={(v: number) => `${v}`} />
                    <Legend />
                  </PieChart>
                </ResponsiveContainer>
              </div>
            </ChartCard>
            <ChartCard title={t('จำนวนผู้ตอบตามวิธีเดินทาง', 'Responses by method')}>
              <div className="h-64">
                <ResponsiveContainer><BarChart data={methods} layout="vertical" margin={{ left: 20 }}><CartesianGrid strokeDasharray="3 3" /><XAxis type="number" /><YAxis type="category" dataKey="label" width={150} tick={{ fontSize: 11 }} /><Tooltip /><Bar dataKey="count" fill={COLORS.primary} /></BarChart></ResponsiveContainer>
              </div>
            </ChartCard>
          </>
        )}
      </Gate>
    </Page>
  );
}
