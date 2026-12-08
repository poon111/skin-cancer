import { useMemo } from 'react';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Badge, Card, ChartCard, COLORS, Page, Stat } from '../components/ui';
import { Gate } from '../components/Gate';
import { MeasuredBadge } from '../components/Banners';
import { evaluate } from '../analytics/evaluation';
import { severityDistribution } from '../analytics/aggregate';
import { useData } from '../services/DataContext';
import { useSettings } from '../services/settingsStore';
import { useT } from '../services/i18n';
import { fmt } from '../utils/stats';

export default function Evaluation() {
  const { t, lang } = useT();
  const s = useSettings();
  const { records, mode } = useData();
  const A = useMemo(() => records.filter((r) => r.survey === 'A'), [records]);
  const C = useMemo(() => records.filter((r) => r.survey === 'C'), [records]);
  const ev = useMemo(() => evaluate(A, C, s, lang), [A, C, s, lang]);
  const sevA = severityDistribution(A, s.suppressionK), sevC = severityDistribution(C, s.suppressionK);
  const sevData = sevA.map((x, i) => ({ label: x.label, [t('ก่อน', 'Before')]: sevA[i].suppressed ? 0 : +x.pct.toFixed(1), [t('หลัง', 'After')]: sevC[i].suppressed ? 0 : +sevC[i].pct.toFixed(1) }));
  const chartData = ev.metrics.filter((m) => !m.insufficient).map((m) => ({ label: m.label, [t('ก่อน', 'Before')]: +(m.before ?? 0).toFixed(2), [t('หลัง', 'After')]: +(m.after ?? 0).toFixed(2) }));
  return (
    <Page title={t('ประเมินผลก่อน-หลัง', 'Before-and-After Evaluation')} subtitle={t('เทียบข้อมูลพื้นฐาน (A) กับข้อมูลหลังใช้แนวทางที่โรงเรียนอนุมัติ (C) เปอร์เซ็นต์ทั้งหมดคำนวณจากข้อมูลที่เก็บจริง', 'Baseline (A) vs data after an approved solution (C). All percentages are computed from collected data.')}>
      <Gate>
        {!s.trialApproved && <Card className="border-amber-300 bg-amber-50 text-sm" data-testid="no-trial">{t('ยังไม่ได้บันทึกการอนุมัติการทดลองจริงจากโรงเรียน ผลที่แสดงหากมี ให้ถือเป็นผลจำลองหรือข้อเสนอแนะเท่านั้น (ตั้งค่าได้ในหน้าผู้ดูแล)', 'No school-approved real-world trial is recorded. Treat any results as simulation findings / proposals only (set in Admin).')}</Card>}
        {mode === 'demo' && <Card className="border-violet-300 bg-violet-50 text-sm">{t('ข้อมูล "หลังทดลอง" ในโหมดสาธิตเป็นข้อมูลสังเคราะห์ ไม่ใช่ผลของการทดลองจริง', '"Post-trial" data in demo mode are synthetic — not the result of a real trial.')}</Card>}
        {!ev.hasPost ? (
          <Card><p className="text-sm">{t('ยังไม่มีข้อมูลหลังการทดลอง (แบบประเมิน C)', 'No post-implementation data (Form 3) yet.')}</p></Card>
        ) : (
          <>
            <div className="flex items-center gap-2"><MeasuredBadge /><span className="text-xs text-slate-500">n(A) = {A.length} · n(C) = {C.length}</span></div>
            <div className="overflow-x-auto"><table className="w-full min-w-[640px] overflow-hidden rounded-xl border border-slate-200 bg-white text-sm" data-testid="eval-table">
              <thead className="bg-brand-50 text-left text-xs text-brand-900"><tr><th className="p-2">{t('ตัวชี้วัด', 'Metric')}</th><th className="p-2">{t('ก่อน', 'Before')}</th><th className="p-2">{t('หลัง', 'After')}</th><th className="p-2">{t('เปลี่ยนแปลง', 'Change')}</th><th className="p-2">{t('ช่วงเชื่อมั่น 95% ของผลต่าง', '95% CI of difference')}</th><th className="p-2">{t('เป้าหมายวิจัย', 'Research target')}</th></tr></thead>
              <tbody>
                {ev.metrics.map((m) => (
                  <tr key={m.key} className="border-t border-slate-100">
                    <td className="p-2 font-medium">{m.label}</td>
                    <td className="p-2">{m.insufficient ? '–' : `${fmt(m.before, 1)} ${m.unit}`}</td>
                    <td className="p-2">{m.insufficient ? '–' : `${fmt(m.after, 1)} ${m.unit}`}</td>
                    <td className="p-2 font-semibold" style={{ color: m.changePct === undefined ? undefined : m.changePct < 0 ? COLORS.ok : COLORS.bad }}>{m.changePct === undefined ? t('ข้อมูลไม่พอ', 'insufficient') : `${m.changePct > 0 ? '+' : ''}${m.changePct.toFixed(1)}%`}</td>
                    <td className="p-2 text-xs">{m.ci ? `[${m.ci.lo.toFixed(2)}, ${m.ci.hi.toFixed(2)}]` : '–'}</td>
                    <td className="p-2">{m.targetPct === undefined ? '–' : <Badge tone={m.targetMet === undefined ? 'grey' : m.targetMet ? 'green' : 'orange'}>{`−${m.targetPct}% · ${m.targetMet === undefined ? '?' : m.targetMet ? t('บรรลุ', 'met') : t('ยังไม่บรรลุ', 'not met')}`}</Badge>}</td>
                  </tr>
                ))}
              </tbody>
            </table></div>
            <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
              <Stat label={t('ความพึงพอใจ (คะแนน 4–5)', 'Satisfaction (rating 4–5)')} value={ev.satisfaction === undefined ? '–' : `${ev.satisfaction.toFixed(0)}%`} hint={`n=${ev.satisfactionN} · ${t('เป้าหมาย', 'target')} ≥ ${s.targets.satisfactionPct}%`} tone={ev.satisfactionTargetMet === undefined ? undefined : ev.satisfactionTargetMet ? 'ok' : 'warn'} />
              <Stat label={t('สัดส่วนที่รายงานติดขัดมาก (4–5)', 'Severe congestion share (4–5)')} value={`${fmt(ev.severeShare.before, 0)}% → ${fmt(ev.severeShare.after, 0)}%`} />
            </div>
            <div className="grid gap-4 lg:grid-cols-2">
              <ChartCard title={t('เปรียบเทียบค่าเฉลี่ย', 'Mean comparison')}><div className="h-64"><ResponsiveContainer><BarChart data={chartData}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="label" tick={{ fontSize: 10 }} interval={0} angle={-15} height={70} /><YAxis /><Tooltip /><Legend /><Bar dataKey={t('ก่อน', 'Before')} fill={COLORS.primary} /><Bar dataKey={t('หลัง', 'After')} fill={COLORS.ok} /></BarChart></ResponsiveContainer></div></ChartCard>
              <ChartCard title={t('การกระจายระดับความรุนแรง (%)', 'Severity distribution (%)')}><div className="h-64"><ResponsiveContainer><BarChart data={sevData}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="label" /><YAxis unit="%" /><Tooltip /><Legend /><Bar dataKey={t('ก่อน', 'Before')} fill={COLORS.primary} /><Bar dataKey={t('หลัง', 'After')} fill={COLORS.ok} /></BarChart></ResponsiveContainer></div></ChartCard>
            </div>
            <p className="text-xs text-slate-500">{t('ต้องมีผู้ตอบอย่างน้อย', 'Each group needs at least')} {s.minSample} {t('คนต่อกลุ่มจึงจะคำนวณการเปลี่ยนแปลง ความต่างอาจเกิดจากปัจจัยอื่น (เช่น สภาพอากาศ กิจกรรมโรงเรียน) จึงไม่ควรสรุปเป็นเหตุและผลโดยตรง', 'respondents per group before changes are computed. Differences may come from other factors (weather, events), so they do not prove causation.')}</p>
          </>
        )}
      </Gate>
    </Page>
  );
}
