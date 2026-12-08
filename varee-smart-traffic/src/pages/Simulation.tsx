import { useMemo, useState } from 'react';
import { Bar, CartesianGrid, ComposedChart, Legend, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Card, ChartCard, COLORS, Page, Stat } from '../components/ui';
import { Gate } from '../components/Gate';
import { SimulatedBadge, MeasuredBadge } from '../components/Banners';
import { avgDropoffSec, slotDistribution, vehicleDemand, vehicleOccupancy } from '../analytics/aggregate';
import { PRESETS, calibrationFactor, capacityPerInterval, reduction, simulate, type Scenario } from '../simulation/model';
import { useData } from '../services/DataContext';
import { useObservations, useSettings } from '../services/settingsStore';
import { useT } from '../services/i18n';
import { DEMO_ASSUMPTIONS } from '../config/defaults';
import { fmt, round } from '../utils/stats';
import { slotLabel } from '../utils/time';

const num = (v: string) => (v === '' ? NaN : Number(v));

function Field({ label, value, onChange, step = 1, min = 0, max, unit, hint }: { label: string; value: number; onChange: (n: number) => void; step?: number; min?: number; max?: number; unit?: string; hint?: string }) {
  return (
    <div>
      <label className="label">{label}{unit ? ` (${unit})` : ''}</label>
      <input className="input" type="number" step={step} min={min} max={max} value={Number.isFinite(value) ? value : ''} onChange={(e) => { const n = num(e.target.value); if (Number.isFinite(n)) onChange(n); }} aria-label={label} />
      {hint && <p className="mt-0.5 text-[11px] text-slate-500">{hint}</p>}
    </div>
  );
}

export default function Simulation() {
  const { t, lang } = useT();
  const s = useSettings();
  const { records, mode } = useData();
  const obs = useObservations();
  const [period, setPeriod] = useState<'morning' | 'afternoon'>('morning');
  const kind = period === 'morning' ? 'arrival' : 'departure';
  const baseline = useMemo(() => records.filter((r) => r.survey === 'A'), [records]);
  const d = useMemo(() => vehicleDemand(baseline, kind, s), [baseline, kind, s]);
  const slots = d.map((x) => x.slot);
  const dataOcc = vehicleOccupancy(baseline) ?? 1.5;
  const dataSec = Math.round(avgDropoffSec(baseline) ?? 60);
  const verifiedPop = s.school.studentPopulation;
  const sampleN = baseline.length;

  // adjustable assumptions (all visible)
  const [scaleOv, setScaleOv] = useState<number | null>(null);
  const [posOv, setPosOv] = useState<number | null>(null);
  const [occOv, setOcc] = useState<number | null>(null);
  const [secOv, setSec] = useState<number | null>(null);
  const [calibrate, setCalibrate] = useState(false);
  const defaultScale = verifiedPop && sampleN ? verifiedPop / sampleN : mode === 'demo' ? DEMO_ASSUMPTIONS.scale : 1;
  const scale = scaleOv ?? defaultScale;
  const positions = posOv ?? s.school.servicePositions ?? (mode === 'demo' ? DEMO_ASSUMPTIONS.servicePositions : 1);
  const baseOcc = occOv ?? dataOcc;
  const baseSec = secOv ?? dataSec;
  const [sc, setSc] = useState<Scenario>({ name: 'custom', participationPct: 50, shiftWillingPct: 30, scenarioOccupancy: 0, serviceSec: 0, allowedIntervals: [] });
  const scenario: Scenario = { ...sc, scenarioOccupancy: sc.scenarioOccupancy || baseOcc, serviceSec: sc.serviceSec || baseSec, allowedIntervals: slots.map((_, i) => sc.allowedIntervals[i] ?? true) };

  const est = d.map((x) => x.vehicles * scale);
  const obsForPeriod = obs.filter((o) => o.period === period);
  const cal = calibrationFactor(obsForPeriod.map((o) => ({ slot: o.slot, count: o.vehicleCount })), slots, est);
  const calFactor = calibrate && cal ? cal.factor : 1;
  const baseVehicles = est.map((x) => x * calFactor);

  const input = { slots, baseVehicles, baseOccupancy: baseOcc, servicePositions: positions, baseServiceSec: baseSec, intervalMin: s.intervalMin };
  const base = useMemo(() => simulate(input), [input.slots.join(), baseVehicles.join(), baseOcc, positions, baseSec, s.intervalMin]); // eslint-disable-line react-hooks/exhaustive-deps
  const scen = useMemo(() => simulate(input, scenario), [input.slots.join(), baseVehicles.join(), baseOcc, positions, baseSec, s.intervalMin, JSON.stringify(scenario)]); // eslint-disable-line react-hooks/exhaustive-deps
  const cap = capacityPerInterval(positions, baseSec, s.intervalMin), capS = capacityPerInterval(positions, scenario.serviceSec, s.intervalMin);

  const dist = slotDistribution(baseline, kind, s, lang);
  const outside = dist.filter((x) => x.key === 'before' || x.key === 'after').reduce((a, b) => a + b.count, 0);
  const rows = scen.rows.map((r, i) => ({ slot: slotLabel(r.slot, s.intervalMin, lang), baseDemand: round(base.rows[i]?.incoming ?? 0), scenDemand: round(r.incoming), baseQueue: round(base.rows[i]?.queueEnd ?? 0), scenQueue: round(r.queueEnd), cap: round(cap), capS: round(capS) }));
  const rowsB = base.rows.length > scen.rows.length ? base.rows.map((r, i) => ({ slot: slotLabel(r.slot, s.intervalMin, lang), baseDemand: round(r.incoming), scenDemand: round(scen.rows[i]?.incoming ?? 0), baseQueue: round(r.queueEnd), scenQueue: round(scen.rows[i]?.queueEnd ?? 0), cap: round(cap), capS: round(capS) })) : rows;
  const measured = d.map((x) => ({ slot: slotLabel(x.slot, s.intervalMin, lang), respondents: x.respondents }));

  const applyPreset = (key: string) => {
    const p = PRESETS.find((x) => x.key === key)!;
    setSc({ ...sc, ...p.patch({ occupancy: baseOcc, serviceSec: baseSec }), name: key });
  };
  const set = (patch: Partial<Scenario>) => setSc({ ...sc, ...patch });

  return (
    <Page title={t('จำลองสถานการณ์การจราจร', 'Traffic Simulation')} subtitle={t('แบบจำลองคิวพื้นฐานช่วงละ 15 นาที เพื่อทดสอบแนวทางแก้ปัญหา ไม่ใช่การรับประกันผลจริง', 'A basic 15-minute queue model to test ideas. Not a guarantee of real-world results.')}>
      <Gate>
        <Card className="border-violet-300 bg-violet-50 text-sm" data-testid="sim-disclaimer">
          <SimulatedBadge /> {t('ผลทั้งหมดในหน้านี้เป็นผลจำลองจากสมมติฐานที่ปรับได้ ผลลัพธ์จริงต้องวัดจากการทดลองที่โรงเรียนอนุมัติ ', 'Everything here is simulated from adjustable assumptions. Real results must be measured in a school-approved trial. ')}
          {mode === 'demo' && t('(ข้อมูลตั้งต้นเป็นข้อมูลสังเคราะห์)', '(input data are synthetic)')}
        </Card>
        {verifiedPop == null && <Card className="border-amber-300 bg-amber-50 text-sm">{t('ยังไม่มีจำนวนนักเรียนที่โรงเรียนยืนยัน — ใช้ตัวคูณขยายผลที่ปรับได้แทน (ตั้งค่าในหน้าผู้ดูแลเมื่อยืนยันแล้ว)', 'Student population is not verified — an adjustable scale factor is used instead (set it in Admin once confirmed).')} {s.school.servicePositions == null && t('จำนวนจุดให้บริการก็ยังไม่ยืนยัน', 'Service positions are not verified either.')}</Card>}

        <div className="flex flex-wrap gap-2" role="tablist">
          {(['morning', 'afternoon'] as const).map((p) => <button key={p} role="tab" aria-selected={period === p} className={`btn ${period === p ? 'btn-primary' : 'btn-secondary'}`} onClick={() => setPeriod(p)}>{p === 'morning' ? `${t('ช่วงเช้า (ส่ง)', 'Morning (drop-off)')} ${s.morningWindow.start}–${s.morningWindow.end}` : `${t('ช่วงบ่าย (รับ)', 'Afternoon (pickup)')} ${s.afternoonWindow.start}–${s.afternoonWindow.end}`}</button>)}
        </div>

        <div className="grid gap-4 lg:grid-cols-2">
          <Card>
            <h2 className="h2">{t('สมมติฐานฐาน (แก้ไขได้)', 'Baseline assumptions (editable)')}</h2>
            <div className="grid grid-cols-2 gap-3">
              <Field label={t('ตัวคูณขยายผล (นักเรียนทั้งหมด ÷ ผู้ตอบ)', 'Scale (students ÷ respondents)')} value={round(scale, 2)} step={0.1} min={0.1} onChange={setScaleOv} hint={verifiedPop ? t(`จากจำนวนนักเรียนที่ยืนยัน ${verifiedPop}`, `from verified population ${verifiedPop}`) : t('ยังไม่ยืนยัน — ค่าสมมติ', 'unverified assumption')} />
              <Field label={t('นักเรียนต่อคัน (ฐาน)', 'Students per vehicle (baseline)')} value={round(baseOcc, 2)} step={0.1} min={1} max={6} onChange={setOcc} hint={t(`จากข้อมูล: ${fmt(dataOcc, 2)}`, `from data: ${fmt(dataOcc, 2)}`)} />
              <Field label={t('จำนวนจุดให้บริการที่อนุมัติ', 'Approved service positions')} value={positions} min={1} onChange={setPosOv} hint={s.school.servicePositions ? t('จากการตั้งค่า', 'from settings') : t('ค่าสมมติ — ต้องยืนยันกับโรงเรียน', 'assumption — confirm with school')} />
              <Field label={t('เวลารับ-ส่งเฉลี่ยต่อคัน', 'Avg service duration per vehicle')} unit={t('วินาที', 's')} value={baseSec} min={5} onChange={setSec} hint={t(`จากข้อมูล: ${dataSec} วินาที`, `from data: ${dataSec} s`)} />
            </div>
            <p className="mt-2 text-xs text-slate-600">{t('ความจุต่อ 15 นาที', 'Capacity per 15 min')} = {positions} × {s.intervalMin * 60} ÷ {baseSec} = <b>{fmt(cap, 1)}</b> {t('คัน', 'vehicles')}</p>
            <p className="mt-1 text-xs text-slate-500">{t(`ผู้ตอบนอกช่วงสังเกต ${outside} คน ไม่ถูกนำมาจำลอง · จำนวนรถ = Σ(1 ÷ นักเรียนต่อคัน) ของผู้ตอบแต่ละคน`, `${outside} respondents outside the window are excluded · vehicles = Σ(1 ÷ students per vehicle) over respondents`)}</p>
            <div className="mt-3 rounded-lg bg-slate-50 p-3 text-sm">
              <b>{t('สอบเทียบกับจำนวนรถที่นับจริง', 'Calibration with counted vehicles')}</b>
              {cal ? (
                <label className="mt-1 flex items-center gap-2"><input type="checkbox" checked={calibrate} onChange={(e) => setCalibrate(e.target.checked)} /> {t(`ปรับตามค่านับจริง (×${cal.factor.toFixed(2)}, ${cal.matched} ช่วง)`, `Calibrate to observed counts (×${cal.factor.toFixed(2)}, ${cal.matched} intervals)`)}</label>
              ) : <p className="text-xs text-slate-500">{t('ยังไม่มีข้อมูลนับรถอย่างน้อย 2 ช่วง (บันทึกได้ในหน้าผู้ดูแล → บันทึกการสังเกต)', 'Need observed vehicle counts for ≥ 2 intervals (Admin → Observations).')}</p>}
            </div>
          </Card>

          <Card>
            <h2 className="h2">{t('ทางเลือกที่ต้องการทดสอบ', 'Scenario to test')}</h2>
            <div className="mb-3 flex flex-wrap gap-2">{PRESETS.map((p) => <button key={p.key} className={`btn ${sc.name === p.key ? 'btn-primary' : 'btn-secondary'}`} onClick={() => applyPreset(p.key)}>{p[lang]}</button>)}</div>
            <div className="grid grid-cols-2 gap-3">
              <Field label={t('% นักเรียนที่เข้าร่วม', '% of students participating')} value={sc.participationPct} max={100} onChange={(n) => set({ participationPct: n })} />
              <Field label={t('% ของผู้เข้าร่วมที่ยินดีปรับเวลา', '% of participants willing to shift time')} value={sc.shiftWillingPct} max={100} onChange={(n) => set({ shiftWillingPct: n })} />
              <Field label={t('นักเรียนต่อคัน (ทางเลือก)', 'Students per vehicle (scenario)')} value={round(scenario.scenarioOccupancy, 2)} step={0.1} min={1} max={6} onChange={(n) => set({ scenarioOccupancy: n })} />
              <Field label={t('เวลารับ-ส่งต่อคัน (ทางเลือก)', 'Service duration (scenario)')} unit={t('วินาที', 's')} value={scenario.serviceSec} min={5} onChange={(n) => set({ serviceSec: n })} />
            </div>
            <fieldset className="mt-3"><legend className="label">{t('ช่วงเวลาที่โรงเรียนอนุมัติให้ย้ายไป', 'Approved intervals students may shift into')}</legend>
              <div className="flex flex-wrap gap-3 text-sm">{slots.map((sl, i) => <label key={sl} className="flex items-center gap-1"><input type="checkbox" checked={scenario.allowedIntervals[i]} onChange={(e) => { const a = [...scenario.allowedIntervals]; a[i] = e.target.checked; set({ allowedIntervals: a }); }} />{slotLabel(sl, s.intervalMin)}</label>)}</div>
            </fieldset>
            <p className="mt-2 text-xs text-slate-500">{t('ผู้ที่ยินดีปรับเวลาจะย้ายจากช่วงที่หนาแน่นกว่าค่าเฉลี่ยไปยังช่วงที่ว่างที่สุดที่อนุมัติ', 'Willing students move from above-average intervals to the emptiest approved intervals.')}</p>
          </Card>
        </div>

        <div className="flex items-center gap-2"><SimulatedBadge /><span className="text-xs text-slate-500">{t('เทียบสถานการณ์ฐาน กับ ทางเลือก', 'Baseline vs scenario')}</span></div>
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4" data-testid="sim-results">
          <Stat label={t('ความต้องการรถสูงสุด (คัน/15 นาที)', 'Peak demand (veh/15 min)')} value={`${fmt(base.peakDemand, 0)} → ${fmt(scen.peakDemand, 0)}`} hint={`${fmt(reduction(base.peakDemand, scen.peakDemand), 0)}% ${t('ลดลง (จำลอง)', 'lower (simulated)')}`} tone={scen.peakDemand < base.peakDemand ? 'ok' : undefined} />
          <Stat label={t('คิวสูงสุด (คัน)', 'Peak queue (vehicles)')} value={`${fmt(base.peakQueue, 0)} → ${fmt(scen.peakQueue, 0)}`} hint={`${fmt(reduction(base.peakQueue, scen.peakQueue), 0)}% ${t('ลดลง (จำลอง)', 'lower (simulated)')}`} tone={scen.peakQueue < base.peakQueue ? 'ok' : undefined} />
          <Stat label={t('เวลารอเฉลี่ย (นาที)', 'Average wait (min)')} value={`${fmt(base.avgWaitMin)} → ${fmt(scen.avgWaitMin)}`} hint={`${fmt(reduction(base.avgWaitMin, scen.avgWaitMin), 0)}% ${t('ลดลง (จำลอง)', 'lower (simulated)')}`} tone={scen.avgWaitMin < base.avgWaitMin ? 'ok' : undefined} />
          <Stat label={t('คิวเคลียร์หลังช่วงสังเกต (ช่วง 15 นาที)', 'Queue clears after window (intervals)')} value={`${base.clearIntervals} → ${scen.clearIntervals}`} />
        </div>
        <div className="grid gap-4 lg:grid-cols-2">
          <ChartCard title={t('ความต้องการรถ vs ความจุ (จำลอง)', 'Vehicle demand vs capacity (simulated)')}>
            <div className="h-64"><ResponsiveContainer><ComposedChart data={rowsB}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="slot" tick={{ fontSize: 11 }} /><YAxis /><Tooltip /><Legend /><Bar dataKey="baseDemand" name={t('ฐาน', 'Baseline')} fill={COLORS.secondary} /><Bar dataKey="scenDemand" name={t('ทางเลือก', 'Scenario')} fill={COLORS.simulated} /><Line dataKey="cap" name={t('ความจุ (ฐาน)', 'Capacity (baseline)')} stroke={COLORS.bad} dot={false} strokeDasharray="5 4" /></ComposedChart></ResponsiveContainer></div>
          </ChartCard>
          <ChartCard title={t('คิวที่เหลือปลายแต่ละช่วง (จำลอง)', 'Remaining queue at end of interval (simulated)')}>
            <div className="h-64"><ResponsiveContainer><ComposedChart data={rowsB}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="slot" tick={{ fontSize: 11 }} /><YAxis /><Tooltip /><Legend /><Line dataKey="baseQueue" name={t('ฐาน', 'Baseline')} stroke={COLORS.primary} strokeWidth={2} /><Line dataKey="scenQueue" name={t('ทางเลือก', 'Scenario')} stroke={COLORS.simulated} strokeWidth={2} /></ComposedChart></ResponsiveContainer></div>
          </ChartCard>
          <ChartCard title={t('ผลวัดจากแบบสำรวจ: ผู้ตอบที่ใช้ยานพาหนะต่อช่วง 15 นาที', 'Measured (survey): vehicle-using respondents per 15 min')}>
            <div className="mb-1"><MeasuredBadge /></div>
            <div className="h-56"><ResponsiveContainer><ComposedChart data={measured}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="slot" tick={{ fontSize: 11 }} /><YAxis /><Tooltip /><Bar dataKey="respondents" fill={COLORS.real} /></ComposedChart></ResponsiveContainer></div>
          </ChartCard>
          <Card>
            <h3 className="mb-2 text-sm font-semibold text-brand-800">{t('สมมติฐานที่ใช้ทั้งหมด', 'All assumptions used')}</h3>
            <ul className="list-disc space-y-1 pl-5 text-xs text-slate-600">
              <li>{t('คิวที่เหลือ = max(0, คิวก่อนหน้า + รถเข้า − รถที่ให้บริการได้)', 'Remaining queue = max(0, previous queue + incoming − served)')}</li>
              <li>{t('จำนวนรถประมาณจากวิธีเดินทางและจำนวนนักเรียนต่อคัน ไม่ใช่นับนักเรียน = นับรถ', 'Vehicles are estimated from method and occupancy — students are not equated with vehicles')}</li>
              <li>{t('ตัวคูณขยายผล / จำนวนจุดให้บริการ / เวลารับส่ง เป็นค่าสมมติที่ต้องยืนยัน', 'Scale / service positions / service duration are assumptions pending verification')}</li>
              <li>{t('การแจกแจงผู้ตอบแสดงเฉพาะนักเรียน ม.1–ม.6 ไม่ใช่ทั้งโรงเรียน', 'Respondents cover Mathayom 1–6 only, not the whole school')}</li>
              <li>{t('ผลจำลองไม่ใช่การรับประกันการปรับปรุงจริง', 'Simulated reductions are not guaranteed real-world improvements')}</li>
            </ul>
          </Card>
        </div>
      </Gate>
    </Page>
  );
}
