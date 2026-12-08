import { useEffect, useMemo, useState } from 'react';
import QRCode from 'qrcode';
import { Badge, Card, Page } from '../components/ui';
import { useData } from '../services/DataContext';
import { addObservation, removeObservation, resetSettings, updateSettings, useObservations, useSettings } from '../services/settingsStore';
import { apiAddObservation, apiConfigured, apiSaveSettings, apiSync } from '../services/apiClient';
import { useT } from '../services/i18n';
import { validateRecords } from '../utils/validation';
import { windowSlots } from '../utils/time';
import type { Settings } from '../types';

const TABS = ['connection', 'settings', 'surveys', 'sync', 'validation', 'observations', 'reports'] as const;
type Tab = (typeof TABS)[number];

const NumberInput = ({ label, value, onChange, step = 1, min = 0, max }: { label: string; value: number; onChange: (n: number) => void; step?: number; min?: number; max?: number }) => (
  <div><label className="label">{label}</label><input className="input" type="number" step={step} min={min} max={max} value={value} onChange={(e) => Number.isFinite(+e.target.value) && onChange(+e.target.value)} /></div>
);

function QR({ url, label }: { url: string; label: string }) {
  const [src, setSrc] = useState('');
  useEffect(() => { QRCode.toDataURL(url, { width: 220, margin: 1 }).then(setSrc).catch(() => setSrc('')); }, [url]);
  return src ? <figure className="text-center"><img src={src} alt={`QR ${label}`} className="mx-auto h-40 w-40" /><figcaption className="mt-1 text-xs">{label}</figcaption><a className="btn btn-secondary mt-1" href={src} download={`qr-${label}.png`}>PNG</a></figure> : null;
}

export default function Admin() {
  const { t, lang } = useT();
  const s = useSettings();
  const d = useData();
  const obs = useObservations();
  const [tab, setTab] = useState<Tab>('connection');
  const [tok, setTok] = useState('');
  const [msg, setMsg] = useState('');
  const [o, setO] = useState({ date: '', period: 'morning' as 'morning' | 'afternoon', slot: '', count: 0, note: '' });
  const isAdmin = d.role === 'admin';
  const names: Record<Tab, [string, string]> = { connection: ['การเชื่อมต่อ', 'Connection'], settings: ['ตั้งค่า', 'Settings'], surveys: ['แบบสำรวจ', 'Surveys'], sync: ['ซิงก์ข้อมูล', 'Sync'], validation: ['ตรวจสอบข้อมูล', 'Validation'], observations: ['บันทึกการสังเกต', 'Observations'], reports: ['รายงาน', 'Reports'] };
  const val = useMemo(() => validateRecords(d.records, s), [d.records, s]);
  const slots = windowSlots(o.period === 'morning' ? s.morningWindow : s.afternoonWindow, s.intervalMin);

  const persist = async (patch: Partial<Settings>) => {
    updateSettings(patch);
    if (d.mode === 'live' && d.token) { try { await apiSaveSettings(d.token, { ...s, ...patch } as Settings); setMsg(t('บันทึกแล้ว (เซิร์ฟเวอร์)', 'Saved (server)')); } catch (e) { setMsg((e as Error).message); } }
    else setMsg(t('บันทึกในเบราว์เซอร์นี้', 'Saved in this browser'));
  };

  if (d.mode === 'live' && !isAdmin) {
    return (
      <Page title={t('ผู้ดูแลระบบ', 'Administration')}>
        <Card className="mx-auto max-w-md">
          <p className="mb-3 text-sm">{t('ต้องใช้โทเค็นผู้ดูแล (ตรวจสอบที่เซิร์ฟเวอร์ Google Apps Script) โทเค็นไม่ถูกเก็บในโค้ดฝั่งหน้าเว็บ', 'An admin token (verified on the Google Apps Script server) is required. It is never stored in the frontend bundle.')}</p>
          <label className="label" htmlFor="atok">Admin token</label>
          <input id="atok" type="password" className="input" value={tok} onChange={(e) => setTok(e.target.value)} autoComplete="off" />
          {d.error && <p className="mt-2 text-sm text-bad">{d.error}</p>}
          <button className="btn btn-primary mt-3" onClick={() => d.signIn(tok)} disabled={!tok}>{t('เข้าสู่ระบบ', 'Sign in')}</button>
        </Card>
      </Page>
    );
  }

  const F = ({ k, label }: { k: 'form1Url' | 'form2Url' | 'form3Url'; label: string }) => (
    <div><label className="label">{label}</label><input className="input" placeholder="https://forms.gle/…" value={s.forms[k]} onChange={(e) => updateSettings({ forms: { ...s.forms, [k]: e.target.value } })} /></div>
  );

  return (
    <Page title={t('ผู้ดูแลระบบ', 'Administration')} subtitle={d.mode === 'demo' ? t('โหมดสาธิต: การตั้งค่าเก็บในเบราว์เซอร์นี้เท่านั้น ไม่มีข้อมูลจริง', 'Demo mode: settings are stored in this browser only; there are no real data.') : t('เชื่อมต่อ Google Sheets แล้ว', 'Connected to Google Sheets')}>
      <div className="flex flex-wrap gap-2" role="tablist">{TABS.map((x) => <button key={x} role="tab" aria-selected={tab === x} className={`btn ${tab === x ? 'btn-primary' : 'btn-secondary'}`} onClick={() => { setTab(x); setMsg(''); }}>{names[x][lang === 'th' ? 0 : 1]}</button>)}</div>
      {msg && <p className="text-sm text-brand-700" role="status">{msg}</p>}

      {tab === 'connection' && (
        <Card className="space-y-3 text-sm">
          <div>{t('โหมดข้อมูล', 'Data mode')}: {d.mode === 'demo' ? <Badge tone="purple">DEMO (synthetic)</Badge> : <Badge tone="green">LIVE</Badge>}</div>
          <div>{t('API (Google Apps Script)', 'API (Google Apps Script)')}: {apiConfigured() ? <Badge tone="green">{t('ตั้งค่าแล้ว', 'configured')}</Badge> : <Badge tone="orange">{t('ยังไม่ตั้งค่า (VITE_API_URL)', 'not configured (VITE_API_URL)')}</Badge>}</div>
          <p className="text-slate-600">{t('ข้อมูลสังเคราะห์และข้อมูลจริงไม่ถูกผสมกัน: โหมดสาธิตใช้เฉพาะข้อมูลสังเคราะห์ โหมดใช้งานจริงใช้เฉพาะข้อมูลจาก Google Sheets', 'Synthetic and real data are never mixed: demo mode uses only synthetic data; live mode uses only Google Sheets data.')}</p>
          <div className="flex gap-2">
            <button className="btn btn-secondary" disabled={!apiConfigured() || s.dataMode === 'demo'} onClick={() => persist({ dataMode: 'demo' })}>{t('สลับเป็นโหมดสาธิต', 'Switch to demo')}</button>
            <button className="btn btn-primary" disabled={!apiConfigured() || s.dataMode === 'live'} onClick={() => updateSettings({ dataMode: 'live' })}>{t('สลับเป็นโหมดใช้งานจริง', 'Switch to live')}</button>
            {d.mode === 'live' && <button className="btn btn-secondary" onClick={d.signOut}>{t('ออกจากระบบ', 'Sign out')}</button>}
          </div>
        </Card>
      )}

      {tab === 'settings' && (
        <div className="space-y-4">
          <Card>
            <h2 className="h2">{t('ช่วงเวลาสังเกต (ปรับได้)', 'Observation windows (adjustable)')}</h2>
            <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
              {(['morningWindow', 'afternoonWindow'] as const).flatMap((w) => (['start', 'end'] as const).map((e) => (
                <div key={w + e}><label className="label">{w === 'morningWindow' ? t('เช้า', 'Morning') : t('บ่าย', 'Afternoon')} {e === 'start' ? t('เริ่ม', 'start') : t('สิ้นสุด', 'end')}</label><input type="time" className="input" value={s[w][e]} onChange={(ev) => persist({ [w]: { ...s[w], [e]: ev.target.value } } as Partial<Settings>)} /></div>
              )))}
              <div><label className="label">{t('วันที่เริ่มเก็บข้อมูล', 'Collection start')}</label><input type="date" className="input" value={s.collectionDates.start} onChange={(e) => persist({ collectionDates: { ...s.collectionDates, start: e.target.value } })} /></div>
              <div><label className="label">{t('วันที่สิ้นสุด', 'Collection end')}</label><input type="date" className="input" value={s.collectionDates.end} onChange={(e) => persist({ collectionDates: { ...s.collectionDates, end: e.target.value } })} /></div>
            </div>
          </Card>
          <Card>
            <h2 className="h2">{t('ความเป็นส่วนตัวและเกณฑ์', 'Privacy & thresholds')}</h2>
            <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
              <NumberInput label={t('ซ่อนกลุ่มที่ผู้ตอบน้อยกว่า (k)', 'Suppress groups smaller than (k)')} value={s.suppressionK} min={2} onChange={(n) => persist({ suppressionK: n })} />
              <NumberInput label={t('จำนวนตัวอย่างขั้นต่ำสำหรับข้อเสนอแนะ', 'Min sample for recommendations')} value={s.minSample} min={5} onChange={(n) => persist({ minSample: n })} />
              <NumberInput label={t('เกณฑ์สัดส่วนช่วงหนาแน่น', 'Peak-share threshold')} value={s.thresholds.peakShare} step={0.05} onChange={(n) => persist({ thresholds: { ...s.thresholds, peakShare: n } })} />
              <NumberInput label={t('เกณฑ์นักเรียนต่อคันต่ำ', 'Low-occupancy threshold')} value={s.thresholds.lowOccupancy} step={0.1} onChange={(n) => persist({ thresholds: { ...s.thresholds, lowOccupancy: n } })} />
              <NumberInput label={t('เกณฑ์เวลารับ-ส่ง (วินาที)', 'Drop-off threshold (s)')} value={s.thresholds.dropoffSec} onChange={(n) => persist({ thresholds: { ...s.thresholds, dropoffSec: n } })} />
              <NumberInput label={t('เกณฑ์เวลารอรับ (นาที)', 'Pickup-wait threshold (min)')} value={s.thresholds.pickupWaitMin} onChange={(n) => persist({ thresholds: { ...s.thresholds, pickupWaitMin: n } })} />
              <NumberInput label={t('สัดส่วนผู้ปรับเวลาได้ขั้นต่ำ', 'Min flexible share')} value={s.thresholds.minFlexShare} step={0.05} onChange={(n) => persist({ thresholds: { ...s.thresholds, minFlexShare: n } })} />
            </div>
            <h3 className="mt-4 mb-2 text-sm font-semibold">{t('เป้าหมายการวิจัย (%)', 'Research targets (%)')}</h3>
            <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
              <NumberInput label={t('ลดความล่าช้า', 'Delay reduction')} value={s.targets.delayPct} onChange={(n) => persist({ targets: { ...s.targets, delayPct: n } })} />
              <NumberInput label={t('ลดความต้องการรถสูงสุด', 'Peak demand reduction')} value={s.targets.peakPct} onChange={(n) => persist({ targets: { ...s.targets, peakPct: n } })} />
              <NumberInput label={t('ลดเวลารับ-ส่ง', 'Drop-off reduction')} value={s.targets.dropoffPct} onChange={(n) => persist({ targets: { ...s.targets, dropoffPct: n } })} />
              <NumberInput label={t('ความพึงพอใจขั้นต่ำ', 'Min satisfaction')} value={s.targets.satisfactionPct} onChange={(n) => persist({ targets: { ...s.targets, satisfactionPct: n } })} />
            </div>
          </Card>
          <Card>
            <h2 className="h2">{t('ข้อมูลโรงเรียนที่ต้องยืนยัน (เว้นว่างหากยังไม่ยืนยัน)', 'School facts to verify (leave blank until confirmed)')}</h2>
            <div className="grid gap-3 md:grid-cols-3">
              <div><label className="label">{t('จำนวนนักเรียน (ที่โรงเรียนยืนยัน)', 'Verified student population')}</label><input className="input" type="number" min={0} value={s.school.studentPopulation ?? ''} placeholder={t('ยังไม่ยืนยัน', 'unverified')} onChange={(e) => persist({ school: { ...s.school, studentPopulation: e.target.value === '' ? null : +e.target.value } })} /></div>
              <div><label className="label">{t('จำนวนจุดรับ-ส่งที่อนุมัติ', 'Approved service positions')}</label><input className="input" type="number" min={0} value={s.school.servicePositions ?? ''} placeholder={t('ยังไม่ยืนยัน', 'unverified')} onChange={(e) => persist({ school: { ...s.school, servicePositions: e.target.value === '' ? null : +e.target.value } })} /></div>
              <div><label className="label">{t('บันทึกการยืนยัน (ใคร/เมื่อไร)', 'Verification notes (who/when)')}</label><input className="input" value={s.school.verifiedNotes} onChange={(e) => persist({ school: { ...s.school, verifiedNotes: e.target.value } })} /></div>
            </div>
            <h3 className="mt-4 mb-2 text-sm font-semibold">{t('บริเวณที่ติดขัด (ใช้ในแบบสำรวจและแผนที่ — ใส่ชื่อที่ยืนยันแล้ว)', 'Congestion areas (survey & map — use verified names)')}</h3>
            {s.areas.map((a, i) => <div key={a.key} className="mb-2 flex gap-2"><code className="w-40 self-center text-xs">{a.key}</code><input className="input" value={a.label} onChange={(e) => persist({ areas: s.areas.map((x, j) => (j === i ? { ...x, label: e.target.value } : x)) })} /></div>)}
            <p className="text-xs text-slate-500">{t('เมื่อเปลี่ยนชื่อ ต้องอัปเดต config.gs และสร้างแบบฟอร์มใหม่ให้ตรงกัน', 'After renaming, update config.gs and regenerate the forms to match.')}</p>
          </Card>
          <Card>
            <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={s.trialApproved} onChange={(e) => persist({ trialApproved: e.target.checked })} />{t('โรงเรียนอนุมัติการทดลองจริงแล้ว (ถ้าไม่ติ๊ก ผลจะถือเป็นผลจำลอง/ข้อเสนอเท่านั้น)', 'School has approved a real-world trial (if unchecked, results are treated as simulation/proposals only)')}</label>
            <button className="btn btn-secondary mt-3" onClick={() => { if (confirm(t('รีเซ็ตการตั้งค่าทั้งหมด?', 'Reset all settings?'))) resetSettings(); }}>{t('รีเซ็ตเป็นค่าเริ่มต้น', 'Reset to defaults')}</button>
          </Card>
        </div>
      )}

      {tab === 'surveys' && (
        <div className="space-y-4">
          <Card className="space-y-3">
            <h2 className="h2">{t('ลิงก์ Google Forms', 'Google Forms links')}</h2>
            <F k="form1Url" label={t('แบบ 1: แบบสำรวจพฤติกรรมการเดินทาง (Survey A)', 'Form 1: Travel behaviour (Survey A)')} />
            <F k="form2Url" label={t('แบบ 2: บันทึกประสบการณ์การจราจรประจำวัน (Survey B)', 'Form 2: Daily traffic log (Survey B)')} />
            <F k="form3Url" label={t('แบบ 3: ประเมินผลหลังทดลอง (Survey C)', 'Form 3: Post-trial evaluation (Survey C)')} />
            <label className="flex items-center gap-2 text-sm"><input type="checkbox" disabled={d.mode === 'live'} checked={s.forms.approved} onChange={(e) => updateSettings({ forms: { ...s.forms, approved: e.target.checked } })} data-testid="approve" />{d.mode === 'live' ? t('เปิดรับคำตอบ — ควบคุมจาก Apps Script: openCollection() / closeCollection()', 'Collection open — controlled in Apps Script: openCollection() / closeCollection()') : t('โรงเรียนอนุมัติให้เผยแพร่แบบสำรวจแล้ว', 'School has approved distribution of the surveys')}</label>
            <div><label className="label">{t('บันทึกการอนุมัติ (ผู้อนุมัติ/วันที่/เงื่อนไขความยินยอม)', 'Approval record (approver / date / consent conditions)')}</label><input className="input" value={s.forms.approvalNote} onChange={(e) => updateSettings({ forms: { ...s.forms, approvalNote: e.target.value } })} /></div>
            <p className="text-xs text-slate-500">{t('ฟอร์มที่สร้างจากสคริปต์ปิดรับคำตอบไว้ก่อน เปิดรับได้ด้วยฟังก์ชัน openForms() หลังได้รับอนุมัติ', 'Forms created by the script start closed. Open them with openForms() after approval.')}</p>
          </Card>
          <Card>
            <h2 className="h2">QR Code</h2>
            {s.forms.approved ? (
              <div className="flex flex-wrap gap-6" data-testid="qr-area">
                {s.forms.form1Url && <QR url={s.forms.form1Url} label="Form1" />}{s.forms.form2Url && <QR url={s.forms.form2Url} label="Form2" />}{s.forms.form3Url && <QR url={s.forms.form3Url} label="Form3" />}
                {(['A', 'B', 'C'] as const).map((k) => <QR key={k} url={d.status?.config?.webAppUrl ? `${d.status.config.webAppUrl}?p=collect/${k}` : `${location.origin}${location.pathname}#/collect/${k}`} label={`App-${k}`} />)}
                {!s.forms.form1Url && !s.forms.form2Url && !s.forms.form3Url && <p className="text-sm text-slate-500">{t('(ไม่ได้ใส่ลิงก์ Google Forms — ใช้ QR ของแบบสำรวจในแอปด้านบน)', '(No Google Forms links — use the in-app collector QR codes.)')}</p>}
              </div>
            ) : <p className="text-sm text-slate-600" data-testid="qr-locked">{t('สร้าง QR ได้หลังจากสร้างฟอร์มจริงและได้รับการอนุมัติจากโรงเรียนเท่านั้น', 'QR codes are generated only after the real forms exist and the school has approved them.')}</p>}
          </Card>
        </div>
      )}

      {tab === 'sync' && (
        <Card className="space-y-3 text-sm">
          <div>{t('จำนวนระเบียนที่โหลด', 'Records loaded')}: <b>{d.records.length}</b> {d.mode === 'demo' && <Badge tone="purple">synthetic</Badge>}</div>
          <div>{t('ซิงก์ล่าสุด', 'Last sync')}: {d.lastSync ?? '–'}</div>
          <div className="flex gap-2">
            <button className="btn btn-primary" disabled={d.mode !== 'live' || d.loading} onClick={async () => { await d.refresh(); setMsg(t('โหลดข้อมูลใหม่แล้ว', 'Reloaded')); }}>{t('โหลดข้อมูลล่าสุด', 'Reload data')}</button>
            <button className="btn btn-secondary" disabled={d.mode !== 'live'} onClick={async () => { try { const r = await apiSync(d.token); setMsg(`${t('ซิงก์ Sheets แล้ว', 'Sheets synced')}: ${JSON.stringify(r.counts)} · ${t('ปฏิเสธ', 'rejected')} ${r.rejected}`); await d.refresh(); } catch (e) { setMsg((e as Error).message); } }}>{t('สั่งประมวลผลชีต (Apps Script)', 'Run sheet processing (Apps Script)')}</button>
          </div>
          {d.mode === 'demo' && <p className="text-slate-500">{t('ปุ่มซิงก์ใช้ได้ในโหมดใช้งานจริงเท่านั้น', 'Sync is available in live mode only.')}</p>}
        </Card>
      )}

      {tab === 'validation' && (
        <Card>
          <h2 className="h2">{t('ผลตรวจสอบคุณภาพข้อมูล', 'Data quality check')}</h2>
          <p className="text-sm" data-testid="val-summary">{t(`ระเบียน ${d.records.length} · ผ่าน ${val.ok} · ปัญหา ${val.issues.length}`, `${d.records.length} records · ${val.ok} valid · ${val.issues.length} issues`)}</p>
          <ul className="mt-2 max-h-80 space-y-1 overflow-auto text-xs">{val.issues.slice(0, 200).map((i, n) => <li key={n}><Badge tone={i.level === 'error' ? 'red' : 'orange'}>{i.level}</Badge> <code>{i.id}</code> {i.message}</li>)}</ul>
          {!val.issues.length && <p className="text-sm text-ok">{t('ไม่พบปัญหา', 'No issues found')}</p>}
        </Card>
      )}

      {tab === 'observations' && (
        <Card className="space-y-3">
          <h2 className="h2">{t('บันทึกการนับรถจริง (ใช้สอบเทียบแบบจำลอง)', 'Observed vehicle counts (to calibrate the simulation)')}</h2>
          <p className="text-xs text-slate-500">{t('นับเฉพาะจำนวนรถ ไม่บันทึกทะเบียนหรือตัวบุคคล ทำเฉพาะเมื่อโรงเรียนอนุญาต', 'Count vehicles only — no plates or people. Only with school permission.')}</p>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
            <div><label className="label">{t('วันที่', 'Date')}</label><input type="date" className="input" value={o.date} onChange={(e) => setO({ ...o, date: e.target.value })} /></div>
            <div><label className="label">{t('ช่วง', 'Period')}</label><select className="input" value={o.period} onChange={(e) => setO({ ...o, period: e.target.value as 'morning' | 'afternoon', slot: '' })}><option value="morning">{t('เช้า', 'Morning')}</option><option value="afternoon">{t('บ่าย', 'Afternoon')}</option></select></div>
            <div><label className="label">{t('ช่วง 15 นาที', '15-min interval')}</label><select className="input" value={o.slot} onChange={(e) => setO({ ...o, slot: e.target.value })}><option value="">–</option>{slots.map((x) => <option key={x}>{x}</option>)}</select></div>
            <NumberInput label={t('จำนวนรถ', 'Vehicles')} value={o.count} onChange={(n) => setO({ ...o, count: n })} />
            <div><label className="label">{t('หมายเหตุ/สภาพผิดปกติ', 'Note / unusual conditions')}</label><input className="input" value={o.note} onChange={(e) => setO({ ...o, note: e.target.value })} /></div>
          </div>
          <button className="btn btn-primary" disabled={!o.date || !o.slot || o.count <= 0} onClick={async () => { const rec = { id: `obs-${Date.now()}`, date: o.date, period: o.period, slot: o.slot, vehicleCount: o.count, note: o.note }; addObservation(rec); if (d.mode === 'live') { try { await apiAddObservation(d.token, rec); } catch (e) { setMsg((e as Error).message); } } setO({ ...o, slot: '', count: 0, note: '' }); }}>{t('เพิ่ม', 'Add')}</button>
          <table className="w-full text-sm"><thead className="text-left text-xs text-slate-500"><tr><th>{t('วันที่', 'Date')}</th><th>{t('ช่วง', 'Period')}</th><th>{t('ช่วงเวลา', 'Slot')}</th><th>{t('รถ', 'Vehicles')}</th><th>{t('หมายเหตุ', 'Note')}</th><th /></tr></thead>
            <tbody>{obs.map((x) => <tr key={x.id} className="border-t"><td>{x.date}</td><td>{x.period}</td><td>{x.slot}</td><td>{x.vehicleCount}</td><td>{x.note}</td><td><button className="text-xs text-bad underline" onClick={() => removeObservation(x.id)}>{t('ลบ', 'delete')}</button></td></tr>)}</tbody></table>
        </Card>
      )}

      {tab === 'reports' && (
        <Card className="text-sm"><p>{t('สร้างรายงานและส่งออก CSV/PDF ได้ที่หน้า "รายงาน"', 'Generate the report and export CSV/PDF on the Report page.')}</p><a className="btn btn-primary mt-3" href="#/report">{t('ไปที่หน้ารายงาน', 'Go to Report')}</a></Card>
      )}
    </Page>
  );
}
