import { useMemo, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { Card, Page } from '../components/ui';
import { apiConfigured, apiSubmit } from '../services/apiClient';
import { useData } from '../services/DataContext';
import { useSettings } from '../services/settingsStore';
import { useT } from '../services/i18n';
import { CONSENT_EN, CONSENT_TH, missingRequired, surveyDefs, type Answers, type Q } from '../services/surveyDefs';
import type { SurveyId } from '../types';

/** Built-in data collector (anonymous). Open to respondents only when approved + live; otherwise a preview. */
export default function Collect() {
  const { survey = 'A' } = useParams();
  const id = (['A', 'B', 'C'].includes(survey) ? survey : 'A') as SurveyId;
  const { t, lang } = useT();
  const s = useSettings();
  const d = useData();
  const def = useMemo(() => surveyDefs(s)[id], [s, id]);
  const [a, setA] = useState<Answers>({});
  const [bad, setBad] = useState<string[]>([]);
  const [state, setState] = useState<'idle' | 'sending' | 'done' | 'error'>('idle');
  const [err, setErr] = useState('');
  const [hp, setHp] = useState(''); // honeypot for bots
  const open = s.forms.approved && d.mode === 'live' && apiConfigured();
  const L = (q: { th: string; en: string }) => (lang === 'th' ? q.th : q.en);
  const set = (k: string, v: string | string[] | number) => setA((p) => ({ ...p, [k]: v }));

  const submit = async () => {
    const miss = missingRequired(def.questions, a);
    setBad(miss);
    if (miss.length) return;
    if (hp) { setState('done'); return; }
    setState('sending');
    try {
      const { consent, ...rest } = a; void consent;
      await apiSubmit(id, rest);
      setState('done'); setA({});
    } catch (e) { setErr((e as Error).message); setState('error'); }
  };

  if (state === 'done') return (
    <Page title={t('ขอบคุณที่ตอบแบบสำรวจ', 'Thank you!')}>
      <Card><p className="text-sm" data-testid="thanks">{t('บันทึกคำตอบแล้ว (ไม่ระบุตัวตน) ข้อมูลของคุณช่วยให้การจราจรหน้าโรงเรียนดีขึ้น', 'Your anonymous answers were saved. They help improve traffic around the school.')}</p>
        <button className="btn btn-secondary mt-3" onClick={() => setState('idle')}>{t('ตอบอีกครั้ง', 'Answer again')}</button></Card>
    </Page>
  );

  const field = (q: Q) => {
    const err = bad.includes(q.key);
    return (
      <fieldset key={q.key} className={`rounded-lg border p-3 ${err ? 'border-bad bg-red-50' : 'border-slate-200'}`} data-testid={`q-${q.key}`}>
        <legend className="px-1 text-sm font-semibold text-slate-800">{q.type === 'consent' ? t('การยินยอม', 'Consent') : L(q)}{q.required && <span className="text-bad"> *</span>}</legend>
        {q.type === 'consent' && <label className="flex items-start gap-2 text-sm"><input type="checkbox" className="mt-1" checked={a.consent === 'yes'} onChange={(e) => set('consent', e.target.checked ? 'yes' : '')} />{lang === 'th' ? CONSENT_TH : CONSENT_EN}</label>}
        {q.type === 'choice' && <div className="grid gap-1 sm:grid-cols-2">{q.options!.map((o) => <label key={o.value} className="flex items-center gap-2 rounded px-2 py-1 text-sm hover:bg-brand-50"><input type="radio" name={q.key} checked={a[q.key] === o.value} onChange={() => set(q.key, o.value)} />{L(o)}</label>)}</div>}
        {q.type === 'multi' && <div className="grid gap-1 sm:grid-cols-2">{q.options!.map((o) => { const cur = (a[q.key] as string[]) ?? []; return <label key={o.value} className="flex items-center gap-2 rounded px-2 py-1 text-sm hover:bg-brand-50"><input type="checkbox" checked={cur.includes(o.value)} onChange={(e) => set(q.key, e.target.checked ? [...cur, o.value] : cur.filter((x) => x !== o.value))} />{L(o)}</label>; })}</div>}
        {q.type === 'scale' && <div className="flex items-center gap-2 text-xs text-slate-600"><span>{lang === 'th' ? q.lowTh : q.lowEn}</span>{[1, 2, 3, 4, 5].map((n) => <label key={n} className={`grid h-10 w-10 cursor-pointer place-items-center rounded-full border text-sm ${a[q.key] === n ? 'border-brand-700 bg-brand-700 text-white' : 'border-slate-300 bg-white'}`}><input type="radio" className="sr-only" name={q.key} checked={a[q.key] === n} onChange={() => set(q.key, n)} />{n}</label>)}<span>{lang === 'th' ? q.highTh : q.highEn}</span></div>}
        {q.type === 'date' && <input type="date" className="input max-w-xs" value={(a[q.key] as string) ?? ''} onChange={(e) => set(q.key, e.target.value)} />}
      </fieldset>
    );
  };

  return (
    <Page title={L(def)} subtitle={t('โครงงานนักเรียน Varee Smart Traffic — ไม่ใช่บริการทางการของโรงเรียน ไม่ระบุตัวตน', 'Varee Smart Traffic student project — not an official school service. Anonymous.')}>
      {!open && <Card className="border-amber-300 bg-amber-50 text-sm" data-testid="collect-locked">{t('โหมดตัวอย่าง: ยังส่งคำตอบไม่ได้ จะเปิดรับคำตอบหลังโรงเรียนอนุมัติและเชื่อมต่อ Google Sheets แล้วเท่านั้น', 'Preview only: submissions are disabled until the school has approved and Google Sheets is connected.')}</Card>}
      <p className="text-xs text-slate-500">{t('ห้ามกรอกชื่อ รหัสนักเรียน ที่อยู่ เบอร์โทร ทะเบียนรถ', 'Never enter names, student IDs, addresses, phone numbers or licence plates.')}</p>
      <div className="space-y-3">
        {def.questions.map((q) => (<div key={q.key} className="space-y-3">{q.section && <h2 className="h2 mt-4" data-testid={`sec-${q.key}`}>{L(q.section)}</h2>}{field(q)}</div>))}
        <input type="text" tabIndex={-1} autoComplete="off" aria-hidden="true" className="hidden" value={hp} onChange={(e) => setHp(e.target.value)} />
      </div>
      {bad.length > 0 && <p className="text-sm text-bad" role="alert">{t('กรุณาตอบคำถามที่มี * ให้ครบ', 'Please answer all required (*) questions.')}</p>}
      {state === 'error' && <p className="text-sm text-bad" role="alert">{err}</p>}
      <div className="flex items-center gap-3">
        <button className="btn btn-primary" disabled={!open || state === 'sending'} onClick={submit} data-testid="submit">{state === 'sending' ? t('กำลังส่ง…', 'Sending…') : t('ส่งคำตอบ', 'Submit')}</button>
        <Link to="/" className="text-sm underline">{t('กลับหน้าแรก', 'Back home')}</Link>
      </div>
    </Page>
  );
}
