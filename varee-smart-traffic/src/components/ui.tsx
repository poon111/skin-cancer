import type { ReactNode } from 'react';
import { useT } from '../services/i18n';

export const COLORS = { primary: '#15458f', secondary: '#7db3ff', ok: '#16a34a', warn: '#ea8a0c', bad: '#dc2626', grey: '#94a3b8', real: '#15458f', simulated: '#7c3aed' };

export const Card = ({ children, className = '', ...rest }: { children: ReactNode; className?: string; 'data-testid'?: string }) => <div className={`card ${className}`} {...rest}>{children}</div>;

export function Stat({ label, value, hint, tone }: { label: string; value: ReactNode; hint?: string; tone?: 'ok' | 'warn' | 'bad' }) {
  const c = tone === 'ok' ? 'text-ok' : tone === 'warn' ? 'text-warn' : tone === 'bad' ? 'text-bad' : 'text-brand-800';
  return (
    <div className="card">
      <div className="text-xs font-medium text-slate-500">{label}</div>
      <div className={`mt-1 text-2xl font-bold ${c}`}>{value}</div>
      {hint && <div className="mt-1 text-xs text-slate-500">{hint}</div>}
    </div>
  );
}

export function Badge({ children, tone = 'blue' }: { children: ReactNode; tone?: 'blue' | 'green' | 'orange' | 'red' | 'purple' | 'grey' }) {
  const m = { blue: 'bg-brand-100 text-brand-800', green: 'bg-green-100 text-green-800', orange: 'bg-orange-100 text-orange-800', red: 'bg-red-100 text-red-800', purple: 'bg-violet-100 text-violet-800', grey: 'bg-slate-100 text-slate-700' }[tone];
  return <span className={`inline-block rounded-full px-2 py-0.5 text-xs font-semibold ${m}`}>{children}</span>;
}

export function ChartCard({ title, note, children, suppressed }: { title: string; note?: string; children: ReactNode; suppressed?: number }) {
  const { t } = useT();
  return (
    <Card>
      <h3 className="mb-2 text-sm font-semibold text-brand-800">{title}</h3>
      {children}
      {(note || !!suppressed) && (
        <p className="mt-2 text-xs text-slate-500">
          {note} {!!suppressed && t(`ซ่อนกลุ่มที่มีผู้ตอบน้อยกว่าเกณฑ์ ${suppressed} กลุ่ม เพื่อป้องกันการระบุตัวตน`, `${suppressed} small group(s) hidden to protect privacy.`)}
        </p>
      )}
    </Card>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="rounded-lg border border-dashed border-slate-300 bg-white p-6 text-center text-sm text-slate-500">{children}</div>;
}

export const Page = ({ title, subtitle, children }: { title: string; subtitle?: string; children: ReactNode }) => (
  <div className="space-y-5">
    <div>
      <h1 className="h1">{title}</h1>
      {subtitle && <p className="mt-1 text-sm text-slate-600">{subtitle}</p>}
    </div>
    {children}
  </div>
);

export const severityColor = (v?: number) => (v === undefined ? COLORS.grey : v >= 3.5 ? COLORS.bad : v >= 2.5 ? COLORS.warn : COLORS.ok);
export const delayColor = (min?: number) => (min === undefined ? undefined : min >= 10 ? 'bad' : min >= 5 ? 'warn' : 'ok') as 'ok' | 'warn' | 'bad' | undefined;
