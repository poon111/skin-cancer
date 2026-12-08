import { useState, type ReactNode } from 'react';
import { useData } from '../services/DataContext';
import { useT } from '../services/i18n';
import { Card, Empty } from './ui';

/** In live mode, row-level data are only loaded for authorised project members (token checked by the server). */
export function Gate({ children }: { children: ReactNode }) {
  const d = useData();
  const { t } = useT();
  const [tok, setTok] = useState('');
  if (d.authed) {
    if (d.mode === 'live' && !d.loading && d.records.length === 0) return <Empty>{t('ยังไม่มีข้อมูลจริงจากแบบสำรวจ (ข้อมูลสังเคราะห์จะไม่ถูกนำมาแสดงในโหมดใช้งานจริง)', 'No real survey responses yet (synthetic data are never shown in live mode).')}</Empty>;
    return <>{children}</>;
  }
  return (
    <Card className="mx-auto max-w-md">
      <h2 className="h2">{t('สำหรับสมาชิกโครงงานและครูที่ปรึกษา', 'Project members & supervising teachers')}</h2>
      <p className="mb-3 text-sm text-slate-600">{t('ข้อมูลรายบุคคลเข้าถึงได้เฉพาะผู้ได้รับอนุญาต หน้าสาธารณะแสดงเฉพาะสถิติรวม', 'Response-level data are restricted to authorised members. Public pages show aggregates only.')}</p>
      <label className="label" htmlFor="tok">Access token</label>
      <input id="tok" type="password" className="input" value={tok} onChange={(e) => setTok(e.target.value)} autoComplete="off" />
      {d.error && <p className="mt-2 text-sm text-bad">{d.error}</p>}
      <button className="btn btn-primary mt-3" disabled={!tok || d.loading} onClick={() => d.signIn(tok)}>{t('เข้าสู่ระบบ', 'Sign in')}</button>
    </Card>
  );
}
