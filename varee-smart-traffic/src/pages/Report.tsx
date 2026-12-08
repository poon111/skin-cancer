import { useMemo } from 'react';
import { Page, Card } from '../components/ui';
import { Gate } from '../components/Gate';
import { buildReport } from '../analytics/report';
import { useData } from '../services/DataContext';
import { useSettings } from '../services/settingsStore';
import { useT } from '../services/i18n';
import { download, toCSV } from '../utils/csv';

export default function Report() {
  const { t, lang } = useT();
  const s = useSettings();
  const { records, mode } = useData();
  const rep = useMemo(() => buildReport(records, s, mode, lang), [records, s, mode, lang]);
  return (
    <Page title={t('รายงานโครงงาน', 'Project Report')} subtitle={t('สร้างอัตโนมัติจากข้อมูลปัจจุบัน ส่งออก PDF (พิมพ์เป็น PDF) หรือ CSV ของสถิติรวมที่ไม่ระบุตัวตน', 'Auto-generated from current data. Export PDF (print to PDF) or CSV of non-identifying aggregates.')}>
      <Gate>
        <div className="flex flex-wrap gap-2 no-print">
          <button className="btn btn-primary" onClick={() => window.print()}>{t('ส่งออก PDF (พิมพ์)', 'Export PDF (print)')}</button>
          <button className="btn btn-secondary" onClick={() => download(`vst-aggregates-${mode === 'demo' ? 'SYNTHETIC-' : ''}${new Date().toISOString().slice(0, 10)}.csv`, toCSV(rep.csv, ['section', 'metric', 'category', 'value', 'n']))}>{t('ส่งออก CSV (สถิติรวม)', 'Export CSV (aggregates)')}</button>
        </div>
        <article className="card space-y-5" data-testid="report">
          {rep.banner && <div className="rounded bg-violet-100 p-2 text-center text-sm font-bold text-violet-900">{rep.banner}</div>}
          <header><h2 className="text-xl font-bold text-brand-900">{rep.title}</h2><p className="text-sm text-slate-600">{rep.subtitle}</p><p className="text-xs text-slate-500">{new Date().toLocaleDateString(lang === 'th' ? 'th-TH' : 'en-GB')}</p></header>
          {rep.sections.map((sec) => (
            <section key={sec.title}>
              <h3 className="h2">{sec.title}</h3>
              {sec.paragraphs.map((p, i) => <p key={i} className="mb-2 text-sm leading-relaxed">{p}</p>)}
              {sec.bullets && <ul className="list-disc space-y-1 pl-5 text-sm">{sec.bullets.map((b, i) => <li key={i}>{b}</li>)}</ul>}
              {sec.table && (
                <div className="mt-2 overflow-x-auto"><table className="w-full text-sm"><thead className="bg-brand-50 text-left text-xs"><tr>{sec.table.head.map((h) => <th key={h} className="p-2">{h}</th>)}</tr></thead>
                  <tbody>{sec.table.rows.map((r, i) => <tr key={i} className="border-t">{r.map((c, j) => <td key={j} className="p-2">{c}</td>)}</tr>)}</tbody></table></div>
              )}
            </section>
          ))}
        </article>
        <Card className="text-xs text-slate-500 no-print">{t('CSV มีเฉพาะสถิติรวม กลุ่มที่เล็กกว่าเกณฑ์ถูกแทนด้วย "suppressed" และไม่มีข้อมูลรายบุคคล', 'The CSV contains aggregates only; small groups are marked "suppressed" and no individual rows are included.')}</Card>
      </Gate>
    </Page>
  );
}
