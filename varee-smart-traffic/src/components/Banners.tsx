import { useData } from '../services/DataContext';
import { useT } from '../services/i18n';

export function DemoBanner() {
  const { mode } = useData();
  const { t } = useT();
  if (mode !== 'demo') return null;
  return (
    <div role="status" className="border-b border-violet-300 bg-violet-100 px-4 py-2 text-center text-xs font-semibold text-violet-900" data-testid="demo-banner">
      {t('โหมดสาธิต: ข้อมูลทั้งหมดเป็นข้อมูลสังเคราะห์ที่สร้างขึ้น ไม่ใช่ผลสำรวจจริงของโรงเรียนวารีเชียงใหม่', 'DEMO MODE: all data are synthetic, generated for demonstration — not real survey results from Varee Chiangmai School.')}
    </div>
  );
}

export function SimulatedBadge() {
  const { t } = useT();
  return <span className="rounded-full bg-violet-100 px-2 py-0.5 text-xs font-bold text-violet-800">{t('ผลจำลอง (ไม่ใช่ผลวัดจริง)', 'SIMULATED (not measured)')}</span>;
}
export function MeasuredBadge() {
  const { t, lang } = useT();
  void lang;
  return <span className="rounded-full bg-brand-100 px-2 py-0.5 text-xs font-bold text-brand-800">{t('ผลจากข้อมูลสำรวจ', 'FROM SURVEY DATA')}</span>;
}
