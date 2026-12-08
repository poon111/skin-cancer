import type { Filters, Grade, Method, SurveyId } from '../types';
import { GRADES, METHODS } from '../utils/buckets';
import { useT } from '../services/i18n';

export function FilterBar({ value, onChange, dates, onReset }: { value: Filters; onChange: (f: Filters) => void; dates: string[]; onReset: () => void }) {
  const { t, lang } = useT();
  const set = (p: Partial<Filters>) => onChange({ ...value, ...p });
  return (
    <div className="card grid grid-cols-2 gap-3 md:grid-cols-5" data-testid="filters">
      <div>
        <label className="label">{t('ระดับชั้น', 'Grade')}</label>
        <select className="input" value={value.grade} onChange={(e) => set({ grade: e.target.value as Grade | 'all' })} aria-label="grade">
          <option value="all">{t('ทั้งหมด', 'All')}</option>
          {GRADES.map((g) => <option key={g} value={g}>{g.replace('M', 'ม.')}</option>)}
        </select>
      </div>
      <div>
        <label className="label">{t('วันที่', 'Date')}</label>
        <select className="input" value={value.date} onChange={(e) => set({ date: e.target.value })} aria-label="date">
          <option value="all">{t('ทั้งหมด', 'All')}</option>
          {dates.map((d) => <option key={d} value={d}>{d}</option>)}
        </select>
      </div>
      <div>
        <label className="label">{t('วิธีเดินทาง', 'Transport method')}</label>
        <select className="input" value={value.method} onChange={(e) => set({ method: e.target.value as Method | 'all' })} aria-label="method">
          <option value="all">{t('ทั้งหมด', 'All')}</option>
          {METHODS.map((m) => <option key={m.key} value={m.key}>{m[lang]}</option>)}
        </select>
      </div>
      <div>
        <label className="label">{t('ช่วงการสำรวจ', 'Survey phase')}</label>
        <select className="input" value={value.survey} onChange={(e) => set({ survey: e.target.value as SurveyId | 'all' })} aria-label="survey">
          <option value="all">{t('ทั้งหมด', 'All')}</option>
          <option value="A">{t('A: พื้นฐาน (ก่อนทดลอง)', 'A: Baseline')}</option>
          <option value="B">{t('B: บันทึกประจำวัน', 'B: Daily log')}</option>
          <option value="C">{t('C: หลังทดลอง', 'C: Post-trial')}</option>
        </select>
      </div>
      <div className="flex items-end"><button className="btn btn-secondary w-full" onClick={onReset}>{t('ล้างตัวกรอง', 'Reset')}</button></div>
    </div>
  );
}
