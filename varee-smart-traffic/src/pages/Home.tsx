import { Link } from 'react-router-dom';
import { Badge, Card, Page, Stat } from '../components/ui';
import { useData } from '../services/DataContext';
import { useSettings } from '../services/settingsStore';
import { useT } from '../services/i18n';
import { OFFICIAL } from '../config/defaults';
import { uniqueDates } from '../analytics/aggregate';

export default function Home() {
  const { t } = useT();
  const s = useSettings();
  const d = useData();
  const counts = d.mode === 'live' && d.status ? d.status.counts : { A: d.records.filter((r) => r.survey === 'A').length, B: d.records.filter((r) => r.survey === 'B').length, C: d.records.filter((r) => r.survey === 'C').length };
  const lastDate = d.mode === 'live' ? d.status?.lastDate : uniqueDates(d.records).slice(-1)[0];
  const inApp = s.forms.approved && d.mode === 'live';
  const open = inApp || (s.forms.approved && s.forms.form1Url);
  const objectives = [
    t('ทราบว่าการจราจรติดขัดรุนแรงที่สุดเมื่อใด', 'Find when congestion is most severe'),
    t('ทราบว่าวิธีเดินทางใดสร้างความต้องการรถมากที่สุด', 'Find which transport methods drive vehicle demand'),
    t('วัดความล่าช้า เวลารอรับ และจำนวนนักเรียนต่อคัน', 'Measure delays, waiting time and students per vehicle'),
    t('ประเมินว่านักเรียนปรับเวลาเดินทางได้เท่าใดและยอมรับแนวทางใด', 'Assess how many can adjust schedules and which solutions they accept'),
    t('ทดสอบแนวทางด้วยแบบจำลอง และประเมินก่อน-หลังเมื่อโรงเรียนอนุมัติ', 'Test solutions by simulation and evaluate before/after if the school approves'),
  ];
  return (
    <Page title="Varee Smart Traffic (VST)" subtitle={t('ระบบวิเคราะห์และแก้ไขปัญหาการจราจรโรงเรียนวารีเชียงใหม่ด้วยข้อมูลและเทคโนโลยี', 'Data-Driven Traffic Congestion Management System for Varee Chiangmai School')}>
      <Card className="bg-gradient-to-br from-brand-900 to-brand-600 text-white">
        <p className="max-w-3xl text-sm leading-relaxed text-brand-50">
          {t('โครงงานวิจัยและพัฒนาของนักเรียนระดับ ม.4 ที่ใช้ข้อมูลจริงจากนักเรียนผ่าน Google Forms เพื่อทำความเข้าใจสาเหตุการจราจรติดขัดหน้าโรงเรียน และเสนอแนวทางปรับพฤติกรรมการเดินทางที่ไม่ต้องใช้งบประมาณหรือการก่อสร้างขนาดใหญ่',
            'A Mathayom 4 student research project that uses real transportation data from students (via Google Forms) to understand why congestion occurs around the school and to propose low-cost behavioural improvements without major construction.')}
        </p>
        <div className="mt-4 flex flex-wrap gap-3">
          {inApp ? (
            <Link className="btn bg-white text-brand-900 hover:bg-brand-50" to="/collect/A">{t('เปิดแบบสอบถามนักเรียน', 'Open the student questionnaire')}</Link>
          ) : open ? (
            <a className="btn bg-white text-brand-900 hover:bg-brand-50" href={s.forms.form1Url} target="_blank" rel="noreferrer">{t('เปิดแบบสอบถามนักเรียน', 'Open the student questionnaire')}</a>
          ) : (
            <button className="btn bg-white/70 text-brand-900" disabled title={t('รอการอนุมัติจากโรงเรียน', 'Waiting for school approval')}>{t('เปิดแบบสอบถามนักเรียน', 'Open the student questionnaire')}</button>
          )}
          <Link className="btn border border-white/50 text-white hover:bg-white/10" to="/overview">{t('ดูภาพรวมการจราจร', 'View traffic overview')}</Link>
        </div>
        {!open && <p className="mt-2 text-xs text-brand-100">{t('แบบสอบถามจะเปิดให้นักเรียนหลังจากโรงเรียนอนุมัติและทีมงานตั้งค่าลิงก์แล้วเท่านั้น', 'The questionnaire opens to students only after school approval and once the team sets the link.')}</p>}
      </Card>

      <section>
        <h2 className="h2">{t('สถานะการเก็บข้อมูล', 'Data collection status')} {d.mode === 'demo' ? <Badge tone="purple">{t('สังเคราะห์', 'synthetic')}</Badge> : <Badge tone="green">{t('ข้อมูลจริง', 'real')}</Badge>}</h2>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <Stat label={t('แบบสำรวจพฤติกรรม (A)', 'Behaviour survey (A)')} value={counts.A} />
          <Stat label={t('บันทึกประจำวัน (B)', 'Daily logs (B)')} value={counts.B} />
          <Stat label={t('ประเมินหลังทดลอง (C)', 'Post-trial (C)')} value={counts.C} />
          <Stat label={t('วันที่ล่าสุดที่มีข้อมูล', 'Latest data date')} value={lastDate ?? '–'} />
        </div>
        <div className="mt-3 grid gap-3 md:grid-cols-3">
          <Card><div className="text-xs text-slate-500">{t('เป้าหมายกลุ่มตัวอย่าง', 'Sample target')}</div><div className="font-semibold">200–300 {t('คน (ม.1–ม.6)', 'respondents (M1–M6)')}</div></Card>
          <Card><div className="text-xs text-slate-500">{t('ช่วงสังเกตการณ์ (ปรับได้)', 'Observation windows (adjustable)')}</div><div className="font-semibold">{s.morningWindow.start}–{s.morningWindow.end} · {s.afternoonWindow.start}–{s.afternoonWindow.end}</div></Card>
          <Card><div className="text-xs text-slate-500">{t('การอนุมัติจากโรงเรียน', 'School approval')}</div><div className="font-semibold">{s.forms.approved ? <Badge tone="green">{t('อนุมัติแล้ว', 'Approved')}</Badge> : <Badge tone="orange">{t('รอการอนุมัติ', 'Pending')}</Badge>}</div></Card>
        </div>
      </section>

      <section className="grid gap-4 md:grid-cols-2">
        <Card><h2 className="h2">{t('วัตถุประสงค์', 'Objectives')}</h2><ul className="list-disc space-y-1 pl-5 text-sm">{objectives.map((o) => <li key={o}>{o}</li>)}</ul></Card>
        <Card>
          <h2 className="h2">{t('เกี่ยวกับโรงเรียนและข้อมูลที่ยืนยันแล้ว', 'About the school & verified information')}</h2>
          <p className="text-sm">{t('โรงเรียนวารีเชียงใหม่', 'Varee Chiangmai School')} — {OFFICIAL.address}</p>
          <p className="mt-2 text-sm text-slate-600">{t('ข้อมูลที่ยังไม่ได้ยืนยัน (ชื่อประตู ขนาดถนน ทิศทางการจราจร ความจุ จำนวนนักเรียน กฎจราจร) จะไม่ถูกสมมติ และต้องกรอกในหน้าผู้ดูแลหลังได้รับการยืนยันจากโรงเรียน', 'Unverified information (entrance names, road dimensions, traffic directions, capacity, student population, regulations) is never assumed and must be entered in Admin once confirmed by the school.')}</p>
          <div className="mt-2 flex gap-3 text-sm"><a className="underline text-brand-700" href={OFFICIAL.mapPage} target="_blank" rel="noreferrer">{t('แผนที่/ข้อมูลติดต่อทางการ', 'Official map & contact page')}</a><a className="underline text-brand-700" href={OFFICIAL.site} target="_blank" rel="noreferrer">varee.ac.th</a></div>
        </Card>
      </section>
      <Card><p className="text-xs text-slate-600">{t('ความเป็นส่วนตัว: แบบสำรวจไม่ระบุตัวตน ไม่เก็บชื่อ รหัสนักเรียน ที่อยู่ เบอร์โทร ทะเบียนรถ หรือพิกัด GPS หน้าสาธารณะแสดงเฉพาะสถิติรวม และซ่อนกลุ่มที่มีผู้ตอบน้อยมาก', 'Privacy: surveys are anonymous — no names, student IDs, addresses, phone numbers, licence plates or GPS. Public pages show aggregates only and hide very small groups.')}</p></Card>
    </Page>
  );
}
