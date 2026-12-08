import { NavLink, Outlet } from 'react-router-dom';
import { useState } from 'react';
import { useT } from '../services/i18n';
import { DemoBanner } from './Banners';
import { OFFICIAL } from '../config/defaults';

const NAV: [string, string, string][] = [
  ['/', 'หน้าแรก', 'Home'], ['/overview', 'ภาพรวมการจราจร', 'Overview'], ['/analytics', 'วิเคราะห์เชิงลึก', 'Analytics'],
  ['/map', 'แผนที่', 'Map'], ['/simulation', 'จำลองสถานการณ์', 'Simulation'], ['/recommendations', 'ข้อเสนอแนะ', 'Recommendations'],
  ['/evaluation', 'ก่อน-หลัง', 'Before/After'], ['/report', 'รายงาน', 'Report'], ['/admin', 'ผู้ดูแล', 'Admin'],
];

export default function Layout() {
  const { t, lang, setLang } = useT();
  const [open, setOpen] = useState(false);
  return (
    <div className="flex min-h-screen flex-col">
      <DemoBanner />
      <nav className="sticky top-0 z-[1000] border-b border-brand-800 bg-brand-900 text-white no-print" aria-label="main">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-2 px-4 py-2">
          <NavLink to="/" className="flex items-center gap-2 font-bold" onClick={() => setOpen(false)}>
            <span className="grid h-8 w-8 place-items-center rounded-lg bg-white text-sm font-black text-brand-900">VST</span>
            <span className="hidden sm:inline">Varee Smart Traffic</span>
          </NavLink>
          <div className="hidden flex-wrap items-center gap-1 lg:flex">
            {NAV.map(([to, th, en]) => (
              <NavLink key={to} to={to} end={to === '/'} className={({ isActive }) => `rounded-md px-2.5 py-1.5 text-sm ${isActive ? 'bg-white text-brand-900 font-semibold' : 'text-brand-100 hover:bg-brand-800'}`}>{t(th, en)}</NavLink>
            ))}
          </div>
          <div className="flex items-center gap-2">
            <button className="rounded-md border border-brand-200/40 px-2 py-1 text-xs hover:bg-brand-800" onClick={() => setLang(lang === 'th' ? 'en' : 'th')} aria-label="language">{lang === 'th' ? 'EN' : 'ไทย'}</button>
            <button className="rounded-md border border-brand-200/40 px-2 py-1 text-sm lg:hidden" onClick={() => setOpen(!open)} aria-expanded={open} aria-label="menu">☰</button>
          </div>
        </div>
        {open && (
          <div className="grid grid-cols-2 gap-1 border-t border-brand-800 p-3 lg:hidden">
            {NAV.map(([to, th, en]) => (
              <NavLink key={to} to={to} end={to === '/'} onClick={() => setOpen(false)} className={({ isActive }) => `rounded-md px-3 py-2 text-sm ${isActive ? 'bg-white text-brand-900 font-semibold' : 'text-brand-100 hover:bg-brand-800'}`}>{t(th, en)}</NavLink>
            ))}
          </div>
        )}
      </nav>
      <div className="border-b border-amber-200 bg-amber-50 px-4 py-1.5 text-center text-xs text-amber-900 no-print">
        {t('โครงงานวิจัยและพัฒนาของนักเรียน ไม่ใช่บริการควบคุมการจราจรอย่างเป็นทางการของโรงเรียน', 'Student research project — not an official school traffic-control service.')}
      </div>
      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6"><Outlet /></main>
      <footer className="border-t border-slate-200 bg-white px-4 py-4 text-center text-xs text-slate-500">
        Varee Smart Traffic · {t('โครงงานนักเรียนระดับมัธยมศึกษาปีที่ 4', 'Mathayom 4 student project')} ·{' '}
        <a className="underline" href={OFFICIAL.site} target="_blank" rel="noreferrer">varee.ac.th</a>
      </footer>
    </div>
  );
}
