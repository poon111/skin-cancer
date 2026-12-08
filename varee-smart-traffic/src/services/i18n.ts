import { useSettings, updateSettings } from './settingsStore';

export function useT() {
  const s = useSettings();
  const lang = s.lang;
  const t = (th: string, en: string) => (lang === 'th' ? th : en);
  return { t, lang, setLang: (l: 'th' | 'en') => updateSettings({ lang: l }) };
}
