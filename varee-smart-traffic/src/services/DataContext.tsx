import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react';
import type { TrafficRecord } from '../types';
import { demoRecords } from './demoData';
import { apiConfigured, apiRecords, apiPing, fetchStatus, type PublicStatus } from './apiClient';
import { getSettings, updateSettings, useSettings } from './settingsStore';

interface Ctx {
  records: TrafficRecord[];
  mode: 'demo' | 'live';
  loading: boolean;
  error?: string;
  authed: boolean;
  status?: PublicStatus;
  token: string;
  role?: 'member' | 'admin';
  signIn: (token: string) => Promise<boolean>;
  signOut: () => void;
  refresh: () => Promise<void>;
  lastSync?: string;
}
const C = createContext<Ctx>(null as never);
export const useData = () => useContext(C);

const TOKEN_KEY = 'vst.token'; // sessionStorage only – cleared when the tab closes
const ss = { get: (k: string) => { try { return sessionStorage.getItem(k) ?? ''; } catch { return ''; } }, set: (k: string, v: string) => { try { sessionStorage.setItem(k, v); } catch { /* blocked */ } }, del: (k: string) => { try { sessionStorage.removeItem(k); } catch { /* blocked */ } } };

export function DataProvider({ children }: { children: ReactNode }) {
  const s = useSettings();
  const mode: 'demo' | 'live' = s.dataMode === 'live' && apiConfigured() ? 'live' : 'demo';
  const [live, setLive] = useState<TrafficRecord[]>([]);
  const [token, setToken] = useState(() => ss.get(TOKEN_KEY));
  const [authed, setAuthed] = useState(false);
  const [role, setRole] = useState<'member' | 'admin'>();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string>();
  const [status, setStatus] = useState<PublicStatus>();
  const [lastSync, setLastSync] = useState<string>();

  const refresh = useCallback(async () => {
    if (mode !== 'live' || !token) return;
    setLoading(true); setError(undefined);
    try {
      const p = await apiPing(token);
      setRole(p.role === 'admin' ? 'admin' : 'member');
      const { records, fetchedAt } = await apiRecords(token);
      // Safety: synthetic records must never be mixed into live data.
      setLive(records.filter((r) => !r.synthetic));
      setLastSync(fetchedAt); setAuthed(true);
    } catch (e) { setError((e as Error).message); setAuthed(false); } finally { setLoading(false); }
  }, [mode, token]);

  useEffect(() => {
    if (mode !== 'live') return;
    fetchStatus().then((st) => {
      setStatus(st);
      // Server is the source of truth for public config and whether collection is open (students' devices have no local settings).
      if (st.config) updateSettings({ morningWindow: st.config.morning, afternoonWindow: st.config.afternoon, intervalMin: st.config.intervalMin, areas: st.config.areas, forms: { ...getSettings().forms, approved: st.config.collectionOpen } });
    }).catch(() => undefined);
  }, [mode]);
  useEffect(() => { void refresh(); }, [refresh]);

  const signIn = useCallback(async (t: string) => {
    try { const p = await apiPing(t); ss.set(TOKEN_KEY, t); setRole(p.role === 'admin' ? 'admin' : 'member'); setToken(t); setError(undefined); return true; }
    catch (e) { setError((e as Error).message); return false; }
  }, []);
  const signOut = useCallback(() => { ss.del(TOKEN_KEY); setToken(''); setAuthed(false); setRole(undefined); setLive([]); }, []);

  const value = useMemo<Ctx>(() => ({
    records: mode === 'demo' ? demoRecords() : live, mode, loading, error, authed: mode === 'demo' ? true : authed, role: mode === 'demo' ? 'admin' : role, status, token, signIn, signOut, refresh, lastSync,
  }), [mode, live, loading, error, authed, role, status, token, signIn, signOut, refresh, lastSync]);
  return <C.Provider value={value}>{children}</C.Provider>;
}
export { updateSettings };
