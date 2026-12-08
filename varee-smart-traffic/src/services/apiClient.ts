import type { Settings, TrafficRecord, VehicleObservation } from '../types';

/** Public (bundled) URL of an Apps Script web app when the frontend is hosted elsewhere. Contains no secrets. */
export const API_URL: string = (import.meta.env.VITE_API_URL as string | undefined) ?? '';

interface GasRun { withSuccessHandler: (f: (s: string) => void) => GasRun; withFailureHandler: (f: (e: Error) => void) => GasRun; vstApi: (s: string) => void }
declare global { interface Window { google?: { script?: { run: GasRun } } } }

/** true when the page is served by Apps Script itself (HtmlService) – then google.script.run is injected. */
export const insideAppsScript = () => typeof window !== 'undefined' && !!window.google?.script?.run;
export const apiConfigured = () => insideAppsScript() || !!API_URL;

async function call<T>(action: string, token?: string, payload?: unknown): Promise<T> {
  const req = { action, token, payload };
  if (insideAppsScript()) {
    return new Promise<T>((resolve, reject) => {
      window.google!.script!.run
        .withSuccessHandler((s) => { const j = JSON.parse(s); j.error ? reject(new Error(j.error)) : resolve(j as T); })
        .withFailureHandler((e) => reject(new Error(e.message)))
        .vstApi(JSON.stringify(req));
    });
  }
  if (!API_URL) throw new Error('No API configured');
  // text/plain avoids a CORS pre-flight, which Apps Script web apps do not answer.
  const res = await fetch(API_URL, { method: 'POST', headers: { 'Content-Type': 'text/plain;charset=utf-8' }, body: JSON.stringify(req), redirect: 'follow' });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const json = await res.json();
  if (json.error) throw new Error(json.error);
  return json as T;
}

export interface PublicStatus {
  counts: { A: number; B: number; C: number }; lastDate: string | null;
  config?: { webAppUrl?: string; collectionOpen: boolean; morning: { start: string; end: string }; afternoon: { start: string; end: string }; intervalMin: number; areas: { key: string; label: string }[] };
}
export const fetchStatus = () => call<PublicStatus>('status');
export const apiPing = (token: string) => call<{ ok: true; role: string }>('ping', token);
export const apiRecords = (token: string) => call<{ records: TrafficRecord[]; fetchedAt: string }>('records', token);
export const apiGetSettings = (token: string) => call<{ settings: Partial<Settings> | null }>('getSettings', token);
export const apiSaveSettings = (token: string, settings: Settings) => call<{ ok: true }>('saveSettings', token, settings);
export const apiObservations = (token: string) => call<{ observations: VehicleObservation[] }>('getObservations', token);
export const apiAddObservation = (token: string, o: VehicleObservation) => call<{ ok: true }>('addObservation', token, o);
export const apiSync = (token: string) => call<{ ok: true; counts: Record<string, number>; rejected: number }>('sync', token);

/** Public submission (no token). The server accepts it only while collection is open. */
export const apiSubmit = (survey: string, answers: Record<string, unknown>) => call<{ ok: true }>('submit', undefined, { survey, answers });
