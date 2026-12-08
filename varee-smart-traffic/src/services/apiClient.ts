import type { Settings, TrafficRecord, VehicleObservation } from '../types';

/** Public (bundled) URL of the Google Apps Script web app. Contains no secrets. */
export const API_URL: string = (import.meta.env.VITE_API_URL as string | undefined) ?? '';
export const apiConfigured = () => !!API_URL;

async function call<T>(action: string, token?: string, payload?: unknown): Promise<T> {
  if (!API_URL) throw new Error('VITE_API_URL is not configured');
  // text/plain avoids a CORS pre-flight, which Apps Script web apps do not answer.
  const res = await fetch(API_URL, { method: 'POST', headers: { 'Content-Type': 'text/plain;charset=utf-8' }, body: JSON.stringify({ action, token, payload }), redirect: 'follow' });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const json = await res.json();
  if (json.error) throw new Error(json.error);
  return json as T;
}

export interface PublicStatus { counts: { A: number; B: number; C: number }; lastDate: string | null }
export const fetchStatus = () => fetch(`${API_URL}?action=status`).then((r) => r.json() as Promise<PublicStatus>);
export const apiPing = (token: string) => call<{ ok: true; role: string }>('ping', token);
export const apiRecords = (token: string) => call<{ records: TrafficRecord[]; fetchedAt: string }>('records', token);
export const apiGetSettings = (token: string) => call<{ settings: Partial<Settings> | null }>('getSettings', token);
export const apiSaveSettings = (token: string, settings: Settings) => call<{ ok: true }>('saveSettings', token, settings);
export const apiObservations = (token: string) => call<{ observations: VehicleObservation[] }>('getObservations', token);
export const apiAddObservation = (token: string, o: VehicleObservation) => call<{ ok: true }>('addObservation', token, o);
export const apiSync = (token: string) => call<{ ok: true; counts: Record<string, number>; rejected: number }>('sync', token);

/** Public submission (no token). The server accepts it only while collection is open. */
export async function apiSubmit(survey: string, answers: Record<string, unknown>) {
  if (!API_URL) throw new Error('VITE_API_URL is not configured');
  const res = await fetch(API_URL, { method: 'POST', headers: { 'Content-Type': 'text/plain;charset=utf-8' }, body: JSON.stringify({ action: 'submit', payload: { survey, answers } }), redirect: 'follow' });
  const json = await res.json();
  if (json.error) throw new Error(json.error);
  return json as { ok: true };
}
