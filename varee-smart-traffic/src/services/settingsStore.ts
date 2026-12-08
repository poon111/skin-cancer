import { useSyncExternalStore } from 'react';
import './apiClient';
import { DEFAULT_SETTINGS } from '../config/defaults';
import type { MapZone, Settings, VehicleObservation } from '../types';

const KEY = 'vst.settings.v1';
const OBS_KEY = 'vst.observations.v1';
const ZONES_KEY = 'vst.zones.v1';
const MAP_KEY = 'vst.mapimage.v1';

const hasLS = () => { try { return typeof localStorage !== 'undefined' && !!localStorage; } catch { return false; } };
const load = <T,>(k: string, fallback: T): T => {
  if (!hasLS()) return fallback;
  try { const s = localStorage.getItem(k); return s ? (JSON.parse(s) as T) : fallback; } catch { return fallback; }
};
const save = (k: string, v: unknown) => { if (hasLS()) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* quota */ } } };

function merge(base: Settings, over: Partial<Settings>): Settings {
  return {
    ...base, ...over,
    morningWindow: { ...base.morningWindow, ...over.morningWindow },
    afternoonWindow: { ...base.afternoonWindow, ...over.afternoonWindow },
    targets: { ...base.targets, ...over.targets },
    thresholds: { ...base.thresholds, ...over.thresholds },
    school: { ...base.school, ...over.school },
    forms: { ...base.forms, ...over.forms },
    collectionDates: { ...base.collectionDates, ...over.collectionDates },
    areas: over.areas ?? base.areas,
  };
}

const gasDefault: Partial<Settings> = typeof window !== 'undefined' && window.google?.script?.run ? { dataMode: 'live' } : {};
let settings: Settings = merge(merge(DEFAULT_SETTINGS, gasDefault), load<Partial<Settings>>(KEY, {}));
let observations: VehicleObservation[] = load(OBS_KEY, []);
let zones: MapZone[] = load(ZONES_KEY, []);
const subs = new Set<() => void>();
const emit = () => subs.forEach((f) => f());
const subscribe = (f: () => void) => { subs.add(f); return () => subs.delete(f); };

export const getSettings = () => settings;
export function updateSettings(patch: Partial<Settings>) {
  settings = merge(settings, patch);
  save(KEY, settings);
  emit();
}
export function resetSettings() { settings = DEFAULT_SETTINGS; save(KEY, settings); emit(); }
export const useSettings = () => useSyncExternalStore(subscribe, getSettings);

export const getObservations = () => observations;
export const addObservation = (o: VehicleObservation) => { observations = [...observations, o]; save(OBS_KEY, observations); emit(); };
export const removeObservation = (id: string) => { observations = observations.filter((o) => o.id !== id); save(OBS_KEY, observations); emit(); };
export const setObservations = (os: VehicleObservation[]) => { observations = os; save(OBS_KEY, os); emit(); };
export const useObservations = () => useSyncExternalStore(subscribe, getObservations);

export const getZones = () => zones;
export const setZones = (z: MapZone[]) => { zones = z; save(ZONES_KEY, z); emit(); };
export const useZones = () => useSyncExternalStore(subscribe, getZones);

export const getMapImage = (): string | null => (hasLS() ? localStorage.getItem(MAP_KEY) : null);
export const setMapImage = (dataUrl: string | null) => {
  if (!hasLS()) return;
  if (dataUrl) localStorage.setItem(MAP_KEY, dataUrl); else localStorage.removeItem(MAP_KEY);
  emit();
};
export const useMapImage = () => useSyncExternalStore(subscribe, () => getMapImage());
