import type { Settings } from '../types';

/**
 * Default settings. Everything about the school that has NOT been verified is `null`/empty
 * and must be filled in by the project team (Administration → Settings).
 * Observation windows come from the original project worksheet and are adjustable.
 */
export const DEFAULT_SETTINGS: Settings = {
  lang: 'th',
  dataMode: 'demo',
  morningWindow: { start: '07:00', end: '08:00' },
  afternoonWindow: { start: '16:30', end: '17:30' },
  intervalMin: 15,
  suppressionK: 5,
  minSample: 30,
  targets: { delayPct: 20, peakPct: 15, dropoffPct: 20, satisfactionPct: 80 },
  thresholds: { peakShare: 0.3, lowOccupancy: 1.6, dropoffSec: 60, pickupWaitMin: 10, minFlexShare: 0.15 },
  school: { studentPopulation: null, servicePositions: null, verifiedNotes: '' },
  // Generic placeholders – replace with verified area names from the official school map.
  areas: [
    { key: 'area_front_road', label: 'ถนนหน้าโรงเรียน (ตรวจสอบชื่อ)' },
    { key: 'area_gate', label: 'บริเวณทางเข้า-ออกโรงเรียน (ตรวจสอบชื่อ)' },
    { key: 'area_dropoff', label: 'จุดรับ-ส่งนักเรียน (ตรวจสอบชื่อ)' },
    { key: 'area_junction', label: 'ทางแยกใกล้โรงเรียน (ตรวจสอบชื่อ)' },
    { key: 'area_unsure', label: 'ไม่แน่ใจ / อื่น ๆ' },
  ],
  forms: { form1Url: '', form2Url: '', form3Url: '', approved: false, approvalNote: '' },
  trialApproved: false,
  collectionDates: { start: '', end: '' },
};

export const OFFICIAL = {
  site: 'https://www.varee.ac.th/',
  mapPage: 'https://www.varee.ac.th/th/newweb/contact.php',
  address: '59 Moo 6, Mahidol Road, Nong Hoi, Mueang Chiang Mai, Chiang Mai 50000',
};

/** Demo-only assumptions (clearly synthetic – NOT facts about the school). */
export const DEMO_ASSUMPTIONS = { scale: 4, servicePositions: 10 };
