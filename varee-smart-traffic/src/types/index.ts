export type SurveyId = 'A' | 'B' | 'C';
export type Grade = 'M1' | 'M2' | 'M3' | 'M4' | 'M5' | 'M6';
export type Method =
  | 'walk' | 'bicycle' | 'motorcycle_self' | 'parent_car' | 'parent_motorcycle'
  | 'private_van' | 'songthaew' | 'public_transit' | 'taxi_app' | 'other';
export type TimeBucket = '0' | '1-5' | '6-10' | '11-15' | '16-20' | '21-30' | '30+';
export type DropBucket = 'lt30' | '30-60' | '60-120' | '120-300' | 'gt300';
export type CauseKey =
  | 'many_vehicles' | 'double_parking' | 'narrow_road' | 'slow_dropoff'
  | 'junction_signal' | 'pickup_crowd' | 'weather' | 'events_roadworks' | 'other';
export type SolutionKey =
  | 'stagger_arrival' | 'shared_ride' | 'separate_zones' | 'pickup_coordination' | 'stagger_dismissal';
export type FlexKey = 'no' | '15' | '30' | '45';
export type YesMaybeNo = 'yes' | 'maybe' | 'no';
export type UnusualKey = 'none' | 'rain' | 'exam' | 'school_event' | 'accident_roadworks' | 'other';
export type Session = 'morning' | 'afternoon';
export type DistanceKey = 'lt1' | '1-3' | '3-5' | '5-10' | 'gt10';
export type TravelKey = 'lt10' | '10-20' | '20-30' | '30-45' | 'gt45';
export type PlaceKey = 'inside_school' | 'at_gate' | 'side_street' | 'far_walk' | 'not_applicable';

/** One de-identified survey response (anonymous). Dates only – no timestamps, no identifiers. */
export interface TrafficRecord {
  id: string;
  survey: SurveyId;
  /** true only for generated demonstration records. Never mixed with real data. */
  synthetic: boolean;
  date: string; // YYYY-MM-DD
  grade?: Grade;
  method?: Method;
  pmMethod?: Method; // afternoon way home
  distance?: DistanceKey;
  travelTime?: TravelKey;
  dropoffPlace?: PlaceKey;
  session?: Session; // Survey B only
  arrivalSlot?: string; // 'before' | 'HH:MM' (interval start) | 'after'
  departureSlot?: string;
  morningDelay?: TimeBucket;
  afternoonDelay?: TimeBucket;
  pickupWait?: TimeBucket;
  occupancy?: number; // students of this school in the vehicle incl. respondent (5 = 5+)
  dropoffDuration?: DropBucket;
  severity?: 1 | 2 | 3 | 4 | 5;
  causes?: CauseKey[];
  area?: string; // key of a configurable congestion area
  flexArrival?: FlexKey;
  carpool?: YesMaybeNo;
  acceptance?: Partial<Record<SolutionKey, 1 | 2 | 3 | 4 | 5>>;
  unusual?: UnusualKey[];
  satisfaction?: 1 | 2 | 3 | 4 | 5; // Survey C
  solutionTried?: string; // Survey C
}

export interface VehicleObservation {
  id: string;
  date: string;
  period: Session;
  slot: string;
  vehicleCount: number;
  note?: string;
}

export interface TimeWindow { start: string; end: string }
export interface AreaDef { key: string; label: string }

export interface Settings {
  lang: 'th' | 'en';
  dataMode: 'demo' | 'live';
  morningWindow: TimeWindow;
  afternoonWindow: TimeWindow;
  intervalMin: number;
  suppressionK: number;
  minSample: number;
  targets: { delayPct: number; peakPct: number; dropoffPct: number; satisfactionPct: number };
  thresholds: { peakShare: number; lowOccupancy: number; dropoffSec: number; pickupWaitMin: number; minFlexShare: number };
  /** School facts: null = NOT VERIFIED yet. Never invented. */
  school: { studentPopulation: number | null; servicePositions: number | null; verifiedNotes: string };
  areas: AreaDef[];
  forms: { form1Url: string; form2Url: string; form3Url: string; approved: boolean; approvalNote: string };
  trialApproved: boolean;
  collectionDates: { start: string; end: string };
}

export interface Filters {
  grade: 'all' | Grade;
  date: 'all' | string;
  method: 'all' | Method;
  survey: 'all' | SurveyId;
}

export interface DistItem { key: string; label: string; count: number; pct: number; suppressed: boolean }
export interface MapZone { id: string; label: string; areaKey: string; x: number; y: number; radius: number }
