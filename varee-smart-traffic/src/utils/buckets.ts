import type { CauseKey, DropBucket, FlexKey, Grade, Method, SolutionKey, TimeBucket, UnusualKey } from '../types';

export const GRADES: Grade[] = ['M1', 'M2', 'M3', 'M4', 'M5', 'M6'];

/** Midpoint (minutes) used when converting a reported range to a number. */
export const TIME_BUCKETS: { key: TimeBucket; mid: number; th: string; en: string }[] = [
  { key: '0', mid: 0, th: 'ไม่ล่าช้า', en: 'No delay' },
  { key: '1-5', mid: 3, th: '1–5 นาที', en: '1–5 min' },
  { key: '6-10', mid: 8, th: '6–10 นาที', en: '6–10 min' },
  { key: '11-15', mid: 13, th: '11–15 นาที', en: '11–15 min' },
  { key: '16-20', mid: 18, th: '16–20 นาที', en: '16–20 min' },
  { key: '21-30', mid: 25, th: '21–30 นาที', en: '21–30 min' },
  { key: '30+', mid: 35, th: 'มากกว่า 30 นาที', en: '> 30 min' },
];
export const timeMid = (b?: TimeBucket) => TIME_BUCKETS.find((x) => x.key === b)?.mid;

export const DROP_BUCKETS: { key: DropBucket; mid: number; th: string; en: string }[] = [
  { key: 'lt30', mid: 15, th: 'น้อยกว่า 30 วินาที', en: '< 30 s' },
  { key: '30-60', mid: 45, th: '30–60 วินาที', en: '30–60 s' },
  { key: '60-120', mid: 90, th: '1–2 นาที', en: '1–2 min' },
  { key: '120-300', mid: 210, th: '2–5 นาที', en: '2–5 min' },
  { key: 'gt300', mid: 360, th: 'มากกว่า 5 นาที', en: '> 5 min' },
];
export const dropMid = (b?: DropBucket) => DROP_BUCKETS.find((x) => x.key === b)?.mid;

export const METHODS: { key: Method; th: string; en: string; vehicle: boolean }[] = [
  { key: 'walk', th: 'เดิน', en: 'Walk', vehicle: false },
  { key: 'bicycle', th: 'จักรยาน', en: 'Bicycle', vehicle: false },
  { key: 'motorcycle_self', th: 'ขี่จักรยานยนต์เอง', en: 'Ride own motorcycle', vehicle: false },
  { key: 'parent_car', th: 'ผู้ปกครองขับรถยนต์มาส่ง', en: 'Dropped off by car', vehicle: true },
  { key: 'parent_motorcycle', th: 'ผู้ปกครองขับจักรยานยนต์มาส่ง', en: 'Dropped off by motorcycle', vehicle: true },
  { key: 'private_van', th: 'รถตู้/รถรับส่งนักเรียน', en: 'School/private van', vehicle: true },
  { key: 'songthaew', th: 'รถสองแถว', en: 'Songthaew', vehicle: true },
  { key: 'public_transit', th: 'ขนส่งสาธารณะ', en: 'Public transit', vehicle: false },
  { key: 'taxi_app', th: 'แท็กซี่/แอปเรียกรถ', en: 'Taxi / ride-hailing', vehicle: true },
  { key: 'other', th: 'อื่น ๆ', en: 'Other', vehicle: false },
];
/** Methods whose vehicles stop at the school to drop off / pick up (counted as vehicle demand). */
export const isVehicleMethod = (m?: Method) => !!METHODS.find((x) => x.key === m)?.vehicle;

export const CAUSES: { key: CauseKey; th: string; en: string }[] = [
  { key: 'many_vehicles', th: 'จำนวนรถมากในช่วงเวลาเดียวกัน', en: 'Many vehicles at the same time' },
  { key: 'double_parking', th: 'จอดรถซ้อนคัน/จอดในจุดห้ามจอด', en: 'Double / illegal parking' },
  { key: 'narrow_road', th: 'ถนนหรือทางเข้าแคบ', en: 'Narrow road / entrance' },
  { key: 'slow_dropoff', th: 'ใช้เวลารับ-ส่งนักเรียนนาน', en: 'Slow drop-off' },
  { key: 'junction_signal', th: 'ทางแยก/สัญญาณไฟใกล้โรงเรียน', en: 'Nearby junction / signal' },
  { key: 'pickup_crowd', th: 'ผู้ปกครองรอรับหน้าโรงเรียนหนาแน่น', en: 'Crowd waiting for pickup' },
  { key: 'weather', th: 'สภาพอากาศ (เช่น ฝนตก)', en: 'Weather' },
  { key: 'events_roadworks', th: 'กิจกรรม/งานก่อสร้าง/อุบัติเหตุ', en: 'Events / roadworks / accident' },
  { key: 'other', th: 'อื่น ๆ', en: 'Other' },
];

export const FLEX: { key: FlexKey; th: string; en: string; minutes: number }[] = [
  { key: 'no', th: 'ปรับเวลาไม่ได้', en: 'Cannot change', minutes: 0 },
  { key: '15', th: 'ปรับได้ไม่เกิน 15 นาที', en: 'Up to 15 min', minutes: 15 },
  { key: '30', th: 'ปรับได้ไม่เกิน 30 นาที', en: 'Up to 30 min', minutes: 30 },
  { key: '45', th: 'ปรับได้มากกว่า 30 นาที', en: 'More than 30 min', minutes: 45 },
];

export const SOLUTIONS: { key: SolutionKey; th: string; en: string }[] = [
  { key: 'stagger_arrival', th: 'กระจายเวลามาถึงโรงเรียน (สมัครใจ)', en: 'Voluntary staggered arrival' },
  { key: 'shared_ride', th: 'เดินทางร่วมกัน (ได้รับความยินยอมจากผู้ปกครอง)', en: 'Voluntary shared rides' },
  { key: 'separate_zones', th: 'แยกจุดส่งสั้น ๆ ออกจากจุดรอ', en: 'Separate drop-off and waiting areas' },
  { key: 'pickup_coordination', th: 'ประสานเวลารับกลับบ้าน', en: 'Pickup coordination' },
  { key: 'stagger_dismissal', th: 'กระจายเวลาออกจากโรงเรียน (สมัครใจ)', en: 'Voluntary staggered departure' },
];

export const UNUSUAL: { key: UnusualKey; th: string; en: string }[] = [
  { key: 'none', th: 'ปกติ', en: 'Normal day' },
  { key: 'rain', th: 'ฝนตก', en: 'Rain' },
  { key: 'exam', th: 'มีการสอบ', en: 'Exam day' },
  { key: 'school_event', th: 'กิจกรรมพิเศษของโรงเรียน', en: 'School event' },
  { key: 'accident_roadworks', th: 'อุบัติเหตุ/ก่อสร้างบนถนน', en: 'Accident / roadworks' },
  { key: 'other', th: 'อื่น ๆ', en: 'Other' },
];

export const gradeLevel = (g?: Grade) => (g ? (['M1', 'M2', 'M3'].includes(g) ? 'M1–M3' : 'M4–M6') : undefined);
