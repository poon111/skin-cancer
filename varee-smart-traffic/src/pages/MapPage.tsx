import { useEffect, useMemo, useRef, useState } from 'react';
import L from 'leaflet';
import { Badge, Card, COLORS, Page, severityColor } from '../components/ui';
import { Gate } from '../components/Gate';
import { areaSeverity } from '../analytics/aggregate';
import { useData } from '../services/DataContext';
import { setMapImage, setZones, useMapImage, useSettings, useZones } from '../services/settingsStore';
import { useT } from '../services/i18n';
import { OFFICIAL } from '../config/defaults';
import type { MapZone } from '../types';

const W = 1000, H = 650;

export default function MapPage() {
  const { t } = useT();
  const s = useSettings();
  const d = useData();
  const zones = useZones();
  const img = useMapImage();
  const [edit, setEdit] = useState(false);
  const [draft, setDraft] = useState({ label: '', areaKey: s.areas[0]?.key ?? '', radius: 40 });
  const [size, setSize] = useState({ w: W, h: H });
  const host = useRef<HTMLDivElement>(null);
  const map = useRef<L.Map | null>(null);
  const layer = useRef<L.LayerGroup | null>(null);
  const baseline = useMemo(() => d.records.filter((r) => r.survey === 'A' || r.survey === 'C'), [d.records]);
  const sev = useMemo(() => areaSeverity(baseline, s.suppressionK), [baseline, s.suppressionK]);
  const isAdmin = d.role === 'admin';
  const stateRef = useRef({ edit, draft, zones, size });
  stateRef.current = { edit, draft, zones, size };

  useEffect(() => {
    if (!img) { setSize({ w: W, h: H }); return; }
    const im = new Image();
    im.onload = () => setSize({ w: im.naturalWidth, h: im.naturalHeight });
    im.src = img;
  }, [img]);

  useEffect(() => {
    if (!host.current) return;
    const m = L.map(host.current, { crs: L.CRS.Simple, minZoom: -3, maxZoom: 2, attributionControl: false });
    map.current = m; layer.current = L.layerGroup().addTo(m);
    m.on('click', (e: L.LeafletMouseEvent) => {
      const { edit: ed, draft: dr, zones: zs } = stateRef.current;
      if (!ed || !dr.label.trim()) return;
      const z: MapZone = { id: `z${Date.now()}`, label: dr.label.trim(), areaKey: dr.areaKey, x: Math.round(e.latlng.lng), y: Math.round(e.latlng.lat), radius: dr.radius };
      setZones([...zs, z]);
    });
    return () => { m.remove(); map.current = null; };
  }, []);

  useEffect(() => {
    const m = map.current, g = layer.current;
    if (!m || !g) return;
    g.clearLayers();
    const bounds: L.LatLngBoundsExpression = [[0, 0], [size.h, size.w]];
    if (img) L.imageOverlay(img, bounds).addTo(g);
    else {
      L.rectangle(bounds, { color: '#cbd5e1', weight: 1, fillColor: '#f1f5f9', fillOpacity: 1 }).addTo(g);
      for (let x = 100; x < size.w; x += 100) L.polyline([[0, x], [size.h, x]], { color: '#e2e8f0', weight: 1 }).addTo(g);
      for (let y = 100; y < size.h; y += 100) L.polyline([[y, 0], [y, size.w]], { color: '#e2e8f0', weight: 1 }).addTo(g);
    }
    for (const z of zones) {
      const a = sev[z.areaKey];
      const color = severityColor(a?.meanSeverity);
      const c = L.circle([z.y, z.x], { radius: z.radius, color, weight: 2, fillColor: color, fillOpacity: 0.35 }).addTo(g);
      c.bindTooltip(`${z.label}: ${a?.meanSeverity !== undefined ? `${a.meanSeverity.toFixed(1)}/5 (n=${a.n})` : t('ข้อมูลไม่เพียงพอ/ถูกซ่อน', 'insufficient / hidden')}`);
      if (edit) c.on('click', (ev) => { L.DomEvent.stopPropagation(ev); setZones(stateRef.current.zones.filter((q) => q.id !== z.id)); });
    }
    m.setMaxBounds(L.latLngBounds(bounds).pad(0.3));
    m.fitBounds(bounds);
  }, [img, zones, sev, size, edit, t]);

  const upload = (f?: File) => {
    if (!f) return;
    const r = new FileReader();
    r.onload = () => setMapImage(String(r.result));
    r.readAsDataURL(f);
  };

  return (
    <Page title={t('แผนที่การจราจร', 'Traffic Map')} subtitle={t('แสดงระดับความติดขัดรวมตามบริเวณ จากแบบสำรวจนักเรียน ไม่ใช่การจราจรสด และไม่แสดงตำแหน่งรายบุคคล', 'Aggregate congestion by general area from student surveys. Not live traffic; no individual locations.')}>
      <Gate>
        <Card className="border-amber-300 bg-amber-50 text-sm">
          {t('ใช้แผนที่ทางการของโรงเรียนเป็นแหล่งอ้างอิง ระบบนี้ไม่ได้แนบแผนที่หรือเส้นทางจราจรที่ไม่ได้ยืนยัน ผู้ดูแลต้องอัปโหลดภาพแผนที่ที่โรงเรียนอนุญาต แล้ววางโซนกว้าง ๆ เอง ',
            'The official school map is the reference. No unverified map or traffic route is bundled: an administrator uploads a school-approved map image and places general zones. ')}
          <a className="underline" href={OFFICIAL.mapPage} target="_blank" rel="noreferrer">{OFFICIAL.mapPage}</a>
        </Card>
        <div className="grid gap-4 lg:grid-cols-3">
          <div className="lg:col-span-2">
            <div ref={host} className="h-[26rem] w-full rounded-xl border border-slate-300 bg-slate-100 md:h-[34rem]" data-testid="map" aria-label="map" />
            {!img && <p className="mt-2 text-xs text-slate-500">{t('ยังไม่ได้อัปโหลดแผนที่ — แสดงตารางเปล่า', 'No map image uploaded yet — showing a blank grid.')}</p>}
          </div>
          <div className="space-y-3">
            <Card>
              <h3 className="h2">{t('ความรุนแรงเฉลี่ยตามบริเวณ (1–5)', 'Mean severity by area (1–5)')}</h3>
              <ul className="space-y-2 text-sm" data-testid="area-list">
                {s.areas.map((a) => {
                  const v = sev[a.key];
                  return (
                    <li key={a.key} className="flex items-center justify-between gap-2">
                      <span>{a.label}</span>
                      {v?.meanSeverity !== undefined ? <span className="rounded px-2 py-0.5 text-xs font-bold text-white" style={{ background: severityColor(v.meanSeverity) }}>{v.meanSeverity.toFixed(1)} · n={v.n}</span> : <Badge tone="grey">{t('ข้อมูลน้อย', 'too few')}</Badge>}
                    </li>
                  );
                })}
              </ul>
              <div className="mt-3 flex items-center gap-3 text-xs text-slate-600">
                <span><i className="mr-1 inline-block h-2 w-2 rounded-full" style={{ background: COLORS.ok }} />{t('ต่ำ', 'low')}</span>
                <span><i className="mr-1 inline-block h-2 w-2 rounded-full" style={{ background: COLORS.warn }} />{t('ปานกลาง', 'moderate')}</span>
                <span><i className="mr-1 inline-block h-2 w-2 rounded-full" style={{ background: COLORS.bad }} />{t('รุนแรง', 'severe')}</span>
              </div>
              <p className="mt-2 text-xs text-slate-500">{t('ค่าประมาณจากแบบสำรวจ ไม่ใช่ข้อมูลจราจรสด', 'Survey-based estimate — not live traffic.')}</p>
            </Card>
            {isAdmin ? (
              <Card>
                <h3 className="h2">{t('ตั้งค่าโซน (ผู้ดูแล)', 'Configure zones (admin)')}</h3>
                <label className="label" htmlFor="mapfile">{t('อัปโหลดภาพแผนที่ที่โรงเรียนอนุญาต', 'Upload school-approved map image')}</label>
                <input id="mapfile" type="file" accept="image/*" onChange={(e) => upload(e.target.files?.[0])} className="text-xs" />
                {img && <button className="btn btn-secondary mt-2" onClick={() => setMapImage(null)}>{t('ลบภาพแผนที่', 'Remove image')}</button>}
                <hr className="my-3" />
                <label className="label">{t('ชื่อโซน (ใช้ชื่อที่ยืนยันแล้ว)', 'Zone label (use verified names)')}</label>
                <input className="input" value={draft.label} onChange={(e) => setDraft({ ...draft, label: e.target.value })} />
                <label className="label mt-2">{t('เชื่อมกับบริเวณในแบบสำรวจ', 'Linked survey area')}</label>
                <select className="input" value={draft.areaKey} onChange={(e) => setDraft({ ...draft, areaKey: e.target.value })}>{s.areas.map((a) => <option key={a.key} value={a.key}>{a.label}</option>)}</select>
                <label className="label mt-2">{t('รัศมี', 'Radius')} ({draft.radius})</label>
                <input type="range" min={15} max={150} value={draft.radius} onChange={(e) => setDraft({ ...draft, radius: +e.target.value })} className="w-full" />
                <button className={`btn mt-2 w-full ${edit ? 'btn-primary' : 'btn-secondary'}`} onClick={() => setEdit(!edit)} disabled={!draft.label.trim()}>{edit ? t('คลิกบนแผนที่เพื่อวางโซน (คลิกโซนเพื่อลบ) — กดเพื่อหยุด', 'Click map to place (click a zone to delete) — tap to stop') : t('เริ่มวางโซน', 'Start placing zones')}</button>
                <p className="mt-2 text-xs text-slate-500">{zones.length} {t('โซนถูกบันทึกในเบราว์เซอร์นี้', 'zone(s) saved in this browser')}</p>
              </Card>
            ) : (
              <Card><p className="text-sm text-slate-600">{t('เฉพาะผู้ดูแลที่ได้รับอนุญาตเท่านั้นที่ตั้งค่าโซนได้', 'Only authorised administrators can configure zones.')}</p></Card>
            )}
          </div>
        </div>
      </Gate>
    </Page>
  );
}
