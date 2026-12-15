// Dashboard: live feed, depth heatmap, navigation HUD, bird's-eye heatmap, Three.js point cloud.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const $ = (id) => document.getElementById(id);
let settings = {};
let lastScene = null;
let colorMode = 'rgb';

/* ------------------------------------------------------------------ websocket */
let ws;
function connect() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws/dashboard`);
  ws.onopen = () => setChip('ws-chip', 'WS: connected', true);
  ws.onclose = () => { setChip('ws-chip', 'WS: reconnecting', false); setTimeout(connect, 1500); };
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === 'hello') { settings = msg.settings; syncControls(); $('src-chip').textContent = 'SOURCE: ' + msg.source; $('src-kind').value = msg.source; }
    else if (msg.type === 'frame') onFrame(msg);
  };
}
function setChip(id, text, ok) { const c = $(id); c.textContent = text; c.className = 'chip ' + (ok ? 'ok' : 'bad'); }

/* ------------------------------------------------------------------ frame handler */
function onFrame(m) {
  const failsafe = m.status === 'FAILSAFE';
  $('failsafe').classList.toggle('hidden', !failsafe);
  if (failsafe) $('failsafe').textContent = '⚠ FAIL-SAFE: HOLD / STOP — ' + m.reason;
  document.querySelectorAll('.media').forEach((el) => el.classList.toggle('stale', failsafe));

  if (!failsafe) {
    $('feed').src = 'data:image/jpeg;base64,' + m.frame_jpeg;
    $('depth').src = 'data:image/jpeg;base64,' + m.depth_jpeg;
    $('feed-ph').classList.add('hidden');
  }
  renderNav(m.nav);
  renderTable(m.obstacles);
  renderPerf(m.telemetry);
  if (m.scene) { lastScene = m.scene; renderScene(m.scene); drawBEV(m.scene, m.nav); }
}

/* ------------------------------------------------------------------ navigation panel */
function renderNav(nav) {
  for (const z of nav.zones) {
    const el = $('z-' + z.name);
    el.className = 'zone ' + z.status;
    el.querySelector('b').textContent = z.status;
    el.querySelector('small').textContent = z.clearance_m == null ? '' : `${z.clearance_m.toFixed(1)} m · ${z.cause}`;
  }
  const b = $('nav-banner');
  b.textContent = nav.banner;
  b.className = 'banner ' + (nav.action === 'HOLD' ? 'hold' : nav.action === 'CLIMB_OR_CLEAR' ? 'climb' : nav.action.startsWith('STEER') ? 'steer' : '');
  $('k-speed').textContent = nav.speed_mps.toFixed(1) + ' m/s';
  $('k-risk').textContent = nav.risk; $('k-risk').className = 'risk-' + nav.risk;
  $('k-yaw').textContent = (nav.steer_deg >= 0 ? '+' : '') + nav.steer_deg.toFixed(1) + '°';
  $('nav-msg').textContent = nav.message;
}

function renderTable(obs) {
  const rows = obs.map((o) => {
    const risk = o.distance_m < (settings.safety_distance_m ?? 1) ? 'HIGH' : o.distance_m < (settings.warn_distance_m ?? 2) ? 'MED' : 'LOW';
    const star = o.truncated ? '*' : '';
    return `<tr class="${risk}"><td>#${String(o.id).padStart(2, '0')} ${o.label}</td><td>${o.width_m.toFixed(2)} m${star}</td>` +
      `<td>${o.height_m.toFixed(2)} m${star}</td><td>${o.distance_m.toFixed(1)} m</td><td>${o.bearing_deg.toFixed(0)}° · ${o.zones.map((z) => z[0]).join('/')}</td></tr>`;
  });
  document.querySelector('#obs tbody').innerHTML = rows.join('') || '<tr><td colspan="5" class="hint">no obstacles detected</td></tr>';
}

function renderPerf(t) {
  const st = t.stage_ms ? Object.entries(t.stage_ms).map(([k, v]) => `${k} ${v}`).join(' · ') : '–';
  $('perf').innerHTML =
    `<div>FPS <b>${t.fps}</b> · Latency <b>${t.latency_ms} ms</b></div><div>Stages (ms): <b>${st}</b></div>` +
    `<div>Detector: <b>${t.detector}</b></div><div>Depth: <b>${t.depth_backend}</b></div>`;
  if (t.depth_scale != null) $('v-scale').textContent = Number(t.depth_scale).toFixed(3);
}

/* ------------------------------------------------------------------ bird's-eye view */
function drawBEV(scene, nav) {
  const cv = $('bev'), r = cv.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  cv.width = r.width * dpr; cv.height = r.height * dpr;
  const g = cv.getContext('2d'); g.scale(dpr, dpr);
  const W = r.width, H = r.height, bev = scene.bev;
  const px = (x) => ((x + bev.half) / (2 * bev.half)) * W;
  const py = (z) => H - (z / bev.max_z) * (H - 14);
  g.fillStyle = '#05080f'; g.fillRect(0, 0, W, H);

  const data = b64ToBytes(bev.data);
  const cw = W / bev.nx, ch = (H - 14) / bev.nz;
  for (let iz = 0; iz < bev.nz; iz++) for (let ix = 0; ix < bev.nx; ix++) {
    const v = data[iz * bev.nx + ix]; if (!v) continue;
    const prox = 1 - (iz * bev.cell) / bev.max_z;
    const risk = Math.min(1, (v / 255) * 2) * (0.35 + 0.65 * prox);
    g.fillStyle = `hsla(${60 - 60 * risk}, 100%, 50%, ${0.25 + 0.7 * risk})`;
    g.fillRect(ix * cw, H - (iz + 1) * ch, cw + 0.5, ch + 0.5);
  }
  g.strokeStyle = '#1b2a47'; g.lineWidth = 1; g.fillStyle = '#4b5d7e'; g.font = '10px sans-serif';
  for (let z = 1; z <= bev.max_z; z++) { g.beginPath(); g.moveTo(0, py(z)); g.lineTo(W, py(z)); g.stroke(); g.fillText(z + ' m', 3, py(z) - 2); }

  // safety / warning rings and zone wedges around the drone
  const ox = px(0), oy = py(0);
  const ring = (d, col) => { g.strokeStyle = col; g.setLineDash([5, 4]); g.beginPath();
    g.ellipse(ox, oy, d / (2 * bev.half) * W, d / bev.max_z * (H - 14), 0, Math.PI, 2 * Math.PI); g.stroke(); g.setLineDash([]); };
  ring(settings.safety_distance_m ?? 1, '#ff4d4d'); ring(settings.warn_distance_m ?? 2, '#ffb020');
  const tanH = Math.tan(((settings.hfov_deg ?? 66) / 2) * Math.PI / 180);
  g.strokeStyle = '#3a4d70';
  for (const f of [0.33, 0.67]) { const a = (f - 0.5) * 2 * tanH; g.beginPath(); g.moveTo(ox, oy); g.lineTo(px(a * bev.max_z), py(bev.max_z)); g.stroke(); }

  for (const b of scene.boxes) {            // footprints
    const [cx, , cz] = b.center, [w, , d] = b.size;
    g.strokeStyle = b.risk === 'HIGH' ? '#ff4d4d' : b.risk === 'MED' ? '#ffb020' : '#38d27a'; g.lineWidth = 2;
    g.strokeRect(px(cx - w / 2), py(cz + d / 2), (w / (2 * bev.half)) * W, (d / bev.max_z) * (H - 14));
    g.fillStyle = g.strokeStyle; g.fillText('#' + b.id, px(cx) - 6, py(cz + d / 2) - 3);
  }
  g.lineWidth = 2; g.strokeStyle = '#4aa8ff'; g.beginPath();     // planned path
  scene.path.forEach(([x, , z], i) => (i ? g.lineTo(px(x), py(z)) : g.moveTo(px(x), py(z)))); g.stroke();
  g.fillStyle = '#4aa8ff'; g.beginPath(); g.moveTo(ox, oy - 12); g.lineTo(ox - 8, oy + 2); g.lineTo(ox + 8, oy + 2); g.fill();
  const [gx, , gz] = scene.goal;
  if (gz <= bev.max_z && Math.abs(gx) <= bev.half) { g.fillStyle = '#38d27a'; g.beginPath(); g.arc(px(gx), py(gz), 5, 0, 7); g.fill(); }
}

/* ------------------------------------------------------------------ Three.js */
const host = $('three');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio || 1);
host.appendChild(renderer.domElement);
const scene3 = new THREE.Scene(); scene3.background = new THREE.Color(0x05080f);
const cam = new THREE.PerspectiveCamera(55, 4 / 3, 0.05, 60);
cam.position.set(0, 2.6, 3.2);
const controls = new OrbitControls(cam, renderer.domElement);
controls.target.set(0, 0.8, -3); controls.update();
scene3.add(new THREE.GridHelper(16, 32, 0x2a3a5c, 0x16223a));

const cloudGeo = new THREE.BufferGeometry();
const cloud = new THREE.Points(cloudGeo, new THREE.PointsMaterial({ size: 0.05, vertexColors: true }));
cloud.frustumCulled = false; scene3.add(cloud);
const boxGroup = new THREE.Group(); scene3.add(boxGroup);
const pathLine = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x4aa8ff })); scene3.add(pathLine);
const goalMesh = new THREE.Mesh(new THREE.SphereGeometry(0.12), new THREE.MeshBasicMaterial({ color: 0x38d27a })); scene3.add(goalMesh);
const drone = new THREE.Group();
drone.add(new THREE.Mesh(new THREE.BoxGeometry(0.34, 0.04, 0.04), new THREE.MeshBasicMaterial({ color: 0x4aa8ff })));
drone.add(new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.04, 0.34), new THREE.MeshBasicMaterial({ color: 0x4aa8ff })));
drone.add(new THREE.Mesh(new THREE.ConeGeometry(0.06, 0.18, 8).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: 0xffffff })));
scene3.add(drone);
const ringMat = (c) => new THREE.LineBasicMaterial({ color: c });
let safetyRing, warnRing;

function circle(r, y, mat) {
  const pts = []; for (let i = 0; i <= 64; i++) { const a = (i / 64) * 2 * Math.PI; pts.push(new THREE.Vector3(Math.sin(a) * r, y, -Math.cos(a) * r)); }
  return new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), mat);
}
const toThree = (x, y, z, camH) => [x, camH - y, -z];              // camera frame -> Three.js (floor at y=0)
function b64ToBytes(b64) { const bin = atob(b64); const u8 = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i); return u8; }
function heat(t) {                                                  // near(1) = red ... far(0) = blue
  const r = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * t - 3))), g = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * t - 2))), b = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * t - 1)));
  return [r, g, b];
}

function renderScene(sc) {
  const camH = sc.camera_height_m;
  const n = sc.cloud.n;
  const i16 = new Int16Array(b64ToBytes(sc.cloud.pos_cm).buffer);
  const rgb = b64ToBytes(sc.cloud.rgb);
  const pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const [x, y, z] = toThree(i16[3 * i] / 100, i16[3 * i + 1] / 100, i16[3 * i + 2] / 100, camH);
    pos[3 * i] = x; pos[3 * i + 1] = y; pos[3 * i + 2] = z;
    if (colorMode === 'rgb') { col[3 * i] = rgb[3 * i] / 255; col[3 * i + 1] = rgb[3 * i + 1] / 255; col[3 * i + 2] = rgb[3 * i + 2] / 255; }
    else { const c = heat(1 - Math.min(1, -z / sc.max_depth)); col[3 * i] = c[0]; col[3 * i + 1] = c[1]; col[3 * i + 2] = c[2]; }
  }
  cloudGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  cloudGeo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  cloudGeo.computeBoundingSphere();

  boxGroup.clear();
  for (const b of sc.boxes) {
    const [x, y, z] = toThree(...b.center, camH);
    const geo = new THREE.EdgesGeometry(new THREE.BoxGeometry(...b.size));
    const col3 = b.risk === 'HIGH' ? 0xff4d4d : b.risk === 'MED' ? 0xffb020 : 0x38d27a;
    const m = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color: col3 })); m.position.set(x, y, z); boxGroup.add(m);
  }
  const pts = sc.path.map(([x, y, z]) => new THREE.Vector3(...toThree(x, y, z, camH)));
  pathLine.geometry.dispose(); pathLine.geometry = new THREE.BufferGeometry().setFromPoints(pts);
  goalMesh.position.set(...toThree(sc.goal[0], 0, sc.goal[2], camH));
  drone.position.set(0, camH, 0);
  if (safetyRing) { scene3.remove(safetyRing, warnRing); }
  safetyRing = circle(settings.safety_distance_m ?? 1, 0.01, ringMat(0xff4d4d));
  warnRing = circle(settings.warn_distance_m ?? 2, 0.01, ringMat(0xffb020));
  scene3.add(safetyRing, warnRing);
}

function resize() {
  const w = host.clientWidth, h = host.clientHeight; if (!w || !h) return;
  renderer.setSize(w, h, false); renderer.domElement.style.width = '100%'; renderer.domElement.style.height = '100%';
  cam.aspect = w / h; cam.updateProjectionMatrix();
  if (lastScene) drawBEV(lastScene, null);
}
new ResizeObserver(resize).observe(host); resize();
(function loop() { requestAnimationFrame(loop); controls.update(); renderer.render(scene3, cam); })();
$('color-mode').onclick = () => { colorMode = colorMode === 'rgb' ? 'depth' : 'rgb'; $('color-mode').textContent = 'colour: ' + colorMode.toUpperCase(); if (lastScene) renderScene(lastScene); };

/* ------------------------------------------------------------------ controls */
$('settings-btn').onclick = () => $('settings').classList.toggle('hidden');
$('src-kind').onchange = () => $('src-url').classList.toggle('hidden', $('src-kind').value !== 'url');
$('src-apply').onclick = async () => {
  const r = await fetch('/api/source', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ kind: $('src-kind').value, url: $('src-url').value }) });
  const j = await r.json(); if (r.ok) $('src-chip').textContent = 'SOURCE: ' + j.source; else alert(j.detail);
};
const map = { 'c-safety': 'safety_distance_m', 'c-warn': 'warn_distance_m', 'c-conf': 'conf_threshold', 'c-gx': 'goal_x', 'c-gz': 'goal_z', 'c-camh': 'camera_height_m', 'c-hfov': 'hfov_deg' };
const labels = { 'c-safety': 'v-safety', 'c-warn': 'v-warn', 'c-conf': 'v-conf' };
let debounce;
for (const [id, key] of Object.entries(map)) {
  $(id).oninput = () => {
    const v = parseFloat($(id).value); if (Number.isNaN(v)) return;
    settings[key] = v; if (labels[id]) $(labels[id]).textContent = v;
    clearTimeout(debounce);
    debounce = setTimeout(async () => {
      const r = await fetch('/api/config', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ values: { [key]: v } }) });
      if (!r.ok) { const j = await r.json(); $('nav-msg').textContent = '⚠ ' + j.detail; }
    }, 200);
  };
}
function syncControls() {
  for (const [id, key] of Object.entries(map)) { if (settings[key] != null) $(id).value = settings[key]; if (labels[id]) $(labels[id]).textContent = settings[key]; }
  $('v-scale').textContent = Number(settings.depth_scale ?? 1).toFixed(3);
}
$('cal-btn').onclick = async () => {
  const r = await fetch('/api/calibrate/depth', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ known_distance_m: parseFloat($('cal-dist').value) }) });
  const j = await r.json();
  $('cal-out').textContent = r.ok ? `scale = ${j.scale.toFixed(3)} (raw ${j.raw_median_m.toFixed(2)} m → ${j.known_m} m)` : j.detail;
  if (r.ok) { settings.depth_scale = j.scale; $('v-scale').textContent = j.scale.toFixed(3); }
};

connect();
