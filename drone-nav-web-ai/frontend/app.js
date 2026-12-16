/* Dashboard: live feed, depth heatmap, nav status, bird's-eye radar, 3D view, telemetry, controls. */
"use strict";
const $ = (s) => document.querySelector(s);
const COL = { green: "#38d27a", amber: "#f5a623", red: "#f0504b", cyan: "#33c4e8" };
const THREAT = { green: COL.green, amber: COL.amber, red: COL.red };
let cfg = {}, lastPacket = null, lastSeq = -1, lastRx = 0;

/* ======================================================================
   Transport: WebSocket (preferred) with automatic HTTP-polling fallback
   ====================================================================== */
let ws = null, polling = false, wsGotData = false;
function setConn(ok, txt) {
  const c = $("#conn"); c.textContent = txt; c.className = "pill " + (ok ? "pill-on" : "pill-off");
}
function connectWS() {
  try {
    ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws/stream");
  } catch (e) { return startPolling(); }
  ws.onopen = () => setConn(true, "live (WebSocket)");
  ws.onmessage = (ev) => { wsGotData = true; const p = JSON.parse(ev.data); if (!p.ping) onPacket(p); };
  ws.onclose = () => { if (!wsGotData) startPolling(); else { setConn(false, "reconnecting…"); setTimeout(connectWS, 1500); } };
  ws.onerror = () => {};
  setTimeout(() => { if (!wsGotData && !polling) { try { ws.close(); } catch (e) {} startPolling(); } }, 4000);
}
async function startPolling() {
  if (polling) return; polling = true; setConn(true, "live (HTTP polling)");
  while (true) {
    try {
      const r = await fetch("/api/packet?seq=" + lastSeq, { cache: "no-store" });
      const p = await r.json();
      if (!p.unchanged) onPacket(p);
      setConn(true, "live (HTTP polling)");
    } catch (e) { setConn(false, "server unreachable"); await sleep(1000); }
    await sleep(40);
  }
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/* ======================================================================
   Packet handling
   ====================================================================== */
function onPacket(p) {
  lastSeq = p.seq; lastPacket = p; lastRx = performance.now();
  const t = p.telemetry;
  if (p.frame) { $("#imgFrame").src = "data:image/jpeg;base64," + p.frame; $("#noFeed").style.display = "none"; }
  else { $("#noFeed").style.display = ""; $("#noFeed").textContent = t.banner || "waiting for video…"; }
  if (p.depth) $("#imgDepth").src = "data:image/jpeg;base64," + p.depth;
  $("#srcLabel").textContent = "· " + t.source;
  $("#depthLabel").textContent = "· " + (t.models ? t.models.depth : "");
  renderNav(t); renderTable(t); drawRadar(t);
  if (p.scene) view3d.update(p.scene);
  const b = $("#banner");
  if (t.banner) { b.textContent = "⚠ " + t.banner; b.classList.remove("hidden"); } else b.classList.add("hidden");
}

function renderNav(t) {
  for (const [id, key] of [["#zl", "left"], ["#zc", "center"], ["#zr", "right"]]) {
    const z = t.zones && t.zones[key], el = $(id);
    el.className = "zone " + (z ? z.status : "");
    el.querySelector(".st").textContent = z ? z.status : "–";
    el.querySelector(".ds").textContent = z && z.dist != null ? z.dist.toFixed(1) + " m" : (z ? "> clear" : "–");
  }
  const a = t.action || "HOLD", ang = Math.round(t.steer || 0);
  const txt = { FORWARD: "FORWARD", STEER_LEFT: `STEER LEFT (${ang}°)`, STEER_RIGHT: `STEER RIGHT (+${ang}°)`,
                CLIMB_OR_CLEAR: "CLIMB / CLEAR", HOLD: "HOLD / STOP" }[a] || a;
  const el = $("#action"); el.textContent = "NAV PATH: " + txt;
  el.className = "action " + ({ FORWARD: "act-fwd", STEER_LEFT: "act-steer", STEER_RIGHT: "act-steer", CLIMB_OR_CLEAR: "act-climb" }[a] || "act-hold");
  $("#reason").textContent = t.reason || "";
  logDecision(a, t.reason, ang);
  $("#kSpeed").textContent = (t.speed || 0).toFixed(1) + " m/s";
  const r = $("#kRisk"); r.textContent = t.risk || "–"; r.style.color = { LOW: COL.green, MODERATE: COL.amber, HIGH: COL.red }[t.risk] || "";
  $("#kSteer").textContent = (ang > 0 ? "+" : "") + ang + "°";
  $("#pFps").textContent = t.fps; $("#pLat").textContent = t.latency_ms + " ms";
  if (t.models) { $("#pDet").textContent = t.models.detector; $("#pDep").textContent = t.models.depth; }
}

let lastLogKey = "";
function logDecision(a, reason, ang) {
  const key = a + "|" + (a.startsWith("STEER") ? Math.round(ang / 15) : "");
  if (key === lastLogKey) return; lastLogKey = key;
  const ul = $("#dlog"), li = document.createElement("li"), now = new Date().toLocaleTimeString([], { hour12: false });
  li.innerHTML = `<span>${now}</span><b>${a.replace("_", " ")}</b><span>${(reason || "").slice(0, 38)}</span>`;
  ul.prepend(li); while (ul.children.length > 6) ul.lastChild.remove();
}

function renderTable(t) {
  const tb = $("#tbl tbody"); tb.innerHTML = "";
  const rows = (t.obstacles || []).slice().sort((a, b) => a.z - b.z);
  for (const o of rows) {
    const tr = document.createElement("tr");
    const dot = { green: "g", amber: "a", red: "r" }[o.threat];
    tr.innerHTML = `<td>#${o.id}</td><td>${o.cls}</td><td>${o.width.toFixed(2)} m</td><td>${o.height.toFixed(2)} m</td>` +
      `<td>${o.z.toFixed(2)} m${o.truncated ? "*" : ""}</td><td>${o.x >= 0 ? "R" : "L"} ${Math.abs(o.bearing).toFixed(1)}°</td>` +
      `<td><span class="dot ${dot}"></span></td>`;
    tb.appendChild(tr);
  }
  if (!rows.length) tb.innerHTML = '<tr><td colspan="7" style="color:#8497b5">no obstacles detected</td></tr>';
  // calibration dropdown
  const sel = $("#calObs"), cur = sel.value;
  const ids = rows.map((o) => o.id).join(",");
  if (sel.dataset.ids !== ids) {
    sel.dataset.ids = ids; sel.innerHTML = rows.map((o) => `<option value="${o.id}">#${o.id} ${o.cls} (${o.z.toFixed(1)} m)</option>`).join("");
    if ([...sel.options].some((o) => o.value === cur)) sel.value = cur;
  }
}

/* ======================================================================
   Bird's-eye 3D collision-risk heatmap (top-down radar)
   ====================================================================== */
function fit(canvas) {
  const r = canvas.getBoundingClientRect(), d = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(r.width * d) || canvas.height !== Math.round(r.height * d)) {
    canvas.width = Math.round(r.width * d); canvas.height = Math.round(r.height * d);
  }
  const g = canvas.getContext("2d"); g.setTransform(d, 0, 0, d, 0, 0); return [g, r.width, r.height];
}
function drawRadar(t) {
  const [g, W, H] = fit($("#radar")), maxD = (cfg.max_depth_m || 8);
  g.fillStyle = "#050a14"; g.fillRect(0, 0, W, H);
  const ox = W / 2, oy = H - 24, R = Math.min(H - 40, W / 2 - 10), s = R / maxD;
  const P = (x, z) => [ox + x * s, oy - z * s];
  // risk heat: obstacles splat radial gradient (red near, fading out)
  g.save(); g.beginPath(); g.moveTo(ox, oy); g.arc(ox, oy, R, Math.PI, 2 * Math.PI); g.closePath(); g.clip();
  g.fillStyle = "#0b1a2e"; g.fillRect(0, 0, W, H);
  for (const o of t.obstacles || []) {
    const [px, py] = P(o.x, o.z), rad = Math.max(0.9, o.width * 1.6) * s * (o.threat === "red" ? 1.5 : 1.1);
    const c = { red: "240,80,75", amber: "245,166,35", green: "56,210,122" }[o.threat];
    const gr = g.createRadialGradient(px, py, 0, px, py, rad);
    gr.addColorStop(0, `rgba(${c},.75)`); gr.addColorStop(1, `rgba(${c},0)`);
    g.fillStyle = gr; g.fillRect(px - rad, py - rad, rad * 2, rad * 2);
  }
  g.restore();
  // zone wedges (corridor bounds)
  const half = (cfg.vehicle_width_m || .5) / 2 + (cfg.lateral_margin_m || .2), side = cfg.side_zone_width_m || 1.2;
  g.lineWidth = 1; g.setLineDash([4, 4]); g.strokeStyle = "#4c5f82";
  for (const x of [-half - side, -half, half, half + side]) { const a = P(x, 0), b = P(x, maxD); g.beginPath(); g.moveTo(...a); g.lineTo(...b); g.stroke(); }
  g.setLineDash([]);
  // range rings + labels
  g.strokeStyle = "#22304a"; g.fillStyle = "#6c7f9e"; g.font = "10px system-ui";
  for (let m = 2; m <= maxD; m += 2) { g.beginPath(); g.arc(ox, oy, m * s, Math.PI, 2 * Math.PI); g.stroke(); g.fillText(m + "m", ox + 3, oy - m * s + 11); }
  for (const a of [-60, -30, 0, 30, 60]) { const r = a * Math.PI / 180; g.beginPath(); g.moveTo(ox, oy); g.lineTo(ox + Math.sin(r) * R, oy - Math.cos(r) * R); g.stroke(); }
  // thresholds
  g.setLineDash([2, 3]);
  for (const [d, c] of [[cfg.safety_dist_m, COL.red], [cfg.warn_dist_m, COL.amber]]) {
    if (!d) continue; g.strokeStyle = c; g.beginPath(); g.arc(ox, oy, d * s, Math.PI, 2 * Math.PI); g.stroke();
  }
  g.setLineDash([]);
  // goal & path
  const pk = lastPacket && lastPacket.scene;
  const path = pk ? pk.path : [];
  if (path.length > 1) {
    g.strokeStyle = COL.cyan; g.lineWidth = 2.5; g.beginPath();
    path.forEach(([x, z], i) => { const [a, b] = P(x, z); i ? g.lineTo(a, b) : g.moveTo(a, b); }); g.stroke();
  }
  // obstacles (footprints)
  for (const o of t.obstacles || []) {
    const [px, py] = P(o.x, o.z), w = Math.max(o.width * s, 5), d = Math.max(Math.min(o.width, 1.2) * s, 5);
    g.fillStyle = THREAT[o.threat]; g.globalAlpha = .9; g.fillRect(px - w / 2, py - d, w, d); g.globalAlpha = 1;
    g.strokeStyle = "#000a"; g.strokeRect(px - w / 2, py - d, w, d);
    g.fillStyle = "#fff"; g.font = "10px system-ui"; g.fillText("#" + o.id, px + w / 2 + 3, py - d / 2 + 3);
  }
  // vehicle
  g.fillStyle = COL.cyan; g.beginPath(); g.moveTo(ox, oy - 10); g.lineTo(ox - 7, oy + 6); g.lineTo(ox + 7, oy + 6); g.closePath(); g.fill();
  if (t.steer) { g.strokeStyle = "#fff"; g.lineWidth = 2; g.beginPath(); g.moveTo(ox, oy - 12); const r = t.steer * Math.PI / 180; g.lineTo(ox + Math.sin(r) * 38, oy - 12 - Math.cos(r) * 38); g.stroke(); }
}

/* ======================================================================
   3D view: Three.js when available, canvas software renderer otherwise
   Mapping  world(X right, Y up, Z forward) -> three(X, Y, -Z)
   ====================================================================== */
function b64buf(s, Type) { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return new Type(u.buffer); }
function heatRGB(v) { // near(1)=red ... far(0)=blue
  const r = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * v - 3))), g = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * v - 2))), b = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * v - 1)));
  return [r, g, b];
}
function decodeScene(sc) {
  return { pos: b64buf(sc.pos, Float32Array), rgb: b64buf(sc.rgb, Uint8Array), heat: b64buf(sc.heat, Float32Array), n: sc.n };
}

class ThreeView {
  constructor(el) {
    this.el = el; const T = THREE;
    this.r = new T.WebGLRenderer({ antialias: true }); this.r.setPixelRatio(window.devicePixelRatio || 1);
    el.appendChild(this.r.domElement);
    this.scene = new T.Scene(); this.scene.background = new T.Color(0x050a14);
    this.cam = new T.PerspectiveCamera(55, 1, 0.05, 60);
    this.home = () => { this.cam.position.set(2.6, 2.4, 2.4); this.ctl.target.set(0, 0.4, -4); this.ctl.update(); };
    this.ctl = new T.OrbitControls(this.cam, this.r.domElement); this.ctl.enableDamping = true;
    this.home();
    this.scene.add(new T.GridHelper(16, 16, 0x2a4066, 0x16233b));
    this.grid = this.scene.children[0]; this.grid.position.z = -6;
    this.dyn = new T.Group(); this.scene.add(this.dyn);
    // vehicle marker
    const car = new T.Mesh(new T.ConeGeometry(0.18, 0.5, 4), new T.MeshBasicMaterial({ color: 0x33c4e8 }));
    car.rotation.x = -Math.PI / 2; car.position.set(0, 0.2, 0); this.scene.add(car);
    this.points = null; this.sc = null;
    const loop = () => { this.ctl.update(); this.r.render(this.scene, this.cam); requestAnimationFrame(loop); }; loop();
    new ResizeObserver(() => this.resize()).observe(el); this.resize();
    $("#view3dInfo").textContent = "Three.js · drag = orbit · wheel = zoom";
  }
  resize() { const w = this.el.clientWidth, h = this.el.clientHeight; if (w && h) { this.r.setSize(w, h); this.cam.aspect = w / h; this.cam.updateProjectionMatrix(); } }
  reset() { this.home(); }
  update(sc) {
    const T = THREE; this.raw = sc;
    if (sc.pos) this.dec = decodeScene(sc), this.paint();
    // dynamic overlays: boxes, path, goal
    this.dyn.clear();
    for (const b of sc.boxes) {
      const g = new T.BoxGeometry(b.s[0], b.s[1], b.s[2]);
      const e = new T.LineSegments(new T.EdgesGeometry(g), new T.LineBasicMaterial({ color: THREAT[b.threat] }));
      e.position.set(b.c[0], b.c[1], -b.c[2]); this.dyn.add(e);
      const f = new T.Mesh(g, new T.MeshBasicMaterial({ color: THREAT[b.threat], transparent: true, opacity: 0.18 })); f.position.copy(e.position); this.dyn.add(f);
    }
    if (sc.path.length > 1) {
      const g = new T.BufferGeometry().setFromPoints(sc.path.map(([x, z]) => new T.Vector3(x, 0.04, -z)));
      this.dyn.add(new T.Line(g, new T.LineBasicMaterial({ color: 0x33c4e8 })));
    }
    const m = new T.Mesh(new T.SphereGeometry(0.12), new T.MeshBasicMaterial({ color: 0xffd23f })); m.position.set(sc.goal[0], 0.15, -sc.goal[1]); this.dyn.add(m);
  }
  paint() {
    if (!this.dec) return; const T = THREE, d = this.dec, n = d.n, mode = $("#cloudMode").value;
    const pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      pos[i * 3] = d.pos[i * 3]; pos[i * 3 + 1] = d.pos[i * 3 + 1]; pos[i * 3 + 2] = -d.pos[i * 3 + 2];
      if (mode === "rgb") { col[i * 3] = d.rgb[i * 3] / 255; col[i * 3 + 1] = d.rgb[i * 3 + 1] / 255; col[i * 3 + 2] = d.rgb[i * 3 + 2] / 255; }
      else { const c = heatRGB(d.heat[i]); col[i * 3] = c[0]; col[i * 3 + 1] = c[1]; col[i * 3 + 2] = c[2]; }
    }
    if (this.points) { this.scene.remove(this.points); this.points.geometry.dispose(); }
    const g = new T.BufferGeometry(); g.setAttribute("position", new T.BufferAttribute(pos, 3)); g.setAttribute("color", new T.BufferAttribute(col, 3));
    this.points = new T.Points(g, new T.PointsMaterial({ size: 0.045, vertexColors: true })); this.scene.add(this.points);
  }
}

class CanvasView {   // dependency-free fallback with orbit / zoom
  constructor(el) {
    this.el = el; this.cv = document.createElement("canvas"); el.appendChild(this.cv);
    this.reset(); this.sc = null; this.dec = null;
    let drag = null;
    this.cv.addEventListener("pointerdown", (e) => { drag = [e.clientX, e.clientY]; this.cv.setPointerCapture(e.pointerId); });
    this.cv.addEventListener("pointermove", (e) => { if (!drag) return; this.yaw -= (e.clientX - drag[0]) * 0.008; this.pitch = Math.min(1.5, Math.max(-0.2, this.pitch + (e.clientY - drag[1]) * 0.008)); drag = [e.clientX, e.clientY]; this.draw(); });
    this.cv.addEventListener("pointerup", () => (drag = null));
    this.cv.addEventListener("wheel", (e) => { e.preventDefault(); this.dist = Math.min(30, Math.max(2, this.dist * (e.deltaY > 0 ? 1.1 : 0.9))); this.draw(); }, { passive: false });
    new ResizeObserver(() => this.draw()).observe(el);
    $("#view3dInfo").textContent = "Canvas 3D (Three.js not loaded) · drag = orbit · wheel = zoom";
  }
  reset() { this.yaw = 0.55; this.pitch = 0.42; this.dist = 9.5; this.draw && this.draw(); }
  update(sc) { this.sc = sc; if (sc.pos) this.dec = decodeScene(sc); this.draw(); }
  paint() { this.draw(); }
  draw() {
    const [g, W, H] = fit(this.cv); g.fillStyle = "#050a14"; g.fillRect(0, 0, W, H);
    const tgt = [0, 0.4, 4.5], cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const f = Math.min(W, H) * 0.95;
    const proj = (x, y, z) => {   // world (Z forward) orbiting about target
      x -= tgt[0]; y -= tgt[1]; z -= tgt[2];
      let X = x * cy - z * sy, Z = x * sy + z * cy;           // yaw about Y
      let Y = y * cp - Z * sp, Z2 = y * sp + Z * cp;          // pitch about X
      const d = this.dist + Z2; if (d < 0.2) return null;
      return [W / 2 + (X * f) / d, H / 2 - (Y * f) / d, d];
    };
    // floor grid
    g.lineWidth = 1; g.strokeStyle = "#16233b";
    for (let i = -4; i <= 4; i++) {
      for (const [a, b] of [[[i, 0, 0], [i, 0, 9]], [[-4, 0, i + 4.5], [4, 0, i + 4.5]]]) {
        const p = proj(...a), q = proj(...b); if (p && q) { g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); g.stroke(); }
      }
    }
    const mode = $("#cloudMode").value;
    if (this.dec) {
      const d = this.dec, items = [];
      for (let i = 0; i < d.n; i++) { const p = proj(d.pos[i * 3], d.pos[i * 3 + 1], d.pos[i * 3 + 2]); if (p) items.push([p[2], p[0], p[1], i]); }
      items.sort((a, b) => b[0] - a[0]);
      for (const [dep, x, y, i] of items) {
        let c; if (mode === "rgb") c = `rgb(${d.rgb[i * 3]},${d.rgb[i * 3 + 1]},${d.rgb[i * 3 + 2]})`;
        else { const h = heatRGB(d.heat[i]); c = `rgb(${h[0] * 255 | 0},${h[1] * 255 | 0},${h[2] * 255 | 0})`; }
        const sz = Math.max(1.5, 24 / dep); g.fillStyle = c; g.fillRect(x - sz / 2, y - sz / 2, sz, sz);
      }
    }
    const sc = this.sc;
    if (sc) {
      for (const b of sc.boxes) {   // wireframe boxes
        const [cx, cyy, cz] = b.c, [w, h, d] = b.s, V = [];
        for (const dx of [-1, 1]) for (const dy of [-1, 1]) for (const dz of [-1, 1]) V.push(proj(cx + dx * w / 2, cyy + dy * h / 2, cz + dz * d / 2));
        g.strokeStyle = THREAT[b.threat]; g.lineWidth = 1.6;
        for (const [i, j] of [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]])
          if (V[i] && V[j]) { g.beginPath(); g.moveTo(V[i][0], V[i][1]); g.lineTo(V[j][0], V[j][1]); g.stroke(); }
      }
      if (sc.path.length > 1) {
        g.strokeStyle = COL.cyan; g.lineWidth = 3; g.beginPath(); let st = false;
        for (const [x, z] of sc.path) { const p = proj(x, 0.04, z); if (!p) continue; st ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]); st = true; } g.stroke();
      }
      const gp = proj(sc.goal[0], 0.15, sc.goal[1]); if (gp) { g.fillStyle = "#ffd23f"; g.beginPath(); g.arc(gp[0], gp[1], 6, 0, 7); g.fill(); }
    }
    const v = proj(0, 0.15, 0); if (v) { g.fillStyle = COL.cyan; g.beginPath(); g.arc(v[0], v[1], 7, 0, 7); g.fill(); }
  }
}

let view3d;
function initView() {
  const el = $("#view3d");
  if (window.THREE && THREE.OrbitControls && !window.__noThree) {
    try { view3d = new ThreeView(el); return; } catch (e) { console.warn("Three.js failed, using canvas fallback", e); el.innerHTML = ""; }
  }
  view3d = new CanvasView(el);
}

/* ======================================================================
   Settings / controls (FR-07)
   ====================================================================== */
const post = (url, body) => fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).then((r) => r.json());
async function loadConfig() {
  const r = await (await fetch("/api/state")).json(); cfg = r.config;
  document.querySelectorAll("[data-cfg]").forEach((i) => (i.value = cfg[i.dataset.cfg]));
  $("#goalX").value = cfg.goal_x_m; $("#goalZ").value = cfg.goal_z_m; $("#legMax").textContent = cfg.max_depth_m + " m";
  const s = cfg.source, sel = $("#srcSelect");
  if (["demo", "browser", "0"].includes(s)) sel.value = s; else { sel.value = "custom"; $("#srcCustom").value = s; }
  syncSrcUI();
  const proto = location.protocol, host = location.hostname;
  $("#phoneHint").innerHTML = `Open on the phone: <b>${proto}//${host === "localhost" ? "&lt;PC-LAN-IP&gt;" : host}:${location.port}/phone</b><br>Phone camera needs HTTPS: start with <code>--https</code>.`;
}
function syncSrcUI() { $("#rowCustom").style.display = $("#srcSelect").value === "custom" ? "" : "none"; }
function bind() {
  $("#btnSettings").onclick = () => $("#drawer").classList.toggle("hidden");
  $("#btnClose").onclick = () => $("#drawer").classList.add("hidden");
  $("#btnReset").onclick = () => view3d.reset();
  $("#cloudMode").onchange = () => view3d.paint();
  $("#srcSelect").onchange = syncSrcUI;
  $("#btnSource").onclick = async () => {
    const v = $("#srcSelect").value, src = v === "custom" ? $("#srcCustom").value.trim() : v;
    if (src) { await post("/api/source", { source: src }); await loadConfig(); }
  };
  document.querySelectorAll("[data-cfg]").forEach((i) => i.addEventListener("change", async () => {
    const r = await post("/api/config", { [i.dataset.cfg]: parseFloat(i.value) }); cfg = r.config; $("#legMax").textContent = cfg.max_depth_m + " m";
  }));
  for (const id of ["#goalX", "#goalZ"]) $(id).addEventListener("change", () => post("/api/goal", { x: parseFloat($("#goalX").value) || 0, z: parseFloat($("#goalZ").value) || 8 }));
  $("#btnCal").onclick = async () => {
    const r = await post("/api/calibrate", { obstacle_id: parseInt($("#calObs").value), true_distance_m: parseFloat($("#calDist").value) });
    $("#calMsg").textContent = r.ok ? "depth scale set to " + r.depth_scale : "failed: " + (r.error || "?"); await loadConfig();
  };
  $("#btnCalReset").onclick = async () => { await post("/api/calibrate/reset", {}); $("#calMsg").textContent = "reset to 1.0"; await loadConfig(); };
  // stale-data watchdog on the client too
  setInterval(() => { if (lastRx && performance.now() - lastRx > 3000) { $("#banner").textContent = "⚠ NO DATA FROM SERVER - HOLD / STOP"; $("#banner").classList.remove("hidden"); } }, 1000);
  window.addEventListener("resize", () => lastPacket && drawRadar(lastPacket.telemetry));
}

initView(); bind(); loadConfig().then(connectWS);
