# drone-nav-web-ai #Readme

Web-based real-time **obstacle detection, dimension estimation & autonomous navigation** — a phone camera streams into a Python backend, and a browser dashboard shows the annotated feed, metric depth heatmap, per-obstacle distance / width / height, a bird's-eye collision-risk map, a 3D point-cloud scene with the planned path, and a LEFT / CENTER / RIGHT navigation decision.

Built from the *Project Proposal, PRD & SRS* (Phase 1).

```
phone / IP cam ─► camera_stream ─► detector (YOLO) ─┐
                                └► depth_estimator ─┼► geometry_estimator ─► navigator ─┐
                                   (metric depth)   │   (W, H, Z per obstacle)  (zones)  │
                                                    └──────────────► scene_3d (cloud, BEV, path)
                                                                          │
                          FastAPI + WebSocket  ◄────── pipeline ◄─────────┘
                                   │
                         browser dashboard (Three.js)
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py                       # demo source, dashboard at http://localhost:8000
```

With no extra setup it runs on a **synthetic demo scene** so you can see the whole dashboard working immediately. Install `torch`, `ultralytics` and `transformers` (all in `requirements.txt`) and the server automatically uses **YOLO** and **Depth Anything V2 (metric, indoor)** instead of the lightweight fallbacks. Model weights download on first start, so the first launch needs internet and takes a while.

### Using your phone camera

Browsers only allow camera access over **HTTPS** (or `localhost`), so for a phone on your Wi-Fi:

```bash
python run.py --https               # creates a self-signed cert in certs/ (needs openssl)
```

1. Open `https://<laptop-ip>:8000/` on the laptop (dashboard).
2. Open `https://<laptop-ip>:8000/phone` on the phone, accept the certificate warning, tap **Start streaming**.
   The server switches to the phone source automatically.

**Alternative – IP-camera app** (no HTTPS needed): run an app such as *IP Webcam* (Android) or an RTSP camera app, then

```bash
python run.py --source url --url http://192.168.1.50:8080/video      # or rtsp://…
```

or choose *IP camera URL* in the dashboard's ⚙ Settings.

## Real-world accuracy: do these 3 things

Monocular depth is only metric if the camera model is right.

1. **Camera height** (⚙ Settings → *Camera height*) — used by the ground-plane fallback and the bird's-eye floor/ceiling filter.
2. **Field of view / focal length** — default `hfov_deg=66` is typical for a phone main lens. For better numbers measure it:
   `python training/calibrate_depth.py focal --pixel-width 212 --real-width 0.30 --distance 2.0`
3. **Depth scale** — point the image centre at a flat object at a *known* distance, enter it in ⚙ Settings and press **Calibrate depth scale** (or fit several points with `training/calibrate_depth.py depth --csv pairs.csv --affine`). It is saved to `models/depth_calibration.json`.

Expect roughly 10–20 % distance error from monocular depth even after calibration; width/height inherit that error.

## SRS traceability

| Req | Where | Notes |
|---|---|---|
| FR-01 camera ingestion | `backend/camera_stream.py`, `frontend/phone.html` | phone WebSocket upload, RTSP / MJPEG URL, demo; latest-frame-only (adaptive frame skipping) |
| FR-02 detection | `backend/detector.py` | YOLO, configurable confidence; blob fallback for demo/tests |
| FR-03 depth + 2D heatmap | `backend/depth_estimator.py` | Depth Anything V2 metric; TURBO heatmap, near = warm |
| FR-04 height / width | `backend/geometry_estimator.py` | pinhole model with robust box depth + IoU tracker smoothing |
| FR-05 3D view / heatmap / path | `backend/scene_3d.py`, `frontend/app.js` | point cloud, obstacle boxes, risk-coloured BEV, planned trajectory (Three.js) |
| FR-06 navigation | `backend/navigator.py` | FORWARD / STEER_LEFT / STEER_RIGHT / CLIMB_OR_CLEAR / HOLD, zone statuses |
| FR-07 dashboard & API | `backend/app.py`, `frontend/` | WebSockets + REST; goal, safety distance, calibration controls |
| NFR fail-safe | `app.py`, `navigator.py` | stream lost, inference exception → **HOLD** + red banner |
| NFR calibrability | `config.py`, `/api/calibrate/depth`, `training/calibrate_depth.py` | `metric = scale·raw + shift` |
| Dataset & training pipeline | `training/` | extract → label → split/validate → train → export |

### Navigation logic (summary)

Zone clearance = nearer of the 10th-percentile depth in a horizon band and the closest overlapping obstacle. `CLEAR > warn_distance`, `WARNING` between, `BLOCKED < safety_distance`.
Centre clear → FORWARD · centre warning → slow / early steer if a side is clearly better · centre blocked → steer to the clearer open side (with hysteresis) · all blocked → CLIMB_OR_CLEAR if the blocking obstacle is shorter than `climb_max_height_m`, otherwise HOLD.

## Train your own detector

```bash
# 1. drop phone videos into data/raw/, then
python training/prepare_data.py extract --fps 3
# 2. label data/raw/frames/*.jpg (CVAT / Roboflow / labelImg) → export YOLO txt into data/raw/labels/
#    edit training/dataset.yaml class names to match
python training/prepare_data.py split --val 0.15 --test 0.05
python training/train_detector.py --model yolov8n.pt --epochs 80 --export onnx
MODEL_PATH=models/best.pt python run.py
```

## Configuration

Every field in `backend/config.py` can be set by environment variable (upper-case name), e.g. `MODEL_PATH`, `DEPTH_MODEL`, `FRAME_WIDTH`, `DETECTOR_BACKEND=yolo|blob`, `DEPTH_BACKEND=transformers|heuristic`, `DEVICE=cpu|0`. Safety/warn distance, goal, camera height, FOV and detection confidence are also live-editable in the dashboard.

## Tests

```bash
pytest -q        # 14 tests: geometry maths, navigator rules, pipeline vs. synthetic ground truth, API + WebSocket + fail-safe
```

Tests force the lightweight backends, so they need no GPU and no model downloads.

## Known limitations (please read)

- **Not flight-certified.** This is a perception/decision prototype for simulation and bench testing. Do not connect it to a real vehicle's actuators without independent safety layers.
- **Ground-plane fallback** (used only when the depth model isn't installed) ranges obstacles from where they touch the floor: it assumes a level camera and a flat floor, cannot see walls or hanging objects, and over-estimates distance when the box base leaves the frame (flagged `*`).
- **COCO classes ≠ obstacles.** Stock YOLO misses walls, glass and unlabeled clutter. The navigator therefore also uses the raw depth map, but fine-tune on your own classes for best results.
- **Obstacle thickness** (depth along the viewing axis) is unknown from one view; the 3D box assumes it equals the width (clamped to 0.2–1.5 m).
- **Phase 1 stubs:** no PX4/Gazebo/MAVLink bridge, no SLAM / loop closure (out of scope per the SRS). `Navigator.evaluate()` returns a velocity/yaw command that a `px4_bridge.py` can publish as offboard setpoints next.
- Dashboard 3D view loads Three.js from the jsDelivr CDN, so the laptop needs internet (or vendor `three` locally).

## Layout

```
backend/    app.py  config.py  camera_stream.py  detector.py  depth_estimator.py
            geometry_estimator.py  navigator.py  scene_3d.py  pipeline.py
frontend/   index.html  styles.css  app.js  phone.html
training/   dataset.yaml  prepare_data.py  train_detector.py  calibrate_depth.py
tests/      test_core.py  test_api.py
data/       raw/  processed/        models/   (weights + depth_calibration.json)
run.py      launcher (--source, --url, --https)
```
