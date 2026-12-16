# drone-nav-web-ai

Web-based real-time **obstacle detection, dimension estimation and autonomous navigation** for drones / mobile robots.
A phone camera (or the built-in demo scene) streams into a Python backend; a six-panel browser dashboard shows the annotated
feed, metric depth heatmap, LEFT/CENTER/RIGHT zone status with the navigation decision, a bird's-eye risk heatmap, a 3D point-cloud scene with the planned path, and per-obstacle width / height / distance.

![dashboard](docs/screenshots/dashboard_warning.png)

## Quick start (works with no phone and no GPU)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # or just: fastapi uvicorn websockets opencv-python numpy pydantic
python -m backend.app                                   # -> http://localhost:8000
```
It starts in **demo mode**: a synthetic corridor with obstacles of known size, so every panel is live immediately.
A tall box approaches the centre corridor (the system steers around it), the next cycle a low box appears (CLIMB_OR_CLEAR).

If `ultralytics` / `transformers` / `torch` are missing the app prints a notice and falls back to a colour-blob detector and
ground-plane depth (valid for the demo scene and a level camera at a known height). Install them for real footage.

## Using your phone camera (US-01 / FR-01)

| Method | How |
|---|---|
| **Phone browser** (no app) | `python -m backend.app --https`, then on the phone (same Wi-Fi) open `https://<PC-LAN-IP>:8000/phone`, accept the self-signed certificate warning, tap *Start streaming*. Browsers only allow camera access on HTTPS. |
| **IP-camera app** (IP Webcam, DroidCam, ...) | Dashboard -> Settings -> Source -> *IP / RTSP / MJPEG* and paste e.g. `http://192.168.1.5:8080/video` or `rtsp://...`. Or: `python -m backend.app --source http://192.168.1.5:8080/video` |
| Webcam / video file | Source `0`, or a path such as `data/raw/corridor.mp4` (loops) |

Mount the phone level, facing forward, and set **camera height** and **horizontal FOV** in Settings (phone main lens is typically 62-70 deg).

## How it maps to the SRS

| Req | Module | Notes |
|---|---|---|
| FR-01 ingestion | `backend/camera_stream.py`, `frontend/phone.html` | demo, phone-browser WebSocket, MJPEG/RTSP/HTTP, webcam, file; centre-crops to the configured 640x480 / 1280x720 |
| FR-02 detection | `backend/detector.py` | Ultralytics YOLO (uses `models/best.pt` if you trained one); confidence threshold configurable |
| FR-03 depth + heatmap | `backend/depth_estimator.py` | Depth-Anything-V2 *metric indoor* (GPU/CPU) or ground-plane heuristic; turbo colormap, near = warm |
| FR-04 width/height/dist | `backend/geometry_estimator.py` | `X=(u-cx)Z/fx`, `W=w_px Z/fx`, `H=h_px Z/fy`; median depth of the box core; ID tracker + smoothing |
| FR-05 3D view | `backend/scene_3d.py`, `frontend/app.js` | back-projected point cloud (RGB or depth-heat), obstacle boxes, planned trajectory, goal; Three.js with canvas fallback |
| FR-06 navigation | `backend/navigator.py` | zones L/C/R -> `FORWARD / STEER_LEFT / STEER_RIGHT / CLIMB_OR_CLEAR / HOLD`, steering angle, speed, risk |
| FR-07 dashboard + API | `backend/app.py`, `frontend/*` | WebSocket `/ws/stream`, HTTP polling fallback `/api/packet`, controls for goal, distances, calibration |
| NFR latency | `engine.py` | always processes the newest frame (drops stale ones); depth model runs every N frames; point cloud sent ~4x/s, overlays every frame |
| NFR safety | `engine.py`, `navigator.py` | stream lost / stalled, inference exception, all zones blocked, or obstacle inside stop distance -> **HOLD** with a red banner (the browser also shows one if the server goes silent) |
| NFR calibration | `training/calibrate_depth.py`, Settings | `Z = scale*Z_raw + shift`, focal length, one-click calibration from a known distance |

### Navigation logic (defaults, all editable in Settings)
Centre corridor = vehicle width 0.5 m + 0.2 m margin each side; side zones are 1.2 m wide.
A zone is **WARNING** at <= 3.0 m, **BLOCKED** at <= 1.5 m. Anything <= 0.8 m ahead -> HOLD.
Centre blocked by only low obstacles (<= 0.5 m tall) -> CLIMB_OR_CLEAR; otherwise steer to the more open side that is not blocked; if both are blocked -> HOLD.

## Training your own detector (dataset & training pipeline)

```bash
# 1. put phone videos / images in data/raw/
python training/prepare_data.py extract --every 10      # frames -> data/processed/all/images
# 2. label them in YOLO format into data/processed/all/labels (Label Studio / CVAT / Roboflow / labelImg); edit training/dataset.yaml class names
python training/prepare_data.py split                   # validates labels, 70/20/10 split, rewrites dataset.yaml
python training/train_detector.py --epochs 50 --device 0   # -> models/best.pt + models/best.onnx
```
`prepare_data.py synth --n 400` generates a synthetic labelled set to smoke-test the pipeline.
The backend picks up `models/best.pt` (or `.onnx`) automatically.

**Depth calibration** - monocular depth drifts between lenses. Reset calibration in Settings, place an object at known distances, note the dashboard distances, then:
```bash
python training/calibrate_depth.py depth --pairs "2.3:2.0,3.8:3.0,5.9:5.0"   # measured:true (metres)
python training/calibrate_depth.py focal --obs "212:2.0:0.60"                 # px_width:distance:real_width
```
or use *Calibrate from a known distance* directly in the dashboard. Results are saved to `models/calibration.json` and loaded at start-up.

## Tests
```bash
python tests/selftest.py       # perception accuracy vs. ground truth + navigator rules + fail-safe
python tests/test_engine.py    # phone-ingest path, stream-drop / inference-failure HOLD, calibration
```
Config can also be set by environment variable: `NAV_SOURCE`, `NAV_SAFETY_DIST_M`, `NAV_HFOV_DEG`, ...

## Known limits (Phase 1)
* Ground-plane depth assumes a level camera at the configured height; use the neural depth model on real footage.
* Heights of obstacles are measured from the visible bbox; very close obstacles whose base is below the frame are flagged `*` (approximate).
* The planner is a reactive/local one (deflect around inflated obstacle footprints), not a global SLAM planner. Wheel/IMU SLAM, fleets, BVLOS and regulation are out of scope.
* The goal is in the camera frame (X right, Z forward); there is no odometry yet, so it is re-evaluated every frame.
