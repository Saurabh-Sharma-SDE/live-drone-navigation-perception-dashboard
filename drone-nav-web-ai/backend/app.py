"""FR-07 FastAPI server: HTTP API + WebSocket streams + static dashboard.

Run from the project root:
    python -m backend.app                 # http://localhost:8000
    python -m backend.app --https         # self-signed TLS (needed for phone camera over Wi-Fi)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from .config import ROOT
from .engine import Engine

FRONTEND = ROOT / "frontend"


def _json_default(o):
    """Make stray numpy scalars/arrays JSON-safe (belt and braces for custom detector/depth models)."""
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    raise TypeError(f"not JSON serializable: {type(o)}")


def _dumps(p) -> str:
    return json.dumps(p, default=_json_default)

engine = Engine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.start()
    yield
    engine.stop()


app = FastAPI(title="Drone Nav Web AI", lifespan=lifespan)


# ---------------------------------------------------------------- pages
@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


@app.get("/phone")
def phone():
    return FileResponse(FRONTEND / "phone.html")


# ---------------------------------------------------------------- REST
@app.get("/api/state")
def state():
    return dict(config=engine.cfg.public(), **engine.info())


@app.get("/api/packet")           # HTTP polling fallback for the dashboard
def packet(seq: int = -1):
    p = engine.packet
    if p is None or p["seq"] <= seq:
        return Response('{"seq":%d,"unchanged":true}' % seq, media_type="application/json")
    return Response(_dumps(p), media_type="application/json")


@app.get("/api/config")
def get_config():
    return engine.cfg.public()


@app.post("/api/config")
def set_config(values: dict = Body(...)):
    changed = engine.cfg.update(values)
    if "width" in changed or "height" in changed or "hfov_deg" in changed or "fx_px" in changed:
        engine.tracker.reset()
    return dict(changed=changed, config=engine.cfg.public())


@app.post("/api/source")
def set_source(body: dict = Body(...)):
    engine.set_source(str(body.get("source", "demo")))
    return dict(ok=True, **engine.info())


@app.post("/api/goal")
def set_goal(body: dict = Body(...)):
    return dict(changed=engine.cfg.update({"goal_x_m": body.get("x", 0.0), "goal_z_m": body.get("z", 8.0)}))


@app.post("/api/calibrate")
def calibrate(body: dict = Body(...)):
    """Body: {"obstacle_id": 3, "true_distance_m": 2.0} -> sets depth_scale."""
    return engine.calibrate(int(body["obstacle_id"]), float(body["true_distance_m"]))


@app.post("/api/calibrate/reset")
def calibrate_reset():
    engine.cfg.update({"depth_scale": 1.0, "depth_shift": 0.0})
    return dict(ok=True)


# ---------------------------------------------------------------- WebSockets
@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket):
    """Dashboard feed: annotated frame + depth heatmap + 3D scene + telemetry."""
    await ws.accept()
    seq = -1
    loop = asyncio.get_running_loop()
    try:
        while True:
            p = await loop.run_in_executor(None, engine.wait_packet, seq, 2.0)
            if p is None:
                await ws.send_text('{"ping":1}')
                continue
            seq = p["seq"]
            await ws.send_text(_dumps(p))
    except (WebSocketDisconnect, RuntimeError):
        pass


@app.websocket("/ws/ingest")
async def ws_ingest(ws: WebSocket):
    """Phone browser page pushes JPEG frames (binary messages)."""
    await ws.accept()
    if engine.cfg.source != "browser":
        engine.set_source("browser")
    try:
        while True:
            data = await ws.receive_bytes()
            engine.camera.push_jpeg(data)
    except (WebSocketDisconnect, RuntimeError):
        pass


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


# ---------------------------------------------------------------- entrypoint
def _make_cert(cert_dir: Path):
    cert_dir.mkdir(exist_ok=True)
    key, crt = cert_dir / "key.pem", cert_dir / "cert.pem"
    if not crt.exists():
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key),
                        "-out", str(crt), "-days", "365", "-subj", "/CN=drone-nav"], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return str(key), str(crt)


def main(argv=None):
    import uvicorn

    ap = argparse.ArgumentParser(description="Drone Nav Web AI server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--https", action="store_true", help="serve over self-signed HTTPS (phone camera needs a secure origin)")
    ap.add_argument("--source", help="demo | browser | 0 | http://ip:port/video | rtsp://... | file.mp4")
    a = ap.parse_args(argv)
    if a.source:
        engine.cfg.source = a.source
    kw = {}
    if a.https:
        kw["ssl_keyfile"], kw["ssl_certfile"] = _make_cert(ROOT / "certs")
    scheme = "https" if a.https else "http"
    print(f"\n  Dashboard : {scheme}://localhost:{a.port}/\n  Phone cam : {scheme}://<this-PC-LAN-IP>:{a.port}/phone\n")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning", **kw)


if __name__ == "__main__":
    main(sys.argv[1:])
