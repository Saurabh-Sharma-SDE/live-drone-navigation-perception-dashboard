"""FastAPI server & WebSocket stream endpoints (FR-07).

  /                 dashboard
  /phone            phone camera page (needs HTTPS off-localhost, see README)
  /ws/phone         phone -> server: binary JPEG frames
  /ws/dashboard     server -> browser: JSON results;  browser -> server: {"type":"config",...}
  /api/*            config, source switching, depth calibration, health
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .camera_stream import DemoSource, FrameSource, PhoneSource, UrlSource
from .config import EDITABLE, load_settings
from .pipeline import Pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("app")

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"


class State:
    def __init__(self) -> None:
        self.settings = load_settings()
        self.pipeline = Pipeline(self.settings)
        self.phone = PhoneSource()
        self.source: Optional[FrameSource] = None
        self.source_kind = ""
        self._saved: Optional[tuple] = None
        self.clients: set[WebSocket] = set()
        self.last_seq = -1
        self.last_frame_wall = time.time()
        self.last_failsafe = 0.0
        self.set_source(self.settings.default_source, self.settings.stream_url)

    def set_source(self, kind: str, url: str = "") -> None:
        if self.source is not None and self.source is not self.phone:
            self.source.close()
        if kind == "phone":
            self.source = self.phone
        elif kind == "url":
            if not url:
                raise ValueError("url source needs a stream url")
            self.source = UrlSource(url)
        elif kind == "demo":
            self.source = DemoSource(self.settings)
        else:
            raise ValueError(f"unknown source '{kind}'")
        # The synthetic scene is rendered for a low robot camera with exact metric geometry, so it
        # runs with its own camera height and identity depth calibration; the user's values come
        # back when switching to a real source.
        if kind == "demo" and self._saved is None:
            st = self.settings
            self._saved = (st.camera_height_m, st.depth_scale, st.depth_shift)
            st.camera_height_m, st.depth_scale, st.depth_shift = DemoSource.CAMERA_HEIGHT_M, 1.0, 0.0
        elif kind != "demo" and self._saved is not None:
            st = self.settings
            st.camera_height_m, st.depth_scale, st.depth_shift = self._saved
            self._saved = None
        self.source_kind, self.last_seq = kind, -1
        self.last_frame_wall = time.time()
        log.info("source -> %s %s", kind, url)

    def step(self) -> Optional[dict]:
        """Runs in a worker thread: grab latest frame, process it. None = nothing new."""
        frame, ts, seq = self.source.read()
        if frame is None or seq == self.last_seq:
            return None
        self.last_seq = seq
        self.last_frame_wall = time.time()
        try:
            return self.pipeline.process(frame, ts)
        except Exception as exc:  # noqa: BLE001 - SRS: inference failure -> HOLD
            log.exception("inference failed")
            return self.pipeline.failsafe_result(f"INFERENCE FAILURE ({type(exc).__name__})")


state: State


async def broadcast(payload: dict) -> None:
    if not state.clients:
        return
    text = json.dumps(payload)
    dead = []
    for ws in list(state.clients):
        try:
            await asyncio.wait_for(ws.send_text(text), timeout=1.0)
        except Exception:  # noqa: BLE001
            dead.append(ws)
    for ws in dead:
        state.clients.discard(ws)


async def processing_loop() -> None:
    loop = asyncio.get_running_loop()
    while True:
        result = await loop.run_in_executor(None, state.step)
        if result is not None:
            await broadcast(result)
            continue
        now = time.time()
        if now - state.last_frame_wall > state.settings.stale_timeout_s and now - state.last_failsafe > 0.5:
            state.last_failsafe = now
            msg = "VIDEO STREAM LOST" if state.last_seq >= 0 else f"WAITING FOR VIDEO ({state.source_kind})"
            await broadcast(state.pipeline.failsafe_result(msg))
        await asyncio.sleep(0.01)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global state
    state = State()
    task = asyncio.create_task(processing_loop())
    yield
    task.cancel()
    if state.source is not None:
        state.source.close()


app = FastAPI(title="Drone Nav Web AI", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


@app.get("/phone")
def phone_page():
    return FileResponse(FRONTEND / "phone.html")


@app.get("/api/health")
def health():
    return {"ok": True, "source": state.source_kind, "detector": state.pipeline.detector.name,
            "depth": state.pipeline.depth.backend, "clients": len(state.clients)}


@app.get("/api/config")
def get_config():
    return {"settings": state.settings.public_dict(), "editable": list(EDITABLE), "source": state.source_kind}


class ConfigUpdate(BaseModel):
    values: dict


@app.post("/api/config")
def set_config(update: ConfigUpdate):
    applied = {}
    for k, v in update.values.items():
        if k not in EDITABLE:
            raise HTTPException(400, f"'{k}' is not editable")
        try:
            applied[k] = EDITABLE[k](v)
        except (TypeError, ValueError):
            raise HTTPException(400, f"bad value for {k}")
    if applied.get("warn_distance_m", state.settings.warn_distance_m) <= \
            applied.get("safety_distance_m", state.settings.safety_distance_m):
        raise HTTPException(400, "warn_distance_m must be greater than safety_distance_m")
    for k, v in applied.items():
        setattr(state.settings, k, v)
    return {"applied": applied}


class SourceUpdate(BaseModel):
    kind: str
    url: str = ""


@app.post("/api/source")
def set_source(update: SourceUpdate):
    try:
        state.set_source(update.kind, update.url)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"source": state.source_kind}


class CalibrateRequest(BaseModel):
    known_distance_m: float


@app.post("/api/calibrate/depth")
def calibrate_depth(req: CalibrateRequest):
    if req.known_distance_m <= 0:
        raise HTTPException(400, "distance must be > 0")
    if state.source_kind == "demo":
        raise HTTPException(409, "calibrate with a real camera source (phone or url), not the demo scene")
    try:
        return state.pipeline.calibrate_scale(req.known_distance_m)
    except ValueError as exc:
        raise HTTPException(409, str(exc))


@app.websocket("/ws/phone")
async def ws_phone(ws: WebSocket):
    await ws.accept()
    if state.source_kind != "phone":
        state.set_source("phone")           # a phone connected: switch to it automatically
    log.info("phone connected")
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes"):
                state.phone.push(msg["bytes"])
    except WebSocketDisconnect:
        pass
    log.info("phone disconnected")


@app.websocket("/ws/dashboard")
async def ws_dashboard(ws: WebSocket):
    await ws.accept()
    state.clients.add(ws)
    await ws.send_text(json.dumps({"type": "hello", "source": state.source_kind,
                                   "settings": state.settings.public_dict()}))
    try:
        while True:
            data = json.loads(await ws.receive_text())
            if data.get("type") == "config":
                for k, v in data.get("values", {}).items():
                    if k in EDITABLE:
                        try:
                            setattr(state.settings, k, EDITABLE[k](v))
                        except (TypeError, ValueError):
                            pass
    except WebSocketDisconnect:
        pass
    finally:
        state.clients.discard(ws)
