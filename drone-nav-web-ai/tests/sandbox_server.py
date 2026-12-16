"""Minimal Starlette stand-in for backend/app.py, used ONLY to test the dashboard where
FastAPI / websockets cannot be installed. Same endpoints, HTTP-polling transport (no WebSockets)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import uvicorn
from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from backend.engine import Engine
from backend.config import ROOT

engine = Engine()
FE = ROOT / "frontend"
async def index(r): return FileResponse(FE / "index.html")
async def phone(r): return FileResponse(FE / "phone.html")
async def state(r): return JSONResponse(dict(config=engine.cfg.public(), **engine.info()))
async def packet(r):
    seq = int(r.query_params.get("seq", -1)); p = engine.packet
    return JSONResponse({"seq": seq, "unchanged": True} if p is None or p["seq"] <= seq else p)
async def config(r):
    changed = engine.cfg.update(await r.json()); return JSONResponse(dict(changed=changed, config=engine.cfg.public()))
async def source(r):
    engine.set_source(str((await r.json()).get("source", "demo"))); return JSONResponse(dict(ok=True, **engine.info()))
async def goal(r):
    b = await r.json(); return JSONResponse(dict(changed=engine.cfg.update({"goal_x_m": b.get("x", 0), "goal_z_m": b.get("z", 8)})))
async def calibrate(r):
    b = await r.json(); return JSONResponse(engine.calibrate(int(b["obstacle_id"]), float(b["true_distance_m"])))
async def calreset(r):
    engine.cfg.update({"depth_scale": 1.0, "depth_shift": 0.0}); return JSONResponse(dict(ok=True))
from contextlib import asynccontextmanager
@asynccontextmanager
async def lifespan(app):
    engine.start(); yield; engine.stop()
app = Starlette(lifespan=lifespan, routes=[Route("/", index), Route("/phone", phone), Route("/api/state", state), Route("/api/packet", packet),
    Route("/api/config", config, methods=["POST"]), Route("/api/source", source, methods=["POST"]), Route("/api/goal", goal, methods=["POST"]),
    Route("/api/calibrate", calibrate, methods=["POST"]), Route("/api/calibrate/reset", calreset, methods=["POST"]),
    Mount("/static", StaticFiles(directory=FE))])
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]) if len(sys.argv) > 1 else 8765, log_level="warning")
