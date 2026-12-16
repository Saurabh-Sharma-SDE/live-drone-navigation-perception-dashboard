import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.app import app


def test_dashboard_receives_frames_and_config_roundtrip():
    with TestClient(app) as c:
        assert c.get("/").status_code == 200
        assert c.get("/phone").status_code == 200
        assert c.get("/api/health").json()["ok"]

        with c.websocket_connect("/ws/dashboard") as ws:
            assert ws.receive_json()["type"] == "hello"
            msg = ws.receive_json()
            while msg["status"] != "OK":              # skip any fail-safe frames during start-up
                msg = ws.receive_json()
            assert msg["nav"]["action"] in {"FORWARD", "STEER_LEFT", "STEER_RIGHT", "CLIMB_OR_CLEAR", "HOLD"}

        r = c.post("/api/config", json={"values": {"safety_distance_m": 1.4, "warn_distance_m": 2.5}})
        assert r.status_code == 200 and c.get("/api/config").json()["settings"]["safety_distance_m"] == 1.4
        assert c.post("/api/config", json={"values": {"warn_distance_m": 1.0}}).status_code == 400
        assert c.post("/api/config", json={"values": {"model_path": "x"}}).status_code == 400
        # calibrating against the synthetic demo scene is refused
        assert c.post("/api/calibrate/depth", json={"known_distance_m": 2.0}).status_code == 409


def test_phone_stream_switches_source_and_stream_loss_triggers_failsafe():
    img = np.full((480, 640, 3), 120, np.uint8)
    jpg = cv2.imencode(".jpg", img)[1].tobytes()
    with TestClient(app) as c:
        with c.websocket_connect("/ws/dashboard") as dash:
            dash.receive_json()
            with c.websocket_connect("/ws/phone") as ph:
                ph.send_bytes(jpg)
                for _ in range(40):
                    m = dash.receive_json()
                    if m["status"] == "OK" and c.get("/api/health").json()["source"] == "phone":
                        break
                else:
                    raise AssertionError("never received a processed phone frame")
            # calibration works on a real (phone) source and persists to the (temp) calibration file
            r = c.post("/api/calibrate/depth", json={"known_distance_m": 2.0})
            assert r.status_code == 200 and r.json()["scale"] > 0
            # phone stops sending -> stale timeout -> HOLD banner
            for _ in range(60):
                m = dash.receive_json()
                if m["status"] == "FAILSAFE":
                    break
            assert m["status"] == "FAILSAFE" and m["nav"]["action"] == "HOLD"
