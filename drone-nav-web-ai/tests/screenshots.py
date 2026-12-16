"""Capture dashboard screenshots with Playwright (run while a server is up on :PORT)."""
import sys, time
from playwright.sync_api import sync_playwright
port = sys.argv[1] if len(sys.argv) > 1 else "8765"
out = sys.argv[2] if len(sys.argv) > 2 else "docs/screenshots"
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1600, "height": 900}, device_scale_factor=1)
    errs = []; pg.on("pageerror", lambda e: errs.append(str(e))); pg.on("console", lambda m: m.type == "error" and errs.append(m.text))
    pg.goto(f"http://localhost:{port}/"); pg.wait_for_timeout(2500)
    pg.screenshot(path=f"{out}/dashboard_forward.png")
    # wait for the box to approach (cycle 24 s, WARNING around t~15, BLOCKED ~t>=20)
    t0 = time.time(); shot = set()
    while time.time() - t0 < 40:
        a = pg.inner_text("#action"); z = pg.inner_text("#zc .st")
        if "WARNING" in z and "warn" not in shot: pg.screenshot(path=f"{out}/dashboard_warning.png"); shot.add("warn")
        if ("STEER" in a or "CLIMB" in a) and "steer" not in shot: pg.wait_for_timeout(600); pg.screenshot(path=f"{out}/dashboard_avoid.png"); shot.add("steer"); print("avoid:", a)
        if len(shot) == 2: break
        pg.wait_for_timeout(400)
    pg.click("#btnSettings"); pg.wait_for_timeout(500); pg.screenshot(path=f"{out}/dashboard_settings.png")
    print("shots:", shot, "| console/page errors:", [e for e in errs if "three" not in e.lower() and "ERR_" not in e][:5])
    b.close()
