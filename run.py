#!/usr/bin/env python3
"""Launcher.  python run.py [--source demo|phone|url] [--url RTSP_OR_MJPEG] [--https]

--https creates a self-signed certificate (needs `openssl`) so a phone on your Wi-Fi is
allowed to open its camera: browsers only grant camera access on https:// or localhost.
"""
import argparse
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def local_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def ensure_cert(ip: str):
    cert, key = ROOT / "certs" / "cert.pem", ROOT / "certs" / "key.pem"
    if cert.exists() and key.exists():
        return cert, key
    if not shutil.which("openssl"):
        sys.exit("openssl not found - install it, or use an IP-camera app instead (see README)")
    cert.parent.mkdir(exist_ok=True)
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "365",
         "-keyout", str(key), "-out", str(cert), "-subj", "/CN=drone-nav",
         "-addext", f"subjectAltName=IP:{ip},DNS:localhost,IP:127.0.0.1"],
        check=True, capture_output=True)
    return cert, key


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--source", choices=["demo", "phone", "url"], default=None)
    p.add_argument("--url", default="", help="RTSP / HTTP-MJPEG url for --source url")
    p.add_argument("--https", action="store_true", help="serve over HTTPS (self-signed) for phone camera access")
    a = p.parse_args()

    if a.source:
        os.environ["DEFAULT_SOURCE"] = a.source
    if a.url:
        os.environ["STREAM_URL"] = a.url
        os.environ.setdefault("DEFAULT_SOURCE", "url")

    import uvicorn

    ip = local_ip()
    scheme, kw = "http", {}
    if a.https:
        cert, key = ensure_cert(ip)
        scheme, kw = "https", {"ssl_certfile": str(cert), "ssl_keyfile": str(key)}
    print(f"\n  Dashboard (laptop): {scheme}://localhost:{a.port}/")
    print(f"  Phone camera page : {scheme}://{ip}:{a.port}/phone"
          + ("" if a.https else "   (phone camera needs --https)"))
    print("  Accept the browser's self-signed-certificate warning on the phone.\n" if a.https else "")
    uvicorn.run("backend.app:app", host=a.host, port=a.port, log_level="info", **kw)


if __name__ == "__main__":
    main()
