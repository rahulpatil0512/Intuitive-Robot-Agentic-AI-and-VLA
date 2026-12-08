"""The app window: a small local web server + a browser window in app mode.

    python main.py app            (or double-click start_robot.bat)
    python main.py app --sim      no arm, no camera: a pretend table

Only this PC can open it (it listens on 127.0.0.1). Nothing new to install: Python's own
http.server, the page in robot/app/web/, and Edge (or Chrome) as the window. Closing the window,
the "End session" button, saying "goodbye" or Ctrl+C in the terminal all end the session the
same way: the arm goes home, the torque goes off, every model is stopped.

API (JSON): GET /api/state /api/layout /api/feed?since=N, GET /api/stream (server-sent events),
GET /video?cam=overhead|wrist (MJPEG), POST /api/start /api/say /api/stop /api/control /api/mute /api/talk
/api/table /api/end.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse

from robot.app.robot_app import RobotApp

log = logging.getLogger(__name__)
WEB = Path(__file__).resolve().parent / "web"
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".js": "application/javascript; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png",
         ".ico": "image/x-icon"}


class _QuietServer(ThreadingHTTPServer):
    """A closed or reloaded page drops its connections: that is normal, not an error to print."""

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError)):
            return
        log.exception("request from %s failed", client_address)


class AppServer:
    def __init__(self, app: RobotApp, port: int = 8765) -> None:
        self.app = app
        self.port = _free_port(port)
        self.url = f"http://127.0.0.1:{self.port}/"
        self._loading: Optional[threading.Thread] = None
        self._placeholder: Dict[str, bytes] = {}
        self.clients = 0                 # open pages (each keeps one event stream open)
        self.ever_connected = False
        self.last_client = time.monotonic()
        self._clients_lock = threading.Lock()
        handler = _make_handler(self)
        self.httpd = _QuietServer(("127.0.0.1", self.port), handler)
        self.httpd.daemon_threads = True
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------ control --
    def start(self) -> "AppServer":
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="app-server", daemon=True)
        self._thread.start()
        return self

    def begin_loading(self) -> bool:
        if self._loading is not None or self.app.stage != "start":
            return False
        self._loading = threading.Thread(target=self.app.load, name="loading", daemon=True)
        self._loading.start()
        return True

    def end(self) -> None:
        self.app.ended.set()

    def client(self, delta: int) -> None:
        with self._clients_lock:
            self.clients += delta
            self.ever_connected = True
            self.last_client = time.monotonic()

    def window_gone(self, grace_s: float = 6.0) -> bool:
        """True when a page was open and none has been for grace_s (the window was closed)."""
        with self._clients_lock:
            return self.ever_connected and self.clients <= 0 and time.monotonic() - self.last_client > grace_s

    def stop(self) -> None:
        try:
            self.httpd.shutdown()
            self.httpd.server_close()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------- frames --
    def jpeg(self, cam: str) -> bytes:
        import cv2
        img = self.app.frame(cam)
        if img is None:
            return self.placeholder(cam)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        return buf.tobytes() if ok else self.placeholder(cam)

    def placeholder(self, cam: str) -> bytes:
        if cam not in self._placeholder:
            import cv2
            import numpy as np
            img = np.full((480, 640, 3), (32, 22, 16), np.uint8)
            ok, buf = cv2.imencode(".jpg", img)
            self._placeholder[cam] = buf.tobytes()
        return self._placeholder[cam]


def _make_handler(server: AppServer):
    app = server.app

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:   # quiet terminal
            return

        # -------------------------------------------------------- helpers --
        def _send(self, code: int, body: bytes, ctype: str, extra: Optional[Dict[str, str]] = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: Any, code: int = 200) -> None:
            self._send(code, json.dumps(data, default=str).encode("utf-8"), "application/json")

        def _body(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0:
                return {}
            try:
                return json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            except (ValueError, UnicodeDecodeError):
                return {}

        # ------------------------------------------------------------ GET --
        def do_GET(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path in ("/", "/index.html"):
                    return self._static("index.html")
                if u.path.startswith("/static/"):
                    return self._static(u.path[len("/static/"):])
                if u.path == "/api/state":
                    return self._json(app.state())
                if u.path == "/api/layout":
                    return self._json(app.layout())
                if u.path == "/api/feed":
                    return self._json(app.feed.since(int((q.get("since") or ["0"])[0] or 0)))
                if u.path == "/api/stream":
                    return self._stream(int((q.get("since") or ["0"])[0] or 0))
                if u.path == "/video":
                    return self._video((q.get("cam") or ["overhead"])[0])
                if u.path == "/snapshot":
                    return self._send(200, server.jpeg((q.get("cam") or ["overhead"])[0]), "image/jpeg")
                if u.path == "/favicon.ico":
                    return self._static("icon.svg")
                self._send(404, b"not found", "text/plain")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def _static(self, name: str) -> None:
            f = (WEB / name).resolve()
            if WEB not in f.parents or not f.is_file():
                return self._send(404, b"not found", "text/plain")
            self._send(200, f.read_bytes(), TYPES.get(f.suffix, "application/octet-stream"))

        def _stream(self, since: int) -> None:
            """Server-sent events: the state 4x per second, conversation lines as they come."""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            last = since
            server.client(+1)
            try:
                while not app.ended.is_set():
                    items = app.feed.since(last)
                    if items:
                        last = items[-1]["id"]
                        self.wfile.write(b"event: feed\ndata: " + json.dumps(items, default=str).encode() + b"\n\n")
                    self.wfile.write(b"event: state\ndata: " + json.dumps(app.state(), default=str).encode()
                                     + b"\n\n")
                    self.wfile.flush()
                    time.sleep(0.25)
                self.wfile.write(b"event: ended\ndata: {}\n\n")
                self.wfile.flush()
            finally:
                server.client(-1)

        def _video(self, cam: str) -> None:
            """MJPEG: the newest camera picture, ~15 per second."""
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            while not app.ended.is_set():
                t0 = time.monotonic()
                data = server.jpeg(cam)
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
                self.wfile.flush()
                time.sleep(max(0.01, 1 / 15 - (time.monotonic() - t0)))

        # ----------------------------------------------------------- POST --
        def do_POST(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            body = self._body()
            try:
                if u.path == "/api/start":
                    why = app.choose_model(str(body.get("model") or ""))
                    if why:
                        return self._json({"ok": False, "error": why})
                    return self._json({"ok": server.begin_loading()})
                if u.path == "/api/say":
                    return self._json({"result": app.say(str(body.get("text") or ""))})
                if u.path == "/api/stop":
                    app.stop()
                    return self._json({"ok": True})
                if u.path == "/api/control":
                    app.control(str(body.get("action") or ""))
                    return self._json({"ok": True})
                if u.path == "/api/mute":
                    app.mute(bool(body.get("on")))
                    return self._json({"ok": True})
                if u.path == "/api/talk":
                    app.talk(bool(body.get("down")))
                    return self._json({"ok": True})
                if u.path == "/api/table":
                    return self._json({"result": app.sim_table(str(body.get("text") or ""))})
                if u.path == "/api/end":
                    self._json({"ok": True})
                    server.end()
                    return
                self._send(404, b"not found", "text/plain")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except Exception as exc:  # noqa: BLE001
                log.exception("request failed")
                self._json({"error": str(exc)}, 500)

    return Handler


# ================================================================ window ===
def _free_port(preferred: int) -> int:
    for port in (preferred, *range(preferred + 1, preferred + 20)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _browser() -> Optional[str]:
    candidates = [
        os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%LocalAppData%\Google\Chrome\Application\chrome.exe"),
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    for name in ("msedge", "chrome", "google-chrome", "chromium"):
        found = shutil.which(name)
        if found:
            return found
    return None


class Window:
    """Edge/Chrome in app mode (no tabs, no address bar), with its own profile so that it is
    its own process: when you close the window, the process ends and so does the session."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.proc: Optional[subprocess.Popen] = None
        self.profile = Path(tempfile.gettempdir()) / "intuitive_robot_window"

    def open(self) -> bool:
        exe = _browser()
        if exe is None:
            webbrowser.open(self.url)
            return False
        self.profile.mkdir(parents=True, exist_ok=True)
        args = [exe, f"--app={self.url}", f"--user-data-dir={self.profile}", "--window-size=1500,940",
                "--no-first-run", "--no-default-browser-check", "--disable-features=Translate",
                "--autoplay-policy=no-user-gesture-required"]
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self.proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     creationflags=flags)
        return True

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def run_app(cfg: Dict[str, Any], sim: Optional[str] = None, voice: bool = True, listen: bool = True,
            open_window: bool = True, port: int = 8765, auto_start: bool = False) -> int:
    """Start the app window and keep the robot running until the session ends."""
    app = RobotApp(cfg, sim=sim, voice=voice, listen=listen, window=False)
    server = AppServer(app, port).start()
    print(f"\nIntuitive Robot app: {server.url}")
    print("The window opens now. End the session there (End session), by saying 'goodbye',")
    print("or press Ctrl+C here. The arm then goes home and its motors switch off.\n")
    win = Window(server.url)
    if open_window:
        win.open()
    else:
        print("(no window opened: open the address above in a browser)")
    if auto_start:
        server.begin_loading()
    last_stage = ""
    try:
        while not app.ended.wait(0.3):
            if app.stage != last_stage:
                last_stage = app.stage
                if last_stage == "ready":
                    print(f"Ready in {app.load_s} s.")
                elif last_stage == "failed":
                    print(f"[ERROR] {app.error}")
            if open_window and server.window_gone():
                print("Window closed.")
                break
    except KeyboardInterrupt:
        print()
    print("Ending the session (arm home, motors off) ...")
    try:
        if server._loading is not None and server._loading.is_alive():
            # never tear down half-loaded parts (the arm could stay powered): finish loading first
            print("  (waiting until loading has finished, then closing everything)")
            server._loading.join(timeout=600)
        app.close()
    finally:
        server.stop()
        win.close()
    print("Session ended.")
    return 0 if app.stage != "failed" else 1
