"""Self-contained browser teleop UI: three camera views + keyboard control.

Standard library only (http.server + PIL, both already in the Isaac runtime):
  - GET  /                 -> HTML page with 3 live camera streams and key capture
  - GET  /frame?cam=NAME   -> latest JPEG for that camera
  - POST /key?k=KEY&v=down|up -> keyboard state from the browser
  - GET  /keys             -> current pressed-key timestamps (for the control loop)

No Kit Remote, no UDP tunnel, no extra packages. Each user runs an independent
teleop process with its own --viewer-port; the browser only needs that port
forwarded (VSCode) or reachable. robot_tasks is never imported here.
"""

from __future__ import annotations

import io
import json
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

INDEX = """<!doctype html><html><head><meta charset="utf-8">
<title>R5 teleop</title>
<style>
body{background:#111;color:#e8e8e8;font:14px sans-serif;margin:0;padding:10px}
h3{margin:4px 0 10px;font-weight:500}
.grid{display:flex;flex-wrap:wrap;gap:8px}
.cell{border:1px solid #333;padding:4px;background:#000}
.cell b{display:block;color:#9cf;margin-bottom:4px;font-size:12px}
img{max-width:560px;display:block;background:#000}
.help{margin-top:12px;color:#aaa;line-height:1.7;font-size:13px}
kbd{background:#222;border:1px solid #444;border-radius:3px;padding:1px 5px;color:#ddd}
#state{color:#6c6;font-weight:500}
#evt{margin-top:8px;padding:6px 10px;border-radius:4px;font-weight:500;min-height:20px}
#evt.ok{color:#6c6}
#evt.reject{background:#4a1c1c;color:#ffb4b4;border:1px solid #a44}
</style></head><body>
<h3>R5 teleop <span id="state">connecting…</span></h3>
<div class="grid" id="g"></div>
<div id="evt" class="ok">状态正常</div>
<div class="help">
<b>操作</b>：先按 <kbd>L</kbd>/<kbd>R</kbd> 选左/右臂，再<b>长按</b>
移动键 <kbd>W</kbd>前 <kbd>S</kbd>后 <kbd>A</kbd>左 <kbd>D</kbd>右 <kbd>Q</kbd>上 <kbd>E</kbd>下（EEF 局部坐标）、
<kbd>Z</kbd>/<kbd>X</kbd> 合/开夹爪、<kbd>J</kbd>/<kbd>K</kbd> 腕顺/逆时针；<kbd>1</kbd>~<kbd>4</kbd> 速度 x1~x4。
松开即停。点此页面获得键盘焦点。
</div>
<script>
const cams = CAMERAS;
const g = document.getElementById('g');
const state = document.getElementById('state');
if (!cams.length) g.textContent = 'waiting for camera frames…';
for (const c of cams) {
  const d = document.createElement('div'); d.className='cell';
  d.innerHTML = '<b>'+c+'</b><img src="/frame?cam='+encodeURIComponent(c)+'">';
  g.appendChild(d);
}
setInterval(()=>{ document.querySelectorAll('img').forEach(i=>{
  const cam = decodeURIComponent((i.src.split('cam=')[1]||'').split('&')[0]);
  i.src = '/frame?cam='+encodeURIComponent(cam)+'&t='+Date.now();
});}, 200);
const KEYS = 'wasdqe zxjk lr 1234'.replace(/ /g,'').split('');
function send(k, v){ fetch('/key?k='+encodeURIComponent(k)+'&v='+v, {method:'POST'}).catch(()=>{}); }
document.addEventListener('keydown', e=>{
  const k = e.key.toLowerCase();
  if (KEYS.includes(k)) { e.preventDefault(); send(k,'down'); }
});
document.addEventListener('keyup', e=>{
  const k = e.key.toLowerCase();
  if (KEYS.includes(k)) { e.preventDefault(); send(k,'up'); }
});
const evt = document.getElementById('evt');
setInterval(()=>{ fetch('/keys').then(r=>r.json()).then(j=>{
  state.textContent = j.arm ? ('| arm='+j.arm+' speed=x'+j.speed) : '| select L/R';
  if (j.event && j.event.msg) {
    evt.className = 'reject';
    evt.textContent = '⚠ ' + j.event.msg;
  } else {
    evt.className = 'ok';
    evt.textContent = '状态正常';
  }
}).catch(()=>{});}, 400);
</script></body></html>""".encode("utf-8")


class _Handler(BaseHTTPRequestHandler):
    state = None  # type: ignore

    def log_message(self, *_):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/frame":
            q = urllib.parse.parse_qs(parsed.query)
            cam = (q.get("cam") or [""])[0]
            with self.state.lock:
                jpg = self.state.frames.get(cam)
            if jpg is None:
                self.send_response(404)
                self.end_headers()
                return
            self._send(200, jpg, "image/jpeg")
        elif parsed.path == "/keys":
            with self.state.lock:
                info = {
                    "arm": self.state.arm,
                    "speed": self.state.speed,
                    "event": dict(self.state.event),
                }
            self._send(200, json.dumps(info, ensure_ascii=False).encode("utf-8"), "application/json")
        else:
            with self.state.lock:
                cams = sorted(self.state.frames)
            body = INDEX.replace(b"CAMERAS", json.dumps(cams).encode())
            self._send(200, body, "text/html; charset=utf-8")

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/key":
            self.send_response(404)
            self.end_headers()
            return
        q = urllib.parse.parse_qs(parsed.query)
        k = (q.get("k") or [""])[0].lower()
        v = (q.get("v") or [""])[0]
        self.state.web_key(k, v)
        self._send(200, b"ok", "text/plain")


class BrowserViewer:
    """HTTP UI serving live camera frames and collecting keyboard state."""

    KEYS_ARM = {"l": "left", "r": "right"}
    KEYS_SPEED = {"1": 1, "2": 2, "3": 3, "4": 4}
    MOTION_KEYS = set("wasdqe") | {"z", "x", "j", "k"}

    def __init__(self, port=8080, host="0.0.0.0", jpeg_quality=80, min_interval_s=0.1):
        self.port = port
        self.host = host
        self.jpeg_quality = jpeg_quality
        self.min_interval = min_interval_s
        self.frames = {}
        self.held = {}          # key -> monotonic timestamp
        self.arm = None
        self.speed = 1
        self.grip = None        # pending normalized gripper command
        self.event = {"msg": "", "kind": "ok"}  # latest planner/IK status for the page
        self.lock = threading.Lock()
        self._last = 0.0
        self._httpd = None
        self._thread = None

    def open(self):
        handler = type("BoundHandler", (_Handler,), {"state": self})
        self._httpd = ThreadingHTTPServer((self.host, self.port), handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def web_key(self, k, v):
        with self.lock:
            if v == "down":
                if k in self.KEYS_ARM:
                    self.arm = self.KEYS_ARM[k]
                elif k in self.KEYS_SPEED:
                    self.speed = self.KEYS_SPEED[k]
                elif k in ("z", "x"):
                    self.grip = 0.0 if k == "z" else 1.0
                elif k in self.MOTION_KEYS:
                    self.held[k] = time.monotonic()
            elif v == "up":
                self.held.pop(k, None)

    def take_input(self, now, hold_timeout):
        """Return (arm, speed, held_keys, grip) snapshot for the control loop."""
        with self.lock:
            expired = [k for k, t in self.held.items() if now - t > hold_timeout]
            for k in expired:
                self.held.pop(k, None)
            return self.arm, self.speed, dict(self.held), self.grip

    def clear_grip(self):
        with self.lock:
            g, self.grip = self.grip, None
            return g

    def set_event(self, msg, kind="reject"):
        """Publish a planner/IK status message to the browser (thread-safe)."""
        with self.lock:
            self.event = {"msg": str(msg), "kind": kind}

    def clear_event(self):
        with self.lock:
            self.event = {"msg": "", "kind": "ok"}

    def publish(self, frames):
        now = time.monotonic()
        if now - self._last < self.min_interval:
            return
        self._last = now
        from PIL import Image

        for frame in frames:
            arr = np.frombuffer(frame.data, dtype=np.uint8).reshape(frame.height, frame.width, 3)
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="JPEG", quality=self.jpeg_quality)
            with self.lock:
                self.frames[frame.camera] = buf.getvalue()

    def close(self):
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
