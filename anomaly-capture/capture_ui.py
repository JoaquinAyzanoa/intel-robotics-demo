# /// script
# requires-python = ">=3.10"
# dependencies = ["flask>=3", "opencv-python-headless>=4.9", "numpy"]
# ///
"""Anomaly dataset capture UI.

Live camera preview in the browser with GOOD / DEFECT buttons that save
photos straight into an Anomalib Folder-dataset layout:

    <out>/good/*.png      cropped to the inspection area (if one is drawn)
    <out>/defect/*.png
    <out>/_full/<label>/  uncropped originals, so you can re-crop later

Run:
    uv run anomaly-capture/capture_ui.py
Then open http://127.0.0.1:8765

Keys: G = good, D = defect, Z = undo last photo.
Close the camera in Physical AI Studio first: only one program can use it.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
from flask import Flask, Response, abort, jsonify, request, send_from_directory

LABELS = ("good", "defect")
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
NAME_RE = re.compile(r"^[\w.-]+$")


class Camera:
    """Keeps the newest frame from one V4L2 camera in a background thread."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cap: cv2.VideoCapture | None = None
        self.index: int | None = None
        self.frame = None
        self.seq = 0
        self.error: str | None = None
        threading.Thread(target=self._loop, daemon=True).start()

    def open(self, index: int | None, width: int | None = None, height: int | None = None) -> bool:
        with self.lock:
            if self.cap is not None:
                self.cap.release()
            self.cap, self.index, self.frame, self.error = None, None, None, None
            if index is None:
                return True
            cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
            if not cap.isOpened():
                self.error = f"Cannot open camera {index}. Is Studio or another app using it?"
                return False
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            if width and height:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.cap, self.index = cap, index
            return True

    def _loop(self) -> None:
        fails = 0
        while True:
            ok = False
            with self.lock:
                if self.cap is not None:
                    ok, frame = self.cap.read()
                    if ok:
                        self.frame, fails, self.error = frame, 0, None
                        self.seq += 1
                    else:
                        fails += 1
                        if fails > 30:
                            self.error = "Camera gives no frames. Is Studio or another app using it?"
            if not ok:
                time.sleep(0.05)

    def latest(self):
        f = self.frame
        return None if f is None else f.copy()


def list_cameras() -> list[dict]:
    cams = []
    for p in Path("/sys/class/video4linux").glob("video*"):
        idx = int(re.findall(r"\d+$", p.name)[0])
        try:
            if int((p / "index").read_text().strip()) != 0:
                continue  # metadata node, not a picture stream
        except (OSError, ValueError):
            pass
        try:
            name = (p / "name").read_text().strip()
        except OSError:
            name = p.name
        cams.append({"index": idx, "name": f"/dev/video{idx} - {name}"})
    return sorted(cams, key=lambda c: c["index"])


def create_app(out: Path, cam: Camera, cfg_path: Path, cfg: dict) -> Flask:
    app = Flask(__name__)
    history: list[tuple[str, str]] = []

    def save_cfg() -> None:
        cfg_path.write_text(json.dumps(cfg, indent=2))

    def files(label: str) -> list[Path]:
        d = out / label
        if not d.exists():
            return []
        items = [p for p in d.iterdir() if p.suffix.lower() in IMG_EXT]
        return sorted(items, key=lambda p: p.stat().st_mtime, reverse=True)

    def state() -> dict:
        f = cam.frame
        return {
            "out": str(out),
            "camera": {
                "index": cam.index,
                "error": cam.error,
                "size": None if f is None else [int(f.shape[1]), int(f.shape[0])],
            },
            "roi": cfg.get("roi"),
            "counts": {lb: len(files(lb)) for lb in LABELS},
            "recent": {lb: [p.name for p in files(lb)[:8]] for lb in LABELS},
        }

    def check(label: str, name: str | None = None) -> None:
        if label not in LABELS or (name is not None and not NAME_RE.match(name)):
            abort(400)

    def delete(label: str, name: str) -> bool:
        removed = False
        for p in (out / label / name, out / "_full" / label / name):
            if p.exists():
                p.unlink()
                removed = True
        return removed

    @app.get("/")
    def index():
        return Response(PAGE, mimetype="text/html")

    @app.get("/stream")
    def stream():
        def gen():
            last = -1
            while True:
                f, seq = cam.frame, cam.seq
                if f is None or seq == last:
                    time.sleep(0.02)
                    continue
                last = seq
                ok, jpg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"

        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/cameras")
    def cameras():
        return jsonify(list_cameras())

    @app.get("/api/state")
    def get_state():
        return jsonify(state())

    @app.post("/api/camera")
    def set_camera():
        body = request.get_json(force=True)
        index = body.get("index")
        w, h = body.get("width"), body.get("height")
        ok = cam.open(None if index is None else int(index), w, h)
        cfg.update(camera=index, width=w, height=h)
        save_cfg()
        if not ok:
            return jsonify(error=cam.error, state=state()), 409
        return jsonify(state=state())

    @app.post("/api/roi")
    def set_roi():
        roi = request.get_json(force=True).get("roi")
        if roi is not None:
            roi = {k: min(1.0, max(0.0, float(roi[k]))) for k in ("x", "y", "w", "h")}
        cfg["roi"] = roi
        save_cfg()
        return jsonify(state=state())

    @app.post("/api/capture")
    def capture():
        label = request.get_json(force=True).get("label")
        check(label)
        frame = cam.latest()
        if frame is None:
            return jsonify(error="No camera picture yet. Pick a camera first."), 409
        name = f"{label}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}.png"
        roi = cfg.get("roi")
        img = frame
        if roi:
            H, W = frame.shape[:2]
            x0, y0 = int(roi["x"] * W), int(roi["y"] * H)
            x1, y1 = int((roi["x"] + roi["w"]) * W), int((roi["y"] + roi["h"]) * H)
            img = frame[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]
            full_dir = out / "_full" / label
            full_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(full_dir / name), frame)
        (out / label).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / label / name), img)
        history.append((label, name))
        return jsonify(saved=name, state=state())

    @app.post("/api/undo")
    def undo():
        while history:
            label, name = history.pop()
            if delete(label, name):
                return jsonify(removed=name, state=state())
        return jsonify(error="Nothing to undo in this session."), 409

    @app.post("/api/delete")
    def delete_one():
        body = request.get_json(force=True)
        label, name = body.get("label"), body.get("name")
        check(label, name)
        delete(label, name)
        return jsonify(state=state())

    @app.get("/img/<label>/<name>")
    def image(label: str, name: str):
        check(label, name)
        return send_from_directory(out / label, name, max_age=3600)

    return app


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Anomaly Capture</title>
<style>
:root{--bg:#0f1115;--panel:#181b22;--line:#2a2f3a;--text:#e6e8ec;--muted:#9aa3b2;--good:#239a5b;--bad:#d4383d;--accent:#4c8dff}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:14px/1.4 system-ui,sans-serif}
header{display:flex;gap:10px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);flex-wrap:wrap}
header h1{font-size:16px;margin:0 8px 0 0}
select,button{font:inherit;color:var(--text);background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:6px 10px}
button{cursor:pointer}button:hover{border-color:var(--accent)}button:disabled{opacity:.5;cursor:default}
main{display:grid;grid-template-columns:minmax(0,1fr) 360px;gap:16px;padding:16px}
@media(max-width:900px){main{grid-template-columns:1fr}}
.stage{position:relative;background:#000;border-radius:8px;overflow:hidden;align-self:start;min-height:240px}
.stage img{display:block;width:100%;height:auto}
.stage canvas{position:absolute;inset:0;width:100%;height:100%;cursor:crosshair;touch-action:none}
.flash{position:absolute;inset:0;background:#fff;opacity:0;pointer-events:none;transition:opacity .3s}
.nocam{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:var(--muted);text-align:center;padding:20px}
.side{display:flex;flex-direction:column;gap:12px}
.btns{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.big{font-size:22px;font-weight:700;padding:20px 10px;border:none;border-radius:10px;color:#fff}
.big.good{background:var(--good)}.big.bad{background:var(--bad)}
.big small{display:block;font-size:12px;font-weight:400;opacity:.9;margin-top:2px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px}
.card h2{font-size:13px;margin:0 0 8px;font-weight:600;display:flex;justify-content:space-between;align-items:baseline}
.card h2 .n{font-size:22px;font-variant-numeric:tabular-nums}
.thumbs{display:grid;grid-template-columns:repeat(4,1fr);gap:6px}
.thumb{position:relative}
.thumb img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:4px;display:block;background:#000}
.thumb button{position:absolute;top:2px;right:2px;padding:0 6px;font-size:12px;line-height:18px;background:rgba(0,0,0,.75);border:none}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.muted{color:var(--muted);font-size:12px}
.dot{width:10px;height:10px;border-radius:50%;display:inline-block}
#toast{position:fixed;bottom:16px;left:50%;transform:translateX(-50%);background:#2b2f38;border:1px solid var(--line);padding:8px 14px;border-radius:6px;display:none;max-width:90vw}
#toast.err{border-color:var(--bad)}
</style></head>
<body>
<header>
  <h1>Anomaly Capture</h1>
  <select id="cam"><option value="">No camera</option></select>
  <select id="res">
    <option value="">Camera default size</option>
    <option value="640x480">640 × 480</option>
    <option value="1280x720">1280 × 720</option>
    <option value="1920x1080">1920 × 1080</option>
  </select>
  <button id="refresh" title="Look for cameras again">↻</button>
  <span class="muted" id="info"></span>
</header>
<main>
  <div class="stage" id="stage">
    <img id="feed" alt="">
    <canvas id="overlay"></canvas>
    <div class="flash" id="flash"></div>
    <div class="nocam" id="nocam">Pick a camera above.<br>Close it in Physical AI Studio first.</div>
  </div>
  <div class="side">
    <div class="btns">
      <button class="big good" id="bGood">GOOD<small>key G</small></button>
      <button class="big bad" id="bBad">DEFECT<small>key D</small></button>
    </div>
    <div class="card">
      <div class="row">
        <label class="muted">Photos per click</label>
        <select id="burst"><option>1</option><option>3</option><option>5</option><option>10</option></select>
        <select id="interval" title="Time between photos in a burst">
          <option value="300">every 0.3 s</option><option value="700" selected>every 0.7 s</option><option value="1500">every 1.5 s</option>
        </select>
        <button id="undo">Undo (Z)</button>
      </div>
      <div class="row" style="margin-top:8px">
        <span class="muted" id="roiInfo">Drag on the picture to set the crop area.</span>
        <button id="clearRoi">Clear crop</button>
      </div>
    </div>
    <div class="card"><h2><span><span class="dot" style="background:var(--good)"></span> Good</span><span class="n" id="nGood">0</span></h2><div class="thumbs" id="tGood"></div></div>
    <div class="card"><h2><span><span class="dot" style="background:var(--bad)"></span> Defect</span><span class="n" id="nBad">0</span></h2><div class="thumbs" id="tBad"></div></div>
    <div class="muted" id="outInfo"></div>
  </div>
</main>
<div id="toast"></div>
<script>
const $ = s => document.querySelector(s);
const img = $('#feed'), cv = $('#overlay'), ctx = cv.getContext('2d');
let roi = null, drag = null, busy = false, toastT;
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function api(path, body) {
  const opt = body === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)};
  const r = await fetch(path, opt);
  const j = await r.json().catch(() => ({}));
  if (j.state) render(j.state);
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
function toast(msg, err) {
  const t = $('#toast'); t.textContent = msg; t.className = err ? 'err' : ''; t.style.display = 'block';
  clearTimeout(toastT); toastT = setTimeout(() => t.style.display = 'none', err ? 5000 : 1500);
}
function flash() { const f = $('#flash'); f.style.transition = 'none'; f.style.opacity = .7; requestAnimationFrame(() => { f.style.transition = 'opacity .3s'; f.style.opacity = 0; }); }

function thumbs(el, label, names) {
  el.innerHTML = '';
  for (const n of names) {
    const d = document.createElement('div'); d.className = 'thumb';
    const i = document.createElement('img'); i.src = `/img/${label}/${encodeURIComponent(n)}`; i.title = n; i.loading = 'lazy';
    const b = document.createElement('button'); b.textContent = '×'; b.title = 'Delete this photo';
    b.onclick = () => api('/api/delete', {label, name: n}).catch(e => toast(e.message, true));
    d.append(i, b); el.append(d);
  }
}
function render(s) {
  $('#nGood').textContent = s.counts.good; $('#nBad').textContent = s.counts.defect;
  thumbs($('#tGood'), 'good', s.recent.good); thumbs($('#tBad'), 'defect', s.recent.defect);
  $('#outInfo').textContent = 'Saving to ' + s.out;
  const c = s.camera;
  $('#info').textContent = c.error ? c.error : (c.size ? `${c.size[0]} × ${c.size[1]}` : '');
  $('#info').style.color = c.error ? 'var(--bad)' : '';
  $('#nocam').style.display = c.index === null || c.index === undefined ? 'flex' : 'none';
  if (c.index !== null && c.index !== undefined && $('#cam').value !== String(c.index)) $('#cam').value = String(c.index);
  if (!drag) { roi = s.roi; draw(); }
  $('#roiInfo').textContent = roi ? `Crop: ${Math.round(roi.w*100)}% × ${Math.round(roi.h*100)}% of the picture` : 'Drag on the picture to set the crop area.';
}

function draw() {
  const w = cv.clientWidth, h = cv.clientHeight, d = devicePixelRatio || 1;
  cv.width = w * d; cv.height = h * d; ctx.setTransform(d, 0, 0, d, 0, 0); ctx.clearRect(0, 0, w, h);
  const r = drag ? box(drag) : roi; if (!r) return;
  ctx.fillStyle = 'rgba(0,0,0,.5)'; ctx.fillRect(0, 0, w, h);
  ctx.clearRect(r.x*w, r.y*h, r.w*w, r.h*h);
  ctx.strokeStyle = '#4c8dff'; ctx.lineWidth = 2; ctx.strokeRect(r.x*w, r.y*h, r.w*w, r.h*h);
}
const pos = e => { const b = cv.getBoundingClientRect(); return {x: Math.min(1, Math.max(0, (e.clientX-b.left)/b.width)), y: Math.min(1, Math.max(0, (e.clientY-b.top)/b.height))}; };
const box = d => ({x: Math.min(d.a.x, d.b.x), y: Math.min(d.a.y, d.b.y), w: Math.abs(d.a.x-d.b.x), h: Math.abs(d.a.y-d.b.y)});
cv.addEventListener('pointerdown', e => { cv.setPointerCapture(e.pointerId); const p = pos(e); drag = {a: p, b: p}; draw(); });
cv.addEventListener('pointermove', e => { if (drag) { drag.b = pos(e); draw(); } });
cv.addEventListener('pointerup', async () => {
  if (!drag) return; const r = box(drag); drag = null;
  if (r.w < 0.03 || r.h < 0.03) { draw(); return; }
  roi = r; draw(); await api('/api/roi', {roi: r}).then(() => toast('Crop area saved')).catch(e => toast(e.message, true));
});
new ResizeObserver(draw).observe(img);
addEventListener('resize', draw);

async function capture(label) {
  if (busy) return; busy = true; $('#bGood').disabled = $('#bBad').disabled = true;
  try {
    const n = +$('#burst').value, gap = +$('#interval').value;
    for (let i = 0; i < n; i++) {
      await api('/api/capture', {label}); flash();
      if (i < n - 1) await sleep(gap);
    }
  } catch (e) { toast(e.message, true); }
  finally { busy = false; $('#bGood').disabled = $('#bBad').disabled = false; }
}
async function undo() { try { const j = await api('/api/undo', {}); toast('Deleted ' + j.removed); } catch (e) { toast(e.message, true); } }

async function loadCameras() {
  const cams = await api('/api/cameras'); const sel = $('#cam'); const cur = sel.value;
  sel.innerHTML = '<option value="">No camera</option>' + cams.map(c => `<option value="${c.index}">${c.name}</option>`).join('');
  sel.value = cams.some(c => String(c.index) === cur) ? cur : '';
}
async function openCamera() {
  const v = $('#cam').value, [w, h] = ($('#res').value || 'x').split('x').map(Number);
  img.removeAttribute('src');
  try {
    await api('/api/camera', {index: v === '' ? null : +v, width: w || null, height: h || null});
    if (v !== '') img.src = '/stream?' + Date.now();
  } catch (e) { toast(e.message, true); }
}

$('#cam').onchange = openCamera; $('#res').onchange = openCamera;
$('#refresh').onclick = () => loadCameras().catch(e => toast(e.message, true));
$('#bGood').onclick = () => capture('good'); $('#bBad').onclick = () => capture('defect');
$('#undo').onclick = undo;
$('#clearRoi').onclick = () => api('/api/roi', {roi: null}).then(() => toast('Crop cleared')).catch(e => toast(e.message, true));
addEventListener('keydown', e => {
  if (e.target.tagName === 'SELECT' || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === 'g') capture('good'); else if (k === 'd') capture('defect'); else if (k === 'z') undo();
});

(async () => {
  await loadCameras();
  const s = await api('/api/state'); render(s);
  if (s.camera.index !== null && s.camera.index !== undefined) img.src = '/stream?' + Date.now();
  setInterval(() => api('/api/state').then(render).catch(() => {}), 3000);
})();
</script>
</body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_out = Path(__file__).resolve().parent.parent / "data/datasets/bricks"
    ap.add_argument("--out", default=str(default_out), help="dataset folder (default: data/datasets/bricks)")
    ap.add_argument("--camera", type=int, help="camera number to open at start, e.g. 2 for /dev/video2")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    out = Path(args.out).expanduser().resolve()
    for lb in LABELS:
        (out / lb).mkdir(parents=True, exist_ok=True)
    cfg_path = out / "capture_config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}

    cam = Camera()
    index = args.camera if args.camera is not None else cfg.get("camera")
    if index is not None:
        cam.open(int(index), cfg.get("width"), cfg.get("height"))
        cfg["camera"] = int(index)

    print(f"Saving photos to {out}")
    print(f"Open http://{args.host}:{args.port}  (keys: G good, D defect, Z undo)")
    create_app(out, cam, cfg_path, cfg).run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
