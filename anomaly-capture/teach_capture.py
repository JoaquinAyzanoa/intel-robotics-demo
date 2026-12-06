"""Teach-and-replay photo collector for the SO-101 + 3 cameras.

1. TEACH: move the leader arm (the follower copies it). Press "Mark photo"
   at each inspection pose. The whole path is saved.
2. COLLECT: put a brick in place, choose Good or Defect, press Run.
   The follower replays the path by itself and takes the photos:
     - static cameras: one photo per run (at the start, or at every mark)
     - wrist camera:   one photo at every marked pose
   Photos go to  <out>/<good|defect>/<camera>[_p<N>]/run_<time>.png

It uses Physical AI Studio's own SO-101 driver, calibration and shared
camera service, read from Studio's database (Studio itself is not changed).
Cameras can stay open in Studio. The ARMS cannot: leave Studio's
teleoperation / recording page before pressing Connect.

Run with Studio's backend Python (it already has every library needed):
    ~/anomaly-capture/run_teach.sh            then open http://127.0.0.1:8766
"""

from __future__ import annotations

import argparse
import atexit
import glob
import json
import os
import re
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse

from physicalai.capture import create_camera
from physicalai_so101_plugin.calibration import SO101Calibration
from physicalai_so101_plugin.so101 import SO101

LABELS = ("good", "defect")
HZ = 30.0


class Stopped(Exception):
    pass


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "camera"


def crop_box(h: int, w: int, zoom: float, center=(0.5, 0.5)) -> tuple[int, int, int, int]:
    """x0, y0, width, height of a 1/zoom window around `center` (fractions), kept inside the picture."""
    zoom = max(1.0, zoom)
    ch, cw = max(1, round(h / zoom)), max(1, round(w / zoom))
    x0 = min(max(0, round(center[0] * w - cw / 2)), w - cw)
    y0 = min(max(0, round(center[1] * h - ch / 2)), h - ch)
    return x0, y0, cw, ch


def center_crop(img: np.ndarray, zoom: float, center=(0.5, 0.5)) -> np.ndarray:
    """Digital zoom around a chosen point (no upscaling)."""
    if zoom <= 1.0:
        return img
    x0, y0, cw, ch = crop_box(img.shape[0], img.shape[1], zoom, center)
    return img[y0:y0 + ch, x0:x0 + cw]


# ─── Studio configuration (read-only) ────────────────────────────────────────

def load_studio(storage: Path, env_name: str | None) -> dict:
    db = storage / "data" / "physicalai.db"
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        envs = con.execute(
            "select e.id, e.name, count(ec.camera_id) from project_environments e "
            "left join environment_cameras ec on ec.environment_id = e.id group by e.id order by e.created_at"
        ).fetchall()
        if not envs:
            raise SystemExit("No environments in Studio. Create one with the robots and cameras first.")
        if env_name:
            match = [e for e in envs if e[1] == env_name]
            if not match:
                raise SystemExit(f"Environment {env_name!r} not found. Known: {[e[1] for e in envs]}")
            env = match[0]
        else:
            env = max(envs, key=lambda e: e[2])  # the one with most cameras
        row = con.execute(
            "select robot_id, tele_operator_robot_id from environment_robots where environment_id = ?", (env[0],)
        ).fetchone()
        if not row or not row[1]:
            raise SystemExit(f"Environment {env[1]!r} has no follower + leader pair.")

        def robot(rid: str) -> dict:
            name, rtype, payload = con.execute(
                "select name, type, payload from project_robots where id = ?", (rid,)).fetchone()
            p = json.loads(payload)
            if not p.get("calibration"):
                raise SystemExit(f"{name} is not calibrated in Studio.")
            return {"name": name, "type": rtype, "port": p.get("connection_string"),
                    "serial": p.get("serial_number"), "calibration": p["calibration"],
                    "unit": p.get("unit", "normalized")}

        cams = []
        for name, driver, fp, payload in con.execute(
            "select c.name, c.driver, c.fingerprint, c.payload from project_cameras c "
            "join environment_cameras ec on ec.camera_id = c.id where ec.environment_id = ? order by c.name",
            (env[0],),
        ):
            cams.append({"name": name, "driver": driver, "fingerprint": json.loads(fp), "payload": json.loads(payload)})
        return {"environment": env[1], "follower": robot(row[0]), "leader": robot(row[1]), "cameras": cams}
    finally:
        con.close()


def resolve_port(r: dict) -> str:
    if r.get("serial"):
        hits = glob.glob(f"/dev/serial/by-id/*{r['serial']}*")
        if hits:
            return os.path.realpath(hits[0])
    return r["port"]


def port_users(dev: str) -> list[str]:
    real, me, users = os.path.realpath(dev), str(os.getpid()), []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or pid == me:
            continue
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                if os.path.realpath(f"/proc/{pid}/fd/{fd}") == real:
                    comm = Path(f"/proc/{pid}/comm").read_text().strip()
                    users.append(f"{comm} (pid {pid})")
                    break
        except OSError:
            pass
    return users


# ─── Cameras (Studio's shared camera service) ────────────────────────────────

class CameraWorker:
    def __init__(self, cfg: dict) -> None:
        self.name = cfg["name"]
        self.slug = slug(cfg["name"])
        p = cfg["payload"]
        kw = {k: p[k] for k in ("width", "height", "fps") if p.get(k)}
        if cfg["driver"] == "usb_camera":
            self.kind, kw["device"] = "uvc", cfg["fingerprint"]
        else:
            self.kind, kw["serial_number"] = cfg["driver"], cfg["fingerprint"].get("serial")
        self.kw = kw
        self.frame: np.ndarray | None = None
        self.frame_time = 0.0
        self.error: str | None = None
        threading.Thread(target=self._loop, daemon=True, name=f"cam-{self.slug}").start()

    def _loop(self) -> None:
        while True:
            cam = None
            try:
                # The shared camera service always delivers RGB (it ignores color_mode),
                # while OpenCV expects BGR: convert here so saved colors are correct.
                cam = create_camera(self.kind, shared=True, color_mode="rgb", **self.kw)
                cam.connect(timeout=10)
                self.error = None
                while True:
                    f = cam.read(timeout=3)
                    self.frame, self.frame_time = cv2.cvtColor(f.data, cv2.COLOR_RGB2BGR), time.monotonic()
            except Exception as e:  # reconnect forever
                self.error = f"{type(e).__name__}: {e}"[:200]
                try:
                    if cam is not None:
                        cam.disconnect()
                except Exception:
                    pass
                time.sleep(2)

    def fresh(self, after: float, timeout: float = 3.0) -> np.ndarray:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.frame is not None and self.frame_time > after:
                return self.frame.copy()
            time.sleep(0.01)
        raise RuntimeError(f"No new picture from {self.name} ({self.error or 'timeout'})")


# ─── The app ─────────────────────────────────────────────────────────────────

class Collector:
    def __init__(self, studio: dict, out: Path) -> None:
        self.studio, self.out = studio, out
        self.cfg_path = out / "teach_config.json"
        self.path_file = out / "teach_path.json"
        self.cfg = json.loads(self.cfg_path.read_text()) if self.cfg_path.exists() else {}
        self.cams = [CameraWorker(c) for c in studio["cameras"]]
        roles = self.cfg.setdefault("roles", {})
        for c in self.cams:
            roles.setdefault(c.slug, "wrist" if re.search(r"gripper|wrist|hand", c.name, re.I) else "static")
        zooms = self.cfg.setdefault("zoom", {})
        centers = self.cfg.setdefault("center", {})
        for c in self.cams:
            zooms.setdefault(c.slug, 1.0)
            centers.setdefault(c.slug, [0.5, 0.5])
        self.cfg.setdefault("static_when", "start")
        self.cfg.setdefault("speed", 1.0)
        self.cfg.setdefault("settle", 0.8)
        self.save_cfg()

        self.follower: SO101 | None = None
        self.leader: SO101 | None = None
        self.lock = threading.Lock()  # one job at a time
        self.stop = threading.Event()
        self.finish = threading.Event()
        self.mark_req = threading.Event()
        self.mode, self.message, self.error = "disconnected", "Press Connect.", None
        self.teach_marks: list[str] = []
        self.progress = None
        self.last_run: list[str] = []
        self.runs = {lb: 0 for lb in LABELS}

    def zoomf(self, c: CameraWorker) -> float:
        return float(self.cfg["zoom"].get(c.slug, 1.0))

    def crop(self, c: CameraWorker, img: np.ndarray) -> np.ndarray:
        return center_crop(img, self.zoomf(c), self.cfg["center"].get(c.slug, [0.5, 0.5]))

    def recenter(self, c: CameraWorker, u: float, v: float) -> None:
        """Move the crop so the clicked point (u, v in the current view) becomes its center."""
        if c.frame is None:
            raise HTTPException(409, f"No picture from {c.name} yet.")
        h, w = c.frame.shape[:2]
        x0, y0, cw, ch = crop_box(h, w, self.zoomf(c), self.cfg["center"].get(c.slug, [0.5, 0.5]))
        cx, cy = (x0 + u * cw) / w, (y0 + v * ch) / h
        self.cfg["center"][c.slug] = [round(min(1.0, max(0.0, cx)), 4), round(min(1.0, max(0.0, cy)), 4)]
        self.save_cfg()

    def save_cfg(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        self.cfg_path.write_text(json.dumps(self.cfg, indent=2))

    # hardware ---------------------------------------------------------------
    def connect(self) -> None:
        if self.follower is not None:
            return
        f, l = self.studio["follower"], self.studio["leader"]
        fp, lp = resolve_port(f), resolve_port(l)
        if fp == lp:
            raise RuntimeError("Follower and leader resolve to the same port.")
        for dev, who in ((fp, "follower"), (lp, "leader")):
            if not os.path.exists(dev):
                raise RuntimeError(f"The {who} arm is not plugged in ({dev}).")
            users = port_users(dev)
            if users:
                raise RuntimeError(
                    f"The {who} port {dev} is in use by {', '.join(users)}. "
                    "Leave Studio's teleoperation/recording page (or stop the backend) and try again.")
        leader = SO101(lp, calibration=SO101Calibration.from_dict(l["calibration"]), role="leader", unit=l["unit"])
        leader.connect()
        try:
            follower = SO101(fp, calibration=SO101Calibration.from_dict(f["calibration"]),
                             role="follower", unit=f["unit"])
            follower.connect()
        except Exception:
            leader.disconnect()
            raise
        self.leader, self.follower = leader, follower
        self.mode, self.message, self.error = "idle", "Connected. The follower holds its position.", None

    def disconnect(self) -> None:
        self.stop.set()
        with self.lock:
            for arm in (self.follower, self.leader):
                try:
                    if arm is not None:
                        arm.disconnect()
                except Exception:
                    pass
            self.follower = self.leader = None
            self.mode, self.message = "disconnected", "Disconnected. Studio can use the arms again."

    def pos(self, arm: SO101) -> np.ndarray:
        return np.asarray(arm.get_observation().joint_positions, dtype=np.float32)

    def hold(self) -> None:
        try:
            if self.follower is not None:
                self.follower.send_action(self.pos(self.follower))
        except Exception:
            pass

    def move_to(self, target: np.ndarray, speed: float = 35.0, min_time: float = 1.2) -> None:
        """Slow straight-line move in joint space (units: normalized per second)."""
        cur = self.pos(self.follower)
        dur = max(min_time, float(np.max(np.abs(target - cur))) / speed)
        n = max(1, int(dur * HZ))
        t0 = time.monotonic()
        for k in range(1, n + 1):
            self.check_stop()
            self.follower.send_action((cur + (target - cur) * (k / n)).astype(np.float32))
            self.sleep_until(t0 + k / HZ)

    def check_stop(self) -> None:
        if self.stop.is_set():
            raise Stopped

    def sleep_until(self, t: float) -> None:
        while True:
            self.check_stop()
            left = float(t) - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(left, 0.02))

    def start_job(self, fn, mode: str) -> None:
        if self.follower is None:
            raise HTTPException(409, "Connect the arms first.")
        if not self.lock.acquire(blocking=False):
            raise HTTPException(409, f"Busy ({self.mode}). Press STOP first.")
        self.stop.clear()
        self.finish.clear()
        self.mark_req.clear()
        self.mode, self.error = mode, None

        def run() -> None:
            try:
                fn()
                self.mode = "idle"
            except Stopped:
                self.hold()
                self.mode, self.message = "idle", "Stopped. The follower holds its position."
            except Exception as e:
                self.hold()
                self.mode, self.error = "error", f"{type(e).__name__}: {e}"
                self.message = "Something went wrong. Check the error, then try again."
            finally:
                self.progress = None
                self.lock.release()

        threading.Thread(target=run, daemon=True).start()

    # teach ------------------------------------------------------------------
    def teach(self) -> None:
        self.message = "Moving the follower to the leader's pose..."
        self.move_to(self.pos(self.leader))
        tdir = self.out / "_teach"
        tdir.mkdir(parents=True, exist_ok=True)
        for p in tdir.glob("*.png"):
            p.unlink()
        self.teach_marks = []
        samples, marks = [], []
        self.message = "Teaching: move the leader arm. Press 'Mark photo' (M) at each photo pose, then Finish."
        t0 = time.monotonic()
        k = 0
        while not self.finish.is_set():
            self.check_stop()
            target = self.pos(self.leader)
            self.follower.send_action(target)
            now = time.monotonic() - t0
            samples.append([round(now, 4), *[round(float(v), 3) for v in target]])
            if self.mark_req.is_set():
                self.mark_req.clear()
                marks.append(len(samples) - 1)
                n = len(marks)
                after = time.monotonic()
                for c in self.cams:
                    if self.cfg["roles"].get(c.slug) == "wrist":
                        try:
                            img = self.crop(c, c.fresh(after, timeout=1.0))
                            name = f"mark{n}_{c.slug}.png"
                            cv2.imwrite(str(tdir / name), img)
                            self.teach_marks.append(f"_teach/{name}")
                        except Exception:
                            pass
                self.message = f"Photo point {n} marked. Keep moving, mark more, or press Finish."
            k += 1
            self.sleep_until(t0 + k / HZ)
        if len(samples) < 10:
            raise RuntimeError("The path is too short. Teach again.")
        if not marks:
            raise RuntimeError("No photo point was marked. Teach again and press 'Mark photo' at the inspection pose.")
        data = {"created": datetime.now().isoformat(timespec="seconds"), "hz": HZ,
                "joints": SO101.JOINT_ORDER, "samples": samples, "marks": marks}
        self.path_file.write_text(json.dumps(data))
        self.message = f"Path saved: {samples[-1][0]:.1f} s, {len(marks)} photo point(s). Now choose Good/Defect and press Run."

    # replay -----------------------------------------------------------------
    def capture(self, label: str, cams: list[CameraWorker], suffix: str, stamp: str, after: float) -> None:
        for c in cams:
            img = self.crop(c, c.fresh(after))
            d = self.out / label / f"{c.slug}{suffix}"
            d.mkdir(parents=True, exist_ok=True)
            p = d / f"run_{stamp}.png"
            cv2.imwrite(str(p), img)
            self.last_run.append(str(p.relative_to(self.out)))

    def replay(self, label: str) -> None:
        data = json.loads(self.path_file.read_text())
        samples = np.asarray(data["samples"], dtype=np.float64)
        times, poses = samples[:, 0].tolist(), samples[:, 1:].astype(np.float32)
        marks = {idx: n for n, idx in enumerate(data["marks"], 1)}
        speed = float(self.cfg["speed"])
        settle = float(self.cfg["settle"])
        roles = self.cfg["roles"]
        static = [c for c in self.cams if roles.get(c.slug) == "static"]
        wrist = [c for c in self.cams if roles.get(c.slug) == "wrist"]
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.last_run = []

        self.message = "Moving to the start of the path..."
        self.move_to(poses[0])
        if static and self.cfg["static_when"] == "start":
            self.message = "Taking static-camera photos..."
            self.sleep_until(time.monotonic() + settle)
            self.capture(label, static, "", stamp, time.monotonic())

        self.message = f"Replaying the path ({label.upper()})..."
        t0, pause = time.monotonic(), 0.0
        for i in range(len(poses)):
            self.sleep_until(t0 + (times[i] - times[0]) / speed + pause)
            self.follower.send_action(poses[i])
            self.progress = {"step": i + 1, "total": len(poses)}
            if i in marks:
                n = marks[i]
                p0 = time.monotonic()
                self.message = f"Photo point {n}: settling..."
                self.sleep_until(p0 + settle)
                after = time.monotonic()
                shot = wrist + (static if self.cfg["static_when"] == "marks" else [])
                self.capture(label, shot, f"_p{n}", stamp, after)
                pause += time.monotonic() - p0
        self.runs[label] += 1
        self.message = f"Run done: {len(self.last_run)} photos saved as {label.upper()}. Place the next brick and press Run."

    # state ------------------------------------------------------------------
    def counts(self) -> dict:
        out = {}
        for lb in LABELS:
            d = self.out / lb
            out[lb] = {s.name: len(list(s.glob("*.png"))) for s in sorted(d.iterdir()) if s.is_dir()} if d.exists() else {}
        return out

    def state(self) -> dict:
        path = None
        if self.path_file.exists():
            try:
                d = json.loads(self.path_file.read_text())
                path = {"duration": d["samples"][-1][0], "marks": len(d["marks"]), "created": d["created"]}
            except Exception:
                path = None
        return {
            "mode": self.mode, "message": self.message, "error": self.error,
            "connected": self.follower is not None,
            "environment": self.studio["environment"],
            "arms": {k: f"{self.studio[k]['name']} ({resolve_port(self.studio[k])})" for k in ("follower", "leader")},
            "cameras": [{"name": c.name, "slug": c.slug, "role": self.cfg["roles"].get(c.slug), "zoom": self.zoomf(c),
                         "center": self.cfg["center"].get(c.slug),
                         "size": None if c.frame is None else list(self.crop(c, c.frame).shape[1::-1]),
                         "ok": c.error is None and c.frame is not None, "error": c.error} for c in self.cams],
            "settings": {k: self.cfg[k] for k in ("static_when", "speed", "settle")},
            "path": path, "teach_marks": self.teach_marks, "progress": self.progress,
            "counts": self.counts(), "last_run": self.last_run, "runs": self.runs, "out": str(self.out),
        }


def build_app(col: Collector) -> FastAPI:
    app = FastAPI()

    @app.get("/", response_class=HTMLResponse)
    def index():
        return PAGE

    @app.get("/api/state")
    def state():
        return col.state()

    @app.get("/stream/{cam_slug}")
    def stream(cam_slug: str):
        cam = next((c for c in col.cams if c.slug == cam_slug), None)
        if cam is None:
            raise HTTPException(404)

        def gen():
            last = 0.0
            while True:
                f, t = cam.frame, cam.frame_time
                if f is None or t == last:
                    time.sleep(0.03)
                    continue
                last = t
                f = col.crop(cam, f)
                h, w = f.shape[:2]
                if w > 640:
                    f = cv2.resize(f, (640, int(h * 640 / w)))
                ok, jpg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
                time.sleep(0.06)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/file")
    def file(p: str):
        target = (col.out / p).resolve()
        if col.out not in target.parents or not target.is_file():
            raise HTTPException(404)
        return FileResponse(target, headers={"Cache-Control": "no-cache"})

    @app.post("/api/connect")
    def connect():
        try:
            col.connect()
        except Exception as e:
            col.error = str(e)
            raise HTTPException(409, str(e))
        return col.state()

    @app.post("/api/disconnect")
    def disconnect():
        col.disconnect()
        return col.state()

    @app.post("/api/center")
    def center(body: dict = Body(...)):
        cam = next((c for c in col.cams if c.slug == body.get("slug")), None)
        if cam is None:
            raise HTTPException(404, "Unknown camera.")
        if body.get("reset") or "cx" in body:
            cx, cy = (0.5, 0.5) if body.get("reset") else (float(body["cx"]), float(body["cy"]))
            col.cfg["center"][cam.slug] = [round(min(1.0, max(0.0, cx)), 4), round(min(1.0, max(0.0, cy)), 4)]
            col.save_cfg()
        else:
            col.recenter(cam, min(1.0, max(0.0, float(body["u"]))), min(1.0, max(0.0, float(body["v"]))))
        return col.state()

    @app.post("/api/stop")
    def stop():
        col.stop.set()
        return col.state()

    @app.post("/api/teach/start")
    def teach_start():
        col.start_job(col.teach, "teaching")
        return col.state()

    @app.post("/api/teach/mark")
    def teach_mark():
        if col.mode != "teaching":
            raise HTTPException(409, "Start teaching first.")
        col.mark_req.set()
        return col.state()

    @app.post("/api/teach/finish")
    def teach_finish():
        col.finish.set()
        return col.state()

    @app.post("/api/run")
    def run(body: dict = Body(...)):
        label = body.get("label")
        if label not in LABELS:
            raise HTTPException(400, "Choose Good or Defect.")
        if not col.path_file.exists():
            raise HTTPException(409, "Teach a path first.")
        col.start_job(lambda: col.replay(label), "running")
        return col.state()

    @app.post("/api/settings")
    def settings(body: dict = Body(...)):
        roles = body.get("roles") or {}
        for c in col.cams:
            if roles.get(c.slug) in ("static", "wrist", "off"):
                col.cfg["roles"][c.slug] = roles[c.slug]
        for slug_, z in (body.get("zoom") or {}).items():
            if slug_ in col.cfg["zoom"]:
                col.cfg["zoom"][slug_] = min(4.0, max(1.0, float(z)))
        if body.get("static_when") in ("start", "marks"):
            col.cfg["static_when"] = body["static_when"]
        if body.get("speed") is not None:
            col.cfg["speed"] = min(1.5, max(0.25, float(body["speed"])))
        if body.get("settle") is not None:
            col.cfg["settle"] = min(3.0, max(0.2, float(body["settle"])))
        col.save_cfg()
        return col.state()

    return app


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Teach & Capture</title>
<style>
:root{--bg:#0f1115;--panel:#181b22;--line:#2a2f3a;--text:#e6e8ec;--muted:#9aa3b2;--good:#239a5b;--bad:#d4383d;--accent:#4c8dff;--warn:#d89b2b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 system-ui,sans-serif}
header{display:flex;gap:10px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);flex-wrap:wrap;position:sticky;top:0;background:var(--bg);z-index:5}
h1{font-size:16px;margin:0 6px 0 0}
button,select{font:inherit;color:var(--text);background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:7px 12px}
button{cursor:pointer}button:hover:not(:disabled){border-color:var(--accent)}button:disabled{opacity:.45;cursor:default}
.pill{padding:3px 10px;border-radius:99px;font-size:12px;font-weight:600;background:#2b2f38}
.pill.idle{background:#1f3b2c;color:#7ee2a8}.pill.teaching{background:#3b321a;color:#f3c96b}.pill.running{background:#1d2d4d;color:#8fb6ff}.pill.error{background:#4a1f22;color:#ff9a9d}
#stop{margin-left:auto;background:var(--bad);border:none;color:#fff;font-weight:800;padding:9px 22px;letter-spacing:.5px}
.msg{padding:8px 16px;color:var(--muted);border-bottom:1px solid var(--line)}.msg.err{color:#ff9a9d}
main{display:grid;grid-template-columns:minmax(0,1fr) 380px;gap:16px;padding:16px}
@media(max-width:1000px){main{grid-template-columns:1fr}}
.cams{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px;align-content:start}
.cam{background:var(--panel);border:1px solid var(--line);border-radius:8px;overflow:hidden}
.cam img{display:block;width:100%;aspect-ratio:16/9;object-fit:fill;background:#000}
.cam .bar{display:flex;align-items:center;gap:8px;padding:8px 10px}.cam .bar b{flex:1}
.side{display:flex;flex-direction:column;gap:12px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px}
.card h2{font-size:14px;margin:0 0 10px}.muted{color:var(--muted);font-size:12px}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}.row+.row{margin-top:10px}
.seg{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.seg button{padding:14px;font-size:18px;font-weight:700}
.seg button.on.good{background:var(--good);border-color:var(--good);color:#fff}.seg button.on.defect{background:var(--bad);border-color:var(--bad);color:#fff}
#run{width:100%;padding:16px;font-size:20px;font-weight:800;background:var(--accent);border:none;color:#fff;margin-top:10px}
.prog{height:6px;background:#2b2f38;border-radius:4px;overflow:hidden;margin-top:8px}.prog div{height:100%;background:var(--accent);width:0}
table{width:100%;border-collapse:collapse;font-size:13px}td{padding:3px 0;border-bottom:1px solid var(--line)}td:last-child{text-align:right;font-variant-numeric:tabular-nums}
.thumbs{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-top:8px}.thumbs img{width:100%;aspect-ratio:4/3;object-fit:cover;border-radius:4px;background:#000}
.dot{width:9px;height:9px;border-radius:50%;display:inline-block;background:var(--bad)}.dot.ok{background:var(--good)}
kbd{background:#2b2f38;border-radius:4px;padding:0 5px;font-size:11px}
</style></head><body>
<header>
  <h1>Teach &amp; Capture</h1>
  <span class="pill" id="mode">…</span>
  <button id="connect">Connect arms</button>
  <span class="muted" id="env"></span>
  <button id="stop" title="Esc">STOP <kbd>Esc</kbd></button>
</header>
<div class="msg" id="msg"></div>
<main>
  <div class="cams" id="cams"></div>
  <div class="side">
    <div class="card">
      <h2>1 · Teach the path</h2>
      <div class="muted">The follower copies the leader. Move to each inspection pose and press <b>Mark photo</b>.</div>
      <div class="row"><button id="tStart">Start teach</button><button id="tMark">📷 Mark photo <kbd>M</kbd></button><button id="tFinish">Finish</button></div>
      <div class="row muted" id="pathInfo"></div>
      <div class="thumbs" id="teachThumbs"></div>
    </div>
    <div class="card">
      <h2>2 · Collect photos</h2>
      <div class="seg"><button class="good" data-l="good">GOOD <kbd>G</kbd></button><button class="defect" data-l="defect">DEFECT <kbd>D</kbd></button></div>
      <button id="run">▶ Run <kbd>R</kbd></button>
      <div class="prog"><div id="bar"></div></div>
      <div class="row"><label class="muted">Speed</label>
        <select id="speed"><option value="0.5">0.5×</option><option value="0.75">0.75×</option><option value="1">1×</option><option value="1.25">1.25×</option><option value="1.5">1.5×</option></select>
        <label class="muted">Settle</label>
        <select id="settle"><option value="0.5">0.5 s</option><option value="0.8">0.8 s</option><option value="1.2">1.2 s</option><option value="2">2 s</option></select></div>
      <div class="row"><label class="muted">Static cameras photo</label>
        <select id="staticWhen"><option value="start">once, at the start of the run</option><option value="marks">at every photo point</option></select></div>
    </div>
    <div class="card"><h2>Photos saved</h2><table id="counts"></table><div class="muted" id="out" style="margin-top:6px"></div></div>
    <div class="card"><h2>Last run</h2><div class="thumbs" id="lastThumbs"></div></div>
  </div>
</main>
<script>
const $=s=>document.querySelector(s);
let S=null,label='good',built=false;
try{label=localStorage.getItem('label')||'good'}catch(e){}
async function api(p,b){const r=await fetch(p,b===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});
 const j=await r.json().catch(()=>({}));if(!r.ok){showErr(j.detail||r.statusText);throw new Error(j.detail)}render(j);return j}
function showErr(m){const e=$('#msg');e.textContent=m;e.className='msg err'}
function buildCams(s){const box=$('#cams');box.innerHTML='';
 for(const c of s.cameras){const d=document.createElement('div');d.className='cam';
  d.innerHTML=`<img src="/stream/${c.slug}" alt=""><div class="bar"><span class="dot" id="dot_${c.slug}"></span><b>${c.name}</b>
  <select class="role"><option value="static">Static</option><option value="wrist">Wrist (photo at marks)</option><option value="off">Off</option></select>
  <select class="zoom" title="Digital zoom: keeps the center of the picture"><option value="1">Zoom 1×</option><option value="1.5">1.5×</option><option value="2">2×</option><option value="2.5">2.5×</option><option value="3">3×</option><option value="4">4×</option></select></div>
  <div class="row muted" style="padding:0 10px 8px;margin:0"><span id="size_${c.slug}" style="flex:1"></span><button class="recenter" style="padding:3px 8px;font-size:12px">Reset center</button></div>`;
  const im=d.querySelector('img');im.style.cursor='crosshair';im.title='Click to center the view here';
  im.onclick=e=>{const r=im.getBoundingClientRect();api('/api/center',{slug:c.slug,u:(e.clientX-r.left)/r.width,v:(e.clientY-r.top)/r.height}).catch(()=>{})};
  d.querySelector('.recenter').onclick=()=>api('/api/center',{slug:c.slug,reset:true}).catch(()=>{});
  box.append(d);d.querySelector('.role').value=c.role;d.querySelector('.zoom').value=String(c.zoom);
  d.querySelector('.role').onchange=e=>api('/api/settings',{roles:{[c.slug]:e.target.value}}).catch(()=>{});
  d.querySelector('.zoom').onchange=e=>api('/api/settings',{zoom:{[c.slug]:+e.target.value}}).catch(()=>{})}
 built=true}
function thumbs(el,list){const key=list.join('|');if(el.dataset.k===key)return;el.dataset.k=key;
 el.innerHTML=list.map(p=>`<img src="/file?p=${encodeURIComponent(p)}&t=${Date.now()}" title="${p}">`).join('')}
function render(s){if(!s||!s.cameras)return;S=s;if(!built)buildCams(s);
 const m=$('#mode');m.textContent=s.mode.toUpperCase();m.className='pill '+s.mode;
 $('#msg').textContent=s.error?('Error: '+s.error):s.message;$('#msg').className='msg'+(s.error?' err':'');
 $('#env').textContent=`Studio environment "${s.environment}" · ${s.arms.follower} ← ${s.arms.leader}`;
 $('#connect').textContent=s.connected?'Disconnect arms':'Connect arms';
 const busy=s.mode==='teaching'||s.mode==='running';
 $('#connect').disabled=busy;$('#tStart').disabled=!s.connected||busy;$('#tMark').disabled=s.mode!=='teaching';$('#tFinish').disabled=s.mode!=='teaching';
 $('#run').disabled=!s.connected||busy||!s.path;
 $('#pathInfo').textContent=s.path?`Saved path: ${s.path.duration.toFixed(1)} s, ${s.path.marks} photo point(s) · ${s.path.created}`:'No path taught yet.';
 for(const c of s.cameras){const d=$('#dot_'+c.slug);if(d){d.className='dot'+(c.ok?' ok':'');d.title=c.error||'live'}
  const z=$('#size_'+c.slug);if(z)z.textContent=c.size?`Saved photo size: ${c.size[0]} × ${c.size[1]}`+(c.size[0]<400?' (small: raise the camera resolution in Studio)':''):''}
 document.querySelectorAll('.seg button').forEach(b=>b.classList.toggle('on',b.dataset.l===label));
 $('#run').textContent=`▶ Run as ${label.toUpperCase()}`;$('#run').style.background=label==='good'?'var(--good)':'var(--bad)';
 $('#bar').style.width=s.progress?(100*s.progress.step/s.progress.total)+'%':'0';
 for(const [id,k] of [['#speed','speed'],['#settle','settle'],['#staticWhen','static_when']]){const el=$(id);if(document.activeElement!==el)el.value=String(s.settings[k])}
 let rows='';for(const lb of ['good','defect']){const c=s.counts[lb];const ks=Object.keys(c);
  rows+=`<tr><td colspan=2><b style="color:var(--${lb==='good'?'good':'bad'})">${lb.toUpperCase()}</b> · runs this session: ${s.runs[lb]}</td></tr>`;
  rows+=ks.length?ks.map(k=>`<tr><td>${lb}/${k}</td><td>${c[k]}</td></tr>`).join(''):'<tr><td class="muted">no photos yet</td><td></td></tr>'}
 $('#counts').innerHTML=rows;$('#out').textContent='Folder: '+s.out;
 thumbs($('#teachThumbs'),s.teach_marks);thumbs($('#lastThumbs'),s.last_run)}
function setLabel(l){label=l;try{localStorage.setItem('label',l)}catch(e){}if(S)render(S)}
$('#connect').onclick=()=>api(S&&S.connected?'/api/disconnect':'/api/connect',{}).catch(()=>{});
$('#stop').onclick=()=>api('/api/stop',{}).catch(()=>{});
$('#tStart').onclick=()=>api('/api/teach/start',{}).catch(()=>{});
$('#tMark').onclick=()=>api('/api/teach/mark',{}).catch(()=>{});
$('#tFinish').onclick=()=>api('/api/teach/finish',{}).catch(()=>{});
$('#run').onclick=()=>api('/api/run',{label}).catch(()=>{});
document.querySelectorAll('.seg button').forEach(b=>b.onclick=()=>setLabel(b.dataset.l));
$('#speed').onchange=e=>api('/api/settings',{speed:+e.target.value}).catch(()=>{});
$('#settle').onchange=e=>api('/api/settings',{settle:+e.target.value}).catch(()=>{});
$('#staticWhen').onchange=e=>api('/api/settings',{static_when:e.target.value}).catch(()=>{});
addEventListener('keydown',e=>{if(e.target.tagName==='SELECT'||e.repeat||e.ctrlKey||e.metaKey||e.altKey)return;const k=e.key.toLowerCase();
 if(k==='escape')$('#stop').click();else if(k==='m'&&!$('#tMark').disabled)$('#tMark').click();
 else if(k==='r'&&!$('#run').disabled)$('#run').click();else if(k==='g')setLabel('good');else if(k==='d')setLabel('defect')});
async function poll(){try{const r=await fetch('/api/state');render(await r.json())}catch(e){}setTimeout(poll,400)}
poll();
</script></body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_out = Path(__file__).resolve().parent.parent / "data/datasets/bricks_teach"
    ap.add_argument("--out", default=str(default_out), help="photo folder (default: data/datasets/bricks_teach)")
    ap.add_argument("--environment", help="Studio environment name (default: the one with most cameras)")
    ap.add_argument("--storage", default="~/.local/share/physicalai", help="Studio storage folder")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    args = ap.parse_args()

    out = Path(args.out).expanduser().resolve()
    studio = load_studio(Path(args.storage).expanduser(), args.environment)
    col = Collector(studio, out)
    atexit.register(col.disconnect)
    print(f"Studio environment: {studio['environment']}")
    print(f"Cameras: {', '.join(c['name'] for c in studio['cameras'])}")
    print(f"Saving photos to {out}")
    print(f"Open http://{args.host}:{args.port}")
    # Short graceful shutdown: the live MJPEG streams never end on their own.
    uvicorn.run(build_app(col), host=args.host, port=args.port, log_level="warning", timeout_graceful_shutdown=1)


if __name__ == "__main__":
    main()
