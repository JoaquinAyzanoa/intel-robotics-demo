"""Local preview and recording controls for the Mac's RGB-D setup."""

import contextlib
import io
import json
import os
import re
import secrets
import signal
import subprocess
import tempfile
import threading
import time
from contextlib import ExitStack
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen

import draccus
from lerobot.cameras import make_cameras_from_configs
from lerobot.scripts import lerobot_record
from PIL import Image


HOST = "127.0.0.1:7861"
ORIGIN = f"http://{HOST}"
RECORDINGS_DIR = Path(".physicalai-data/recordings")


class RecordingCancelled(Exception):
    """The user stopped before the first recording frame."""


class Session:
    def __init__(self):
        self.lock = threading.Lock()
        self.request = threading.Event()
        self.phase = "loading"
        self.message = "Opening cameras…"
        self.result = ""
        self.record_events = None
        self.capture_started_at = None
        self.elapsed_seconds = 0.0
        self.saved_elapsed_seconds = 0.0
        self.active_folder = None
        self.saved_folder = None
        self.frames = {}
        self.frame = 0
        self.last_preview = 0.0

    def status(self, phase, message):
        with self.lock:
            self.phase = phase
            self.message = message

    def snapshot(self):
        with self.lock:
            elapsed = self.saved_elapsed_seconds
            if self.capture_started_at is not None:
                elapsed = time.monotonic() - self.capture_started_at
            elif self.active_folder is not None or self.phase == "starting":
                elapsed = self.elapsed_seconds
            folder = self.active_folder or self.saved_folder
            return {
                "phase": self.phase,
                "message": self.message,
                "frame": self.frame,
                "elapsed_seconds": int(elapsed),
                "folder": str(folder) if folder else None,
                "folder_active": self.active_folder is not None,
            }

    def restore_last_recording(self):
        for info_path in sorted(RECORDINGS_DIR.glob("episode-*/dataset/meta/info.json"), reverse=True):
            try:
                info = json.loads(info_path.read_text())
                if info["total_episodes"] and info["total_frames"] and info["fps"] > 0:
                    self.saved_folder = info_path.parents[1].resolve()
                    self.saved_elapsed_seconds = info["total_frames"] / info["fps"]
                    break
            except (OSError, ValueError, KeyError, TypeError):
                continue

    def publish(self, images):
        now = time.monotonic()
        if now - self.last_preview < 0.16:
            return
        self.last_preview = now
        encoded = {}
        for name, pixels in images.items():
            output = io.BytesIO()
            Image.fromarray(pixels[::2, ::2]).save(output, format="JPEG", quality=80)
            encoded[name] = output.getvalue()
        with self.lock:
            self.frames = encoded
            self.frame += 1


def handler_for(session):
    token = secrets.token_urlsafe(32)
    html = Path(__file__).with_suffix(".html").read_text().replace("__RECORDING_TOKEN__", token).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, status, body, kind="text/plain; charset=utf-8"):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "frame-ancestors 'self' http://localhost:7860 http://127.0.0.1:7860",
            )
            self.end_headers()
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(body)

        def do_GET(self):
            if self.headers.get("Host") != HOST:
                return self.send(403, b"Open the recorder through Studio.")
            url = urlsplit(self.path)
            if url.path == "/":
                return self.send(200, html, "text/html; charset=utf-8")
            if url.path == "/status" and self.headers.get("X-Recording-Token") == token:
                return self.send(200, json.dumps(session.snapshot()).encode(), "application/json")
            if url.path.startswith("/frames/") and parse_qs(url.query).get("token") == [token]:
                with session.lock:
                    frame = session.frames.get(url.path.removeprefix("/frames/"))
                if frame is not None:
                    return self.send(200, frame, "image/jpeg")
            self.send(404, b"Unavailable")

        def do_POST(self):
            if (
                self.headers.get("Host") != HOST
                or self.headers.get("Origin") != ORIGIN
                or self.headers.get("X-Recording-Token") != token
            ):
                return self.send(403, b"Open the recorder through Studio.")
            with session.lock:
                if self.path == "/record" and session.phase == "ready":
                    session.phase = "starting"
                    session.message = "Connecting the arms. Wait for Recording."
                    session.elapsed_seconds = 0.0
                    session.request.set()
                    status, message = 202, b"Starting"
                elif self.path == "/stop" and session.phase in {"starting", "recording"}:
                    session.phase = "stopping"
                    session.message = "Stopping recording…"
                    if session.record_events is not None:
                        session.record_events["exit_early"] = True
                    status, message = 202, b"Stopping"
                elif self.path in {"/record", "/stop"}:
                    status, message = 409, b"That control is unavailable right now."
                else:
                    status, message = 404, b"Unavailable"
            self.send(status, message)

    return Handler


def preview(session, camera_configs):
    with ExitStack() as stack:
        cameras = make_cameras_from_configs(camera_configs)
        for camera in cameras.values():
            stack.enter_context(camera)
        session.publish({name: camera.read_latest() for name, camera in cameras.items()})
        message = "Ready. RGB and both metric depth tracks will be saved locally."
        if session.result:
            message = f"{session.result}\n{message}"
        session.status("ready", message)
        while not session.request.wait(0.17):
            session.publish({name: camera.read_latest() for name, camera in cameras.items()})


def record(session, cfg):
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    attempt = Path(tempfile.mkdtemp(prefix=f"episode-{stamp}-", dir=RECORDINGS_DIR.resolve()))
    cfg.dataset.root = attempt / "dataset"
    cfg.dataset.episode_time_s = float("inf")
    with session.lock:
        session.active_folder = cfg.dataset.root
    original_factory = lerobot_record.make_robot_from_config
    original_loop = lerobot_record.record_loop

    def record_loop(*, events, **kwargs):
        with session.lock:
            if session.phase == "stopping":
                raise RecordingCancelled
            session.record_events = events
        try:
            return original_loop(events=events, **kwargs)
        finally:
            with session.lock:
                session.record_events = None
                if session.capture_started_at is not None:
                    session.elapsed_seconds = time.monotonic() - session.capture_started_at
                    session.capture_started_at = None
                session.phase = "saving"
                session.message = "Saving the episode and both depth tracks…"

    def build_robot(config):
        robot = original_factory(config)
        observe = robot.get_observation

        def observe_with_preview():
            observation = observe()
            with session.lock:
                if session.phase == "starting":
                    session.phase = "recording"
                    session.capture_started_at = time.monotonic()
                    session.message = "Recording. Click Stop recording when the demonstration is complete."
            session.publish({name: observation[name] for name in config.cameras})
            return observation

        robot.get_observation = observe_with_preview
        return robot

    try:
        with (
            patch.object(lerobot_record, "make_robot_from_config", build_robot),
            patch.object(lerobot_record, "record_loop", record_loop),
        ):
            lerobot_record.record(cfg)
        info = json.loads((cfg.dataset.root / "meta" / "info.json").read_text())
        tracks = {key: ft for key, ft in info["features"].items() if ft["dtype"] == "video"}
        depth = sum(bool(ft.get("info", {}).get("is_depth_map")
                         or ft.get("info", {}).get("video.is_depth_map")) for ft in tracks.values())
        if info["total_episodes"] != 1 or len(tracks) != 5 or depth != 2:
            raise RuntimeError("The saved episode does not contain all five expected tracks.")
        with session.lock:
            session.saved_folder = cfg.dataset.root
            session.saved_elapsed_seconds = session.elapsed_seconds
        print(cfg.dataset.root, flush=True)
        return f"Saved {info['total_frames']} frames in one episode."
    except RecordingCancelled:
        return "Stopped before recording any frames."
    finally:
        with session.lock:
            session.active_folder = None
        uid = int(os.environ.get("SUDO_UID", os.getuid()))
        gid = int(os.environ.get("SUDO_GID", os.getgid()))
        for path in [*attempt.rglob("*"), attempt]:
            os.chown(path, uid, gid, follow_symlinks=False)


def replace_previous_panel():
    listeners = subprocess.run(
        ["/usr/sbin/lsof", "-nP", "-a", "-iTCP@" + HOST, "-sTCP:LISTEN", "-t"],
        capture_output=True, text=True, check=False,
    ).stdout.split()
    if not listeners:
        return
    if len(listeners) != 1:
        raise RuntimeError("Could not identify the existing Studio recording helper.")
    pid = int(listeners[0])
    args = subprocess.check_output(["/bin/ps", "-p", str(pid), "-o", "command="], text=True).strip()
    entrypoint = Path(__file__).with_name("record-mac-rgbd.py")
    if not args.endswith((f" {entrypoint} ui", f" {entrypoint} ui --replace-idle")):
        raise RuntimeError("The recorder port belongs to another process.")

    with urlopen(ORIGIN, timeout=3) as response:
        page = response.read().decode()
    match = re.search(r"const token = '([^']+)'", page)
    if match is None:
        raise RuntimeError("Could not verify the active recording panel.")
    request = Request(f"{ORIGIN}/status", headers={"X-Recording-Token": match[1]})
    while True:
        with urlopen(request, timeout=3) as response:
            phase = json.load(response)["phase"]
        if phase in {"ready", "error"}:
            break
        print("Waiting for the current episode and camera cleanup to finish…", flush=True)
        time.sleep(5)

    os.kill(pid, signal.SIGINT)
    for _ in range(40):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.25)
    raise RuntimeError("The previous helper is still closing. Try opening the panel again.")


def serve(config_path, overrides, replace_idle=False):
    config = draccus.parse(lerobot_record.RecordConfig, config_path=config_path, args=overrides)
    if replace_idle:
        replace_previous_panel()
    session = Session()
    session.restore_last_recording()
    with ThreadingHTTPServer(("127.0.0.1", 7861), handler_for(session)) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"Mac recording panel ready at {ORIGIN}", flush=True)
        try:
            while True:
                session.request.clear()
                session.status("loading", "Opening cameras…")
                try:
                    preview(session, config.robot.cameras)
                except Exception as error:
                    session.status("error", f"Camera preview unavailable: {error}. Retrying…")
                    print(session.message, flush=True)
                    time.sleep(3)
                    continue
                try:
                    cfg = draccus.parse(lerobot_record.RecordConfig, config_path=config_path, args=overrides)
                    session.result = record(session, cfg)
                except Exception as error:
                    session.result = f"Recording stopped: {error}."
                print(session.result, flush=True)
        finally:
            server.shutdown()
