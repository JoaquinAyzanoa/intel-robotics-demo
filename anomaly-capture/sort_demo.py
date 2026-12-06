"""Serve the offline brick inspection and robot sorting demo."""

from __future__ import annotations

import argparse
import io
import json
import logging
import math
import os
import re
import secrets
import threading
import time
import webbrowser
from contextlib import ExitStack
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

from hardware_monitor import HardwareMonitor
from train_anomaly import (
    DATA_DIR, Capture, brick_score, crop_bounds, inferencers, load_rgb, manifest_mask_region, predict_view,
    read_captures, read_crops,
)

PROMPTS = {
    "good": "Pick up the brick and place it in the good bin.",
    "defect": "Pick up the brick and place it in the reject bin.",
}
POLICY_NAMES = {"smolvla": "SmolVLA", "pi05": "Pi0.5"}
DEFAULT_PREVIEW_POLICY = "smolvla"
LOGGER = logging.getLogger(__name__)
IMAGE_ROUTE = re.compile(r"/image/(\d+)/(\d+)/(photo|overlay)")


def jpeg(image) -> bytes:
    with io.BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=88)
        return buffer.getvalue()


def heatmap_overlay(image, anomaly_map, bounds=None, silhouette=None):
    import numpy as np
    from PIL import Image

    values = np.asarray(anomaly_map, dtype=np.float32)
    if values.ndim < 2 or not values.size or values.shape[:-2] != (1,) * (values.ndim - 2):
        raise ValueError("The detector returned an unsupported heatmap shape.")
    values = values.reshape(values.shape[-2:])
    if not np.isfinite(values).all():
        raise ValueError("The detector returned a non-finite heatmap.")
    overlay = image.convert("L").convert("RGB")
    foreground = np.asarray(silhouette) > 0 if silhouette is not None else None
    visible = values[foreground] if foreground is not None else values
    low, high = float(visible.min()), float(visible.max())
    if high <= low:
        return overlay
    left, top, right, bottom = bounds or (0, 0, *image.size)
    normalized = np.clip((values - low) / (high - low), 0, 1)
    if foreground is not None:
        normalized[~foreground] = 0
    mask = Image.fromarray((255 * normalized).astype(np.uint8)).resize(
        (right - left, bottom - top), Image.Resampling.BILINEAR
    )
    intensity = np.asarray(mask, dtype=np.float32) / 255
    rgba = np.stack(
        (
            np.full_like(intensity, 255),
            225 - 190 * intensity,
            55 - 20 * intensity,
            210 * np.maximum((intensity - 0.22) / 0.78, 0),
        ),
        axis=-1,
    ).astype(np.uint8)
    heat = Image.fromarray(rgba)
    overlay.paste(heat, (left, top), heat.getchannel("A"))
    return overlay


class Detector:
    def __init__(self, manifest: Path, device: str) -> None:
        spec = json.loads(manifest.read_text())
        model_name = spec.get("model", "Local detector")
        self.name = {"patchcore": "PatchCore", "dinomaly": "Dinomaly", "padim": "PaDiM"}.get(model_name, model_name)
        self.paths = {view: manifest.parent / name for view, name in spec["views"].items()}
        self.scales = {view: float(spec["normal_scales"][view]) for view in self.paths}
        self.threshold = float(spec["threshold"])
        self.size = int(spec["image_size"])
        self.crops = spec.get("crops", {})
        self.mask_region = manifest_mask_region(spec)
        if not self.paths or self.size <= 0 or not math.isfinite(self.threshold) or any(
            not math.isfinite(scale) or scale <= 0 for scale in self.scales.values()
        ):
            raise ValueError("The inspection manifest has invalid views, image size, scores, or threshold.")
        self.device = device
        self.models = None

    def predict(self, view, image):
        if self.models is None:
            self.models = inferencers(self.paths, self.device)
        model = self.models[view]
        score, prediction = predict_view(image, model, self.size, self.crops.get(view), self.mask_region)
        output = next((port for port in model.outputs if "anomaly_map" in port.names), None)
        return score, prediction[output] if output is not None else None

    def inspect(self, photos: dict) -> tuple[dict, list[dict[str, bytes]]]:
        scores, images, views = {}, [], []
        for view in self.paths:
            image = photos[view]
            crop = self.crops.get(view)
            scores[view], anomaly_map = self.predict(view, image)
            encoded = {"photo": jpeg(image)}
            if anomaly_map is not None:
                bounds = crop_bounds(image.size, crop) if crop else None
                encoded["overlay"] = jpeg(heatmap_overlay(image, anomaly_map, bounds))
            images.append(encoded)
            views.append({"name": view, "score": scores[view] / self.scales[view], "overlay": "overlay" in encoded})
        score = brick_score(scores, self.scales)
        if not math.isfinite(score):
            raise ValueError("The combined anomaly score is non-finite.")
        result = "defect" if score >= self.threshold else "good"
        return {
            "result": result, "score": score, "threshold": self.threshold, "views": views,
            "focus": max(range(len(views)), key=lambda index: views[index]["score"]),
            "prompt": PROMPTS[result],
        }, images


class EnsembleDetector(Detector):
    """Combine PatchCore and AnomalyDINO with their saved independent cutoffs."""

    def __init__(self, manifest: Path, device: str, spec: dict) -> None:
        package = manifest.parent
        super().__init__(package / spec["patchcore"], device)
        self.name = "PatchCore + AnomalyDINO"
        self.source_crops = read_crops(package / spec["preprocessing"], list(self.paths))
        if set(self.source_crops) != set(self.paths) or self.crops or self.mask_region or self.threshold <= 0:
            raise ValueError("The combination needs one source crop per view and a centered-input PatchCore model.")
        self.dino = spec["anomalydino"]
        self.dino_threshold = float(self.dino["threshold"])
        self.dino_scales = {view: float(self.dino["normal_scales"][view]) for view in self.paths}
        if any(not math.isfinite(value) or value <= 0 for value in (self.dino_threshold, *self.dino_scales.values())):
            raise ValueError("The AnomalyDINO score calibration is invalid.")
        self.encoder = package / self.dino["weights"]
        self.banks_file = package / self.dino["banks"]
        if not self.encoder.is_file() or not self.banks_file.is_file():
            raise ValueError("The combination needs the saved DINOv2 weights and AnomalyDINO reference banks.")
        self.dino_model = None

    def load_dino(self) -> None:
        import torch
        from anomalib.models import AnomalyDINO

        torch.set_num_threads(min(8, os.cpu_count() or 1))
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        with TemporaryDirectory(prefix="brick-demo-encoder-") as cache:
            checkpoints = Path(cache) / "checkpoints"
            checkpoints.mkdir()
            (checkpoints / self.encoder.name).symlink_to(self.encoder)
            previous = torch.hub.get_dir()
            torch.hub.set_dir(cache)
            try:
                size = self.dino["image_size"]
                module = AnomalyDINO(
                    encoder_name=self.dino["backbone"], masking=False, coreset_subsampling=False,
                    pre_processor=AnomalyDINO.configure_pre_processor(image_size=(size, size)),
                    post_processor=False, evaluator=False, visualizer=False,
                )
            finally:
                torch.hub.set_dir(previous)
        banks = torch.load(self.banks_file, map_location="cpu", weights_only=True, mmap=True)
        if set(banks) != set(self.paths) or any(bank.ndim != 2 or not bank.numel() for bank in banks.values()):
            raise ValueError("The AnomalyDINO reference banks do not match the inspection views.")
        self.dino_banks = {view: bank.to(device) for view, bank in banks.items()}
        self.dino_device = device
        self.dino_transform = module.pre_processor.transform
        self.dino_model = module.model.to(device).eval()

    def predict_dino(self, view, image):
        import numpy as np
        import torch

        if self.dino_model is None:
            self.load_dino()
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(0).float() / 255
        with torch.inference_mode():
            self.dino_model.memory_bank = self.dino_banks[view]
            prediction = self.dino_model(self.dino_transform(pixels).to(self.dino_device))
        score = prediction.pred_score.item()
        if not math.isfinite(score):
            raise ValueError(f"AnomalyDINO returned a non-finite score for {view}.")
        return score, prediction.anomaly_map.cpu().numpy()

    def inspect(self, photos: dict) -> tuple[dict, list[dict[str, bytes]]]:
        import numpy as np
        from PIL import Image

        from prepare_video_frames import center_brick

        results = {
            "PatchCore": {"threshold": self.threshold, "score": 0.0},
            "AnomalyDINO": {"threshold": self.dino_threshold, "score": 0.0},
        }
        views, images = [], []
        for view in self.paths:
            image = photos[view]
            left, top, right, bottom = crop_bounds(image.size, self.source_crops[view])
            try:
                brick = center_brick(image.crop((left, top, right, bottom)))
            except ValueError as error:
                raise ValueError(f"{view.replace('_', ' ')}: {error}") from error
            patchcore_score, patchcore_map = self.predict(view, brick.image)
            dino_score, dino_map = self.predict_dino(view, brick.image)
            scores = {"PatchCore": patchcore_score / self.scales[view], "AnomalyDINO": dino_score / self.dino_scales[view]}
            for name, score in scores.items():
                results[name]["score"] = max(results[name]["score"], score)
            ratios = {name: score / results[name]["threshold"] for name, score in scores.items()}
            winner = max(ratios, key=ratios.__getitem__)
            anomaly_map = patchcore_map if winner == "PatchCore" else dino_map
            if anomaly_map is None or not np.isfinite(anomaly_map).all():
                raise ValueError(f"{winner} returned an invalid heatmap for {view}.")
            projected = Image.fromarray(np.asarray(anomaly_map, dtype=np.float32).squeeze()).resize(
                (brick.canvas_size, brick.canvas_size), Image.Resampling.BILINEAR
            ).crop(brick.center_box)
            x0, y0, x1, y1 = brick.source_box
            bounds = left + x0, top + y0, left + x1, top + y1
            images.append({"photo": jpeg(image), "overlay": jpeg(heatmap_overlay(image, projected, bounds, brick.silhouette))})
            views.append({"name": view, "score": ratios[winner], "overlay": True, "heatmap_model": winner})

        focus = max(range(len(views)), key=lambda index: views[index]["score"])
        score = views[focus]["score"]
        result = "defect" if score >= 1.0 else "good"
        return {
            "result": result, "score": score, "threshold": 1.0, "views": views, "focus": focus,
            "model_results": results, "prompt": PROMPTS[result],
        }, images


class LiveSort:
    def __init__(
        self, runtime_path: Path, aliases: list[str], views, seconds: float, expected_policy: str | None = None,
    ) -> None:
        import yaml

        self.seconds = seconds
        self.config = yaml.safe_load(runtime_path.read_text())
        if not isinstance(self.config, dict) or self.config.get("class_path") != "physicalai.runtime.RobotRuntime":
            raise ValueError("Use the runtime.yaml from Studio's model runtime export.")
        args = self.config["init_args"]
        args.pop("callbacks", None)
        source = args["action_source"]
        if source["class_path"] != "physicalai.runtime.PolicySource":
            raise ValueError("The runtime export must contain a trained policy.")
        source["init_args"].pop("task", None)
        model_spec = source["init_args"]["model"]
        if model_spec["class_path"] != "physicalai.inference.InferenceModel":
            raise ValueError("Use a policy runtime export with a local InferenceModel.")
        model = model_spec["init_args"]
        model["export_dir"] = str((runtime_path.parent / Path(model["export_dir"]).expanduser()).resolve())
        model_manifest = Path(model["export_dir"]) / "manifest.json"
        if not model_manifest.is_file():
            raise ValueError("The runtime export needs its local policy files and manifest.json.")
        name = json.loads(model_manifest.read_text()).get("policy", {}).get("name") or "Local policy"
        policy_key = re.sub(r"[^a-z0-9]", "", name.lower())
        self.policy_name = POLICY_NAMES.get(policy_key, name)
        if expected_policy is not None and policy_key != expected_policy:
            raise ValueError(f"Expected a {POLICY_NAMES[expected_policy]} export. The runtime points to {self.policy_name}.")
        self.cameras = {view: view for view in views}
        used = set()
        for alias in aliases:
            view, separator, camera = alias.partition("=")
            if not separator or view not in self.cameras or view in used or not camera:
                raise ValueError(f"Invalid camera mapping {alias!r}. Use --camera-view VIEW=CAMERA once per view.")
            self.cameras[view] = camera
            used.add(view)
        if len(set(self.cameras.values())) != len(self.cameras):
            raise ValueError("Each inspection view needs a distinct camera at the pickup pose.")
        missing = set(self.cameras.values()) - args.get("cameras", {}).keys()
        if missing:
            raise ValueError(f"Map inspection views to cameras in runtime.yaml. Missing: {', '.join(sorted(missing))}")

    def open(self):
        from physicalai.config import instantiate
        from physicalai.runtime import PolicySource, RobotRuntime

        runtime = instantiate(self.config, expected_type=RobotRuntime)
        if not isinstance(runtime.action_source, PolicySource) or not callable(getattr(runtime.action_source, "set_task", None)):
            raise RuntimeError("The installed PhysicalAI runtime must support PolicySource.set_task().")
        return runtime

    def capture(self, runtime, stop: threading.Event) -> dict:
        import numpy as np
        from PIL import Image

        photos = {}
        for view, name in self.cameras.items():
            if stop.is_set():
                break
            camera = runtime.cameras[name]
            data = camera.read(timeout=2.0).data
            if data.dtype != np.uint8 or data.ndim != 3 or data.shape[2] != 3:
                raise ValueError(f"Inspection camera {name!r} must provide an 8-bit RGB frame.")
            photos[view] = Image.fromarray(data.copy())
        return photos

    def sort(self, runtime, task: str, stop: threading.Event) -> None:
        runtime.action_source.set_task(task)
        timer = threading.Timer(self.seconds, runtime.stop)
        timer.start()
        try:
            runtime.run(duration_s=self.seconds, stop_event=stop, return_to_initial_state=False)
        finally:
            timer.cancel()
            timer.join()


class Demo:
    def __init__(
        self, detector: Detector | None, replay: dict[str, Path], live: LiveSort | None,
        recorded_label: str | None = None, *, latest_dataset: Path | None = None, capture_id: str | None = None,
        preview_policy: str = DEFAULT_PREVIEW_POLICY,
    ) -> None:
        self.detector = detector
        self.replay = replay
        self.live = live
        self.recorded_label = recorded_label
        self.latest_dataset = latest_dataset
        self.capture_id = capture_id
        self.policy_name = live.policy_name if live else POLICY_NAMES[preview_policy]
        self.mode = "live" if live else "replay" if detector else "preview"
        self.lock = threading.Lock()
        self.token = secrets.token_urlsafe(24)
        self.stop_event = threading.Event()
        self.worker = None
        self.cycle = 0
        self.phase = "ready"
        self.message = "Place one brick at the pickup spot." if live else "Ready to inspect a saved capture."
        self.result: dict | None = None
        self.images: list[dict[str, bytes]] = []
        self.cycle_started_at: float | None = None
        self.cycle_ended_at: float | None = None
        self.action_started_at: float | None = None
        self.action_ended_at: float | None = None

    def state(self) -> dict:
        with self.lock:
            now = time.monotonic()
            return {
                "cycle": self.cycle, "mode": self.mode, "phase": self.phase, "message": self.message,
                "inspection": self.result, "token": self.token,
                "busy": bool(self.worker and self.worker.is_alive()),
                "detector": self.detector.name if self.detector else None,
                "policy": self.policy_name,
                "latest_capture": self.latest_dataset is not None,
                "cycle_ms": elapsed_ms(self.cycle_started_at, self.cycle_ended_at or now),
                "action_ms": elapsed_ms(self.action_started_at, self.action_ended_at or now),
            }

    def start(self) -> bool:
        with self.lock:
            if self.worker and self.worker.is_alive():
                return False
            self.stop_event.clear()
            self.cycle += 1
            self.cycle_started_at = time.monotonic()
            self.cycle_ended_at = self.action_started_at = self.action_ended_at = None
            self.phase, self.message = "inspecting", "Reading the inspection views."
            self.result, self.images = None, []
            self.worker = threading.Thread(target=self.run, name="brick-inspection")
            self.worker.start()
            return True

    def stop(self) -> None:
        with self.lock:
            if self.worker and self.worker.is_alive() and self.phase in {"inspecting", "sorting"}:
                self.stop_event.set()
                self.phase, self.message = "stopping", "Stopping after the current operation."

    def image(self, cycle: int, view: int, kind: str) -> bytes | None:
        with self.lock:
            if cycle == self.cycle and view < len(self.images):
                return self.images[view].get(kind)
            return None

    def read_preview(self) -> tuple[dict, list[dict[str, bytes]]]:
        if self.recorded_label is None:
            raise ValueError("A saved capture label is required for preview.")
        return {
            "result": self.recorded_label, "score": None, "threshold": None, "inspection_ms": None,
            "views": [{"name": view, "overlay": False} for view in self.replay],
            "focus": next((index for index, view in enumerate(self.replay) if view == "side_camera"), 0),
            "prompt": PROMPTS[self.recorded_label],
        }, [{"photo": path.read_bytes()} for path in self.replay.values()]

    def run(self) -> None:
        try:
            with ExitStack() as stack:
                runtime = stack.enter_context(self.live.open()) if self.live else None
                inspection = None
                capture_id = self.capture_id
                if self.detector is None:
                    inspection = self.read_preview()
                else:
                    started = time.monotonic()
                    replay = self.replay
                    if self.latest_dataset is not None:
                        capture = select_capture(self.latest_dataset, "", set(self.detector.paths))
                        capture_id = capture.run
                        replay = {view: capture.images[view] for view in self.detector.paths}
                    photos = self.live.capture(runtime, self.stop_event) if self.live else {
                        view: load_rgb(path, None) for view, path in replay.items()
                    }
                    if not self.stop_event.is_set():
                        result, images = self.detector.inspect(photos)
                        result["inspection_ms"] = round(1000 * (time.monotonic() - started))
                        inspection = result, images
                if inspection is not None and not self.stop_event.is_set():
                    result, images = inspection
                    result["capture"] = capture_id
                    with self.lock:
                        self.result, self.images = result, images
                        if self.live and not self.stop_event.is_set():
                            self.phase, self.message = "sorting", f"{self.policy_name} is running the selected instruction."
                    if self.live and not self.stop_event.is_set():
                        with self.lock:
                            self.action_started_at = time.monotonic()
                        try:
                            self.live.sort(runtime, result["prompt"], self.stop_event)
                        finally:
                            with self.lock:
                                self.action_ended_at = time.monotonic()
            with self.lock:
                if self.stop_event.is_set():
                    self.phase, self.message = "stopped", "Cycle stopped."
                elif self.live:
                    self.phase, self.message = "finished", "Policy run ended. Check the brick’s destination."
                elif self.mode == "preview":
                    self.phase, self.message = "finished", "Showing the saved label. Add a trained detector for scoring and heatmaps."
                else:
                    self.phase, self.message = "finished", "Inspection complete. The prompt is ready."
        except Exception as error:
            LOGGER.exception("Demo cycle failed")
            with self.lock:
                self.phase, self.message = "error", str(error)
        finally:
            with self.lock:
                self.cycle_ended_at = time.monotonic()


def elapsed_ms(started_at: float | None, ended_at: float) -> int | None:
    return round(1000 * (ended_at - started_at)) if started_at is not None else None


def serve(demo: Demo, port: int, open_browser: bool = False) -> None:
    page = Path(__file__).with_name("sort_demo.html").read_bytes()
    hardware = HardwareMonitor()
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status: int, content_type: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.headers.get("Host") != host:
                self.send_error(HTTPStatus.FORBIDDEN)
            elif self.path == "/":
                self.reply(HTTPStatus.OK, "text/html; charset=utf-8", page)
            elif self.path == "/state":
                state = {**demo.state(), "hardware": hardware.snapshot}
                self.reply(HTTPStatus.OK, "application/json", json.dumps(state, allow_nan=False).encode())
            elif match := IMAGE_ROUTE.fullmatch(self.path):
                image = demo.image(int(match[1]), int(match[2]), match[3])
                if image is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                else:
                    content_type = "image/png" if image.startswith(b"\x89PNG\r\n\x1a\n") else "image/jpeg"
                    self.reply(HTTPStatus.OK, content_type, image)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if (
                self.headers.get("Host") != host or self.headers.get("Origin") != origin
                or not secrets.compare_digest(self.headers.get("X-Demo-Token", ""), demo.token)
            ):
                self.send_error(HTTPStatus.FORBIDDEN)
            elif self.path == "/start":
                self.reply(HTTPStatus.ACCEPTED if demo.start() else HTTPStatus.CONFLICT, "text/plain", b"")
            elif self.path == "/stop":
                demo.stop()
                self.reply(HTTPStatus.ACCEPTED, "text/plain", b"")
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def log_message(self, format: str, *args) -> None:
            LOGGER.debug(format, *args)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        host = f"127.0.0.1:{server.server_port}"
        origin = f"http://{host}"
        hardware.start()
        print(f"Open {origin} in a browser ({demo.mode} mode).", flush=True)
        if open_browser:
            webbrowser.open_new_tab(origin)
        try:
            server.serve_forever()
        finally:
            demo.stop()
            hardware.close()
            if demo.worker:
                demo.worker.join()


def select_capture(root: Path, run: str, required_views: set[str]) -> Capture:
    captures = read_captures(root)
    if run:
        matches = [capture for capture in captures if capture.run == Path(run).stem]
        if len(matches) != 1:
            raise ValueError(f"Expected one saved capture named {run!r}.")
        return matches[0]
    if not required_views:
        required_views = {view for capture in captures for view in capture.images}
    complete = [capture for capture in captures if required_views.issubset(capture.images)]
    if not complete:
        raise ValueError(f"No complete saved brick captures found in {root}.")
    return max(complete, key=lambda capture: (max(path.stat().st_mtime_ns for path in capture.images.values()), capture.run))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="detector inspection.json")
    parser.add_argument("--device", default="CPU", help="OpenVINO device for the detector")
    parser.add_argument("--port", type=int, default=8780, help="local web port (0 chooses a free port)")
    parser.add_argument("--open-browser", action="store_true", help="open the dashboard when ready")
    parser.add_argument(
        "--policy", choices=POLICY_NAMES,
        help="preview this policy label or check that a live runtime uses this policy",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", type=Path, help="replay a folder of <view>.png photos")
    source.add_argument("--run", nargs="?", const="", help="replay a saved capture, or inspect the newest complete run on each Start")
    source.add_argument("--runtime", type=Path, help="live sorting with a local Studio runtime.yaml")
    parser.add_argument("--dataset", type=Path, default=DATA_DIR / "datasets/bricks_teach", help="dataset folder for --run")
    parser.add_argument("--camera-view", action="append", default=[], help="live inspection mapping VIEW=CAMERA")
    parser.add_argument("--duration", type=float, help="maximum seconds of motion per live sorting cycle")
    args = parser.parse_args()

    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    if (args.runtime or args.images) and args.manifest is None:
        parser.error("--runtime and --images require --manifest")
    if args.runtime and (args.duration is None or not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--runtime requires a positive --duration based on your demonstrated cycle")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"
    os.environ["TIMM_USE_OLD_CACHE"] = "1"
    logging.basicConfig(level=logging.INFO)
    try:
        manifest = args.manifest
        if manifest is None and args.run is not None:
            saved = DATA_DIR / "saved-models/patchcore-anomalydino-combination/inspection.json"
            manifest = saved if saved.is_file() else max(
                DATA_DIR.glob("anomaly-models/*/inspection.json"),
                key=lambda path: (path.stat().st_mtime_ns, path.name, str(path)), default=None,
            )
        detector = None
        if manifest:
            manifest = manifest.resolve()
            spec = json.loads(manifest.read_text())
            if spec.get("model") == "patchcore+anomalydino":
                detector = EnsembleDetector(manifest, args.device, spec)
            else:
                detector = Detector(manifest, args.device)
        live = None
        images = {}
        recorded_label = None
        capture_id = None
        latest_dataset = None
        if args.runtime:
            live = LiveSort(args.runtime.resolve(), args.camera_view, detector.paths, args.duration, args.policy)
        elif args.images:
            images = {view: args.images / f"{view}.png" for view in detector.paths}
        elif detector and not args.run:
            latest_dataset = args.dataset
        else:
            capture = select_capture(args.dataset, args.run, set(detector.paths) if detector else set())
            images = capture.images
            recorded_label = capture.label
            capture_id = capture.run
            print(f"Saved capture: {capture.run}", flush=True)
            if not detector:
                print("No trained detector found. Preview uses the saved capture label.", flush=True)
        if detector and not live and latest_dataset is None:
            missing = [view for view in detector.paths if view not in images or not images[view].is_file()]
            if missing:
                raise ValueError(f"Missing inspection photos: {', '.join(missing)}")
            images = {view: images[view] for view in detector.paths}
        demo = Demo(
            detector, images, live, recorded_label, latest_dataset=latest_dataset, capture_id=capture_id,
            preview_policy=args.policy or DEFAULT_PREVIEW_POLICY,
        )
        serve(demo, args.port, args.open_browser)
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
