# /// script
# requires-python = ">=3.10"
# dependencies = ["av>=12", "pyarrow>=15", "numpy", "opencv-python-headless>=4.9"]
# ///
"""Pull anomaly-detection photos out of Physical AI Studio recordings.

Record one Studio dataset with only GOOD bricks and another with only DEFECT
bricks. This script takes frames from one camera at chosen moments of every
episode and saves them in the Anomalib Folder layout:

    <out>/good/<dataset>_ep003_t0.50.png
    <out>/defect/...
    <out>/_full/<label>/...        uncropped originals (only when --roi is used)

Studio is only read, never changed.

Examples:
    uv run extract_frames.py --list
    uv run extract_frames.py --dataset "good bricks" --camera top --preview
    uv run extract_frames.py --dataset "good bricks" --label good --camera top --times 0,0.5,1
    uv run extract_frames.py --dataset "bad bricks" --label defect --camera top --roi 0.3,0.2,0.4,0.5
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import sys
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow.parquet as pq


def default_storage() -> Path:
    local = Path(__file__).resolve().parent.parent / ".physicalai-data"
    if (local / "data/physicalai.db").is_file():
        return local
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg and Path(xdg).expanduser().is_absolute() else Path("~/.local/share").expanduser()
    return base / "physicalai"


def studio_datasets(storage: Path) -> list[dict]:
    """Dataset names and folders from Studio's database (read-only)."""
    db = storage / "data" / "physicalai.db"
    out = []
    if db.exists():
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            for name, path in con.execute("select name, path from datasets order by created_at"):
                out.append({"name": name, "path": Path(path)})
        finally:
            con.close()
    known = {d["path"].resolve() for d in out}
    for p in sorted((storage / "datasets").glob("*/meta/info.json")):
        root = p.parent.parent
        if root.resolve() not in known:
            out.append({"name": root.name, "path": root})
    return [d for d in out if (d["path"] / "meta" / "info.json").exists()]


def load_info(root: Path) -> dict:
    return json.loads((root / "meta" / "info.json").read_text())


def video_keys(info: dict) -> list[str]:
    return [k for k, v in info["features"].items() if v.get("dtype") == "video"]


def load_episodes(root: Path) -> list[dict]:
    rows = []
    for f in sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet")):
        t = pq.read_table(f)
        keep = [c for c in t.column_names if not c.startswith("stats/")]
        rows.extend(t.select(keep).to_pylist())
    return sorted(rows, key=lambda r: r["episode_index"])


def find_dataset(datasets: list[dict], query: str) -> dict:
    exact = [d for d in datasets if d["name"] == query or d["path"].name == query]
    if exact:
        return exact[0]
    loose = [d for d in datasets if query.lower() in d["name"].lower()]
    if len(loose) == 1:
        return loose[0]
    names = ", ".join(repr(d["name"]) for d in datasets)
    sys.exit(f"Dataset {query!r} {'is ambiguous' if loose else 'not found'}. Known datasets: {names}")


def find_camera(keys: list[str], query: str) -> str:
    hits = [k for k in keys if query.lower() in k.lower()]
    if len(hits) != 1:
        cams = ", ".join(repr(k.removeprefix("observation.images.")) for k in keys)
        sys.exit(f"Camera {query!r} {'is ambiguous' if hits else 'not found'}. Cameras in this dataset: {cams}")
    return hits[0]


def parse_episodes(spec: str | None, available: list[int]) -> list[int]:
    if not spec:
        return available
    chosen: set[int] = set()
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        chosen.update(range(int(a), int(b or a) + 1))
    return [e for e in available if e in chosen]


class VideoReader:
    """Grabs single frames by absolute timestamp from LeRobot's shared video files."""

    def __init__(self) -> None:
        self.open: dict[Path, av.container.InputContainer] = {}

    def frame_at(self, path: Path, t: float, fps: float) -> np.ndarray | None:
        c = self.open.get(path)
        if c is None:
            c = self.open[path] = av.open(str(path))
        s = c.streams.video[0]
        c.seek(max(0, int((t - 1.0) / s.time_base)), stream=s, backward=True, any_frame=False)
        tol = 0.5 / fps
        last = None
        for fr in c.decode(s):
            if fr.time is None:
                continue
            last = fr
            if fr.time >= t - tol:
                return fr.to_ndarray(format="bgr24")
        return None if last is None else last.to_ndarray(format="bgr24")

    def close(self) -> None:
        for c in self.open.values():
            c.close()


def crop(img: np.ndarray, roi: tuple[float, float, float, float] | None) -> np.ndarray:
    if not roi:
        return img
    H, W = img.shape[:2]
    x, y, w, h = roi
    x0, y0 = int(x * W), int(y * H)
    x1, y1 = int((x + w) * W), int((y + h) * H)
    return img[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]


def parse_roi(spec: str | None, out: Path) -> tuple[float, float, float, float] | None:
    if not spec:
        return None
    if spec == "config":
        cfg = out / "capture_config.json"
        roi = json.loads(cfg.read_text()).get("roi") if cfg.exists() else None
        if not roi:
            sys.exit(f"No crop area saved in {cfg}. Draw one in the capture UI or pass --roi x,y,w,h")
        return (roi["x"], roi["y"], roi["w"], roi["h"])
    vals = [float(v) for v in spec.split(",")]
    if len(vals) != 4 or not all(0 <= v <= 1 for v in vals):
        sys.exit("--roi needs 4 numbers between 0 and 1: x,y,width,height (fractions of the picture)")
    return tuple(vals)  # type: ignore[return-value]


def draw_preview(img: np.ndarray, roi, label: str) -> np.ndarray:
    img = img.copy()
    H, W = img.shape[:2]
    for i in range(1, 10):  # 10% grid helps choose --roi numbers
        x, y = int(W * i / 10), int(H * i / 10)
        cv2.line(img, (x, 0), (x, H), (90, 90, 90), 1)
        cv2.line(img, (0, y), (W, y), (90, 90, 90), 1)
        cv2.putText(img, f"{i/10:.1f}", (x + 3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1)
        cv2.putText(img, f"{i/10:.1f}", (3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1)
    if roi:
        x, y, w, h = roi
        cv2.rectangle(img, (int(x * W), int(y * H)), (int((x + w) * W), int((y + h) * H)), (255, 140, 60), 3)
    cv2.putText(img, label, (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(img, label, (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img


def contact_sheet(tiles: list[np.ndarray], cols: int = 4, tile_w: int = 480) -> np.ndarray:
    scaled = [cv2.resize(t, (tile_w, int(t.shape[0] * tile_w / t.shape[1]))) for t in tiles]
    th = max(t.shape[0] for t in scaled)
    rows = math.ceil(len(scaled) / cols)
    sheet = np.zeros((rows * th, cols * tile_w, 3), np.uint8)
    for i, t in enumerate(scaled):
        r, c = divmod(i, cols)
        sheet[r * th:r * th + t.shape[0], c * tile_w:(c + 1) * tile_w] = t
    return sheet


def safe(name: str) -> str:
    return re.sub(r"[^\w.-]+", "_", name).strip("_") or "dataset"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="show Studio datasets and their cameras, then stop")
    ap.add_argument("--dataset", help="Studio dataset name (or part of it)")
    ap.add_argument("--label", choices=["good", "defect"], help="folder to save into")
    ap.add_argument("--camera", help="camera name or part of it, e.g. top, side, tripod")
    ap.add_argument("--times", default="0", help="seconds into each episode, comma separated; "
                    "negative counts from the end (default: 0 = first frame)")
    ap.add_argument("--episodes", help="only these episodes, e.g. 0-4,7")
    ap.add_argument("--roi", help="crop x,y,w,h as fractions (0-1), or 'config' to reuse the capture UI's crop")
    ap.add_argument("--preview", action="store_true", help="save one overview image instead of extracting")
    default_out = Path(__file__).resolve().parent.parent / "data/datasets/bricks"
    ap.add_argument("--out", default=str(default_out), help="dataset folder (default: data/datasets/bricks)")
    ap.add_argument("--storage", default=str(default_storage()), help="Studio storage folder")
    args = ap.parse_args()

    storage = Path(args.storage).expanduser()
    out = Path(args.out).expanduser().resolve()
    datasets = studio_datasets(storage)

    if args.list or not args.dataset:
        if not datasets:
            sys.exit(f"No Studio datasets found in {storage}")
        for d in datasets:
            info = load_info(d["path"])
            cams = ", ".join(k.removeprefix("observation.images.") for k in video_keys(info))
            print(f"{d['name']!r:28} {info['total_episodes']:>4} episodes  {info['fps']} fps  cameras: {cams}")
        if not args.list:
            print("\nPick one with --dataset NAME")
        return

    ds = find_dataset(datasets, args.dataset)
    info = load_info(ds["path"])
    keys = video_keys(info)
    if not args.camera:
        find_camera(keys, "\0")  # prints the camera list and exits
    key = find_camera(keys, args.camera)
    fps = float(info["fps"])
    times = [float(t) for t in args.times.split(",")]
    roi = parse_roi(args.roi, out)
    episodes = load_episodes(ds["path"])
    wanted = parse_episodes(args.episodes, [e["episode_index"] for e in episodes])
    episodes = [e for e in episodes if e["episode_index"] in wanted]
    if not episodes:
        sys.exit("No episodes to read.")
    if not args.preview and not args.label:
        sys.exit("Add --label good or --label defect (or --preview to check timing and crop first).")

    reader = VideoReader()
    saved, tiles = 0, []
    prefix = f"videos/{key}/"
    try:
        for ep in episodes:
            start, end = ep[prefix + "from_timestamp"], ep[prefix + "to_timestamp"]
            video = ds["path"] / info["video_path"].format(
                video_key=key, chunk_index=ep[prefix + "chunk_index"], file_index=ep[prefix + "file_index"])
            for t in (times[:1] if args.preview else times):
                at = start + t if t >= 0 else end + t
                at = min(max(at, start), end - 1.0 / fps)
                img = reader.frame_at(video, at, fps)
                if img is None:
                    print(f"  episode {ep['episode_index']}: no frame at {t}s, skipped")
                    continue
                if args.preview:
                    tiles.append(draw_preview(img, roi, f"ep {ep['episode_index']}  t={t:g}s"))
                    continue
                name = f"{safe(ds['name'])}_ep{ep['episode_index']:03d}_t{t:+.2f}.png"
                (out / args.label).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out / args.label / name), crop(img, roi))
                if roi:
                    (out / "_full" / args.label).mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out / "_full" / args.label / name), img)
                saved += 1
            print(f"  episode {ep['episode_index']} done", end="\r")
    finally:
        reader.close()

    if args.preview:
        out.mkdir(parents=True, exist_ok=True)
        dest = out / f"_preview_{safe(ds['name'])}_{safe(key.removeprefix('observation.images.'))}.jpg"
        cv2.imwrite(str(dest), contact_sheet(tiles))
        print(f"Preview of {len(tiles)} episodes saved to {dest}")
    else:
        print(f"Saved {saved} photos from {len(episodes)} episodes to {out / args.label}")


if __name__ == "__main__":
    main()
