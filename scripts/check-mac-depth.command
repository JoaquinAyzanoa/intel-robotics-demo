#!/bin/bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python="$project_dir/physical-ai-studio/application/backend/.venv/bin/python"
log_file="$project_dir/.physicalai-data/logs/macos-depth-check.log"
sdk_dir="${1:-$project_dir/.physicalai-data/realsense-sdk-2.59.2}"

echo "Checking native depth from both D415s and the three color views."
echo "Enter your Mac administrator password at the Terminal prompt to grant USB access."

/usr/bin/sudo -- "$python" -I -B -u - "$sdk_dir" <<'PY' 2>&1 | /usr/bin/tee "$log_file"
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

if Path(sys.argv[1]).is_dir():
    sys.path.insert(0, sys.argv[1])

import numpy as np
import pyrealsense2 as rs

print(f"RealSense module: {rs.__file__}")
rs.log_to_console(rs.log_severity.warn)
context = rs.context()
devices = context.query_devices()
print(f"RealSense SDK detected {len(devices)} USB device entries")


def read_depth(frame):
    frame = frame.as_depth_frame()
    depth = np.asanyarray(frame.get_data())
    if depth.ndim != 2 or depth.dtype != np.uint16:
        raise RuntimeError(f"Unexpected native depth format: {depth.shape} {depth.dtype}")
    valid = depth[depth > 0]
    units = frame.get_units()
    median_mm = np.median(valid) * units * 1000 if valid.size else None
    return depth, units, median_mm


serials = []
for index in range(len(devices)):
    try:
        device = devices[index]
        name = device.get_info(rs.camera_info.name)
        serial = device.get_info(rs.camera_info.serial_number)
        sensor = device.first_depth_sensor()
        print(f"{name} {serial} exposes a native depth sensor")
        serials.append(serial)
    except RuntimeError as error:
        print(f"Cannot access RealSense entry {index}: {error}")

if len(serials) < 2:
    if serials:
        profiles = [
            entry.as_video_stream_profile()
            for entry in sensor.get_stream_profiles()
            if entry.stream_type() == rs.stream.depth and entry.format() == rs.format.z16
        ]
        preferred = next(
            (p for p in profiles if (p.width(), p.height(), p.fps()) == (640, 480, 30)),
            profiles[0] if profiles else None,
        )
        if preferred is None:
            raise SystemExit("The detected camera exposes no Z16 profile.")
        queue = rs.frame_queue(4)
        sensor.open(preferred)
        try:
            sensor.start(queue)
            try:
                for _ in range(30):
                    _, _, depth_mm = read_depth(queue.wait_for_frame(1800))
                    if depth_mm is not None:
                        print(f"Verified one live native depth feed, median {depth_mm:.0f} mm.")
                        break
                else:
                    print("The detected depth sensor returned no valid distance pixels.")
            finally:
                sensor.stop()
        finally:
            sensor.close()
    raise SystemExit("Five-feed check requires two accessible RealSense depth sensors.")

from physicalai.capture import UVCCamera

with TemporaryDirectory(prefix="mac-rgbd-check-") as directory, ExitStack() as stack:
    innomaker = UVCCamera(device={"uuid": "0x11440000c456366"}, width=640, height=480, fps=30)
    innomaker.connect()
    stack.callback(innomaker.disconnect)
    cameras = {}
    # D415 color + depth at this profile fits on a USB 3 data connection.
    for serial in serials:
        camera = rs.pipeline(context)
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
        camera.start(config)
        stack.callback(camera.stop)
        cameras[serial] = camera

    counts = dict.fromkeys(cameras, 0)
    ranges = {}
    color_count = 0
    samples = []
    deadline = monotonic() + 5
    while monotonic() < deadline:
        frame = innomaker.read(timeout=2).data
        if frame.shape != (480, 640, 3) or frame.dtype != np.uint8:
            raise RuntimeError(f"Unexpected Innomaker color format: {frame.shape} {frame.dtype}")
        color_count += 1
        sample = {"innomaker_rgb": frame.copy()} if len(samples) < 8 else None
        for serial, camera in cameras.items():
            frames = camera.wait_for_frames(2000)
            color = np.asanyarray(frames.get_color_frame().get_data())
            if color.shape != (480, 640, 3) or color.dtype != np.uint8:
                raise RuntimeError(f"Unexpected D415 color format: {color.shape} {color.dtype}")
            depth, units, depth_mm = read_depth(frames.get_depth_frame())
            if depth_mm is not None:
                ranges[serial] = depth_mm
            counts[serial] += 1
            if sample is not None:
                sample[f"{serial}_rgb"] = color.copy()
                sample[f"{serial}_depth"] = depth.copy()
                sample[f"{serial}_depth_units"] = units
        if sample is not None:
            samples.append(sample)
    print(f"Innomaker: {color_count} color frames")
    for serial, count in counts.items():
        print(f"D415 {serial}: {count} RGB-D pairs, median {ranges.get(serial, float('nan')):.0f} mm")
    if color_count < 2 or any(count < 2 for count in counts.values()) or len(ranges) != 2:
        raise SystemExit("The five-feed check did not receive usable frames from every camera.")
    path = Path(directory) / "sample.npz"
    arrays = {name: np.stack([sample[name] for sample in samples]) for name in samples[0]}
    np.savez(path, **arrays)
    with np.load(path) as saved:
        for name, original in arrays.items():
            if not np.array_equal(saved[name], original):
                raise RuntimeError(f"Saved samples did not match the live feed: {name}")
    print("PASS: captured all five streams together and verified sample frames written to disk.")
PY
