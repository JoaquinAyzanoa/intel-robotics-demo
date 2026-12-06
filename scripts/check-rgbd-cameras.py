"""Check the three cameras and metric depth together before moving the robot."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import draccus
import numpy as np
from lerobot.cameras import make_cameras_from_configs
from lerobot.scripts.lerobot_record import RecordConfig


def probe(name, camera, config, start):
    """Sample each live feed over the same time window."""
    count = 0
    valid_depth = None
    while monotonic() < start + 5:
        rgb = camera.async_read(timeout_ms=2000)
        if rgb.dtype != np.uint8 or rgb.shape != (config.height, config.width, 3):
            raise ValueError(f"{name}: unexpected RGB frame {rgb.shape} {rgb.dtype}")
        if getattr(config, "use_depth", False):
            depth = camera.read_latest_depth()
            if depth.dtype != np.uint16 or depth.shape != (config.height, config.width, 1):
                raise ValueError(f"{name}: unexpected depth frame {depth.shape} {depth.dtype}")
            values = depth[depth > 0]
            if values.size:
                valid_depth = float(np.median(values))
        count += 1
    if count < 2:
        raise RuntimeError(f"{name}: only {count} fresh RGB samples")
    if getattr(config, "use_depth", False) and valid_depth is None:
        raise RuntimeError(f"{name}: no valid depth samples; aim the camera at the work surface")
    depth_result = "" if valid_depth is None else f", valid depth, median {valid_depth:.0f} mm"
    return f"{name}: {count} RGB samples in 5 seconds{depth_result}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--depth-streams", type=int, choices=(1, 2), default=1)
    args, overrides = parser.parse_known_args()
    configs = draccus.parse(RecordConfig, config_path=args.config, args=overrides).robot.cameras
    if len(configs) != 3 or sum(getattr(c, "use_depth", False) for c in configs.values()) != args.depth_streams:
        raise ValueError(f"Expected three color cameras with {args.depth_streams} depth streams")

    serials = [c.serial_number_or_name for c in configs.values() if c.type == "intelrealsense"]
    if len(set(serials)) != len(serials):
        raise ValueError("The RealSense configurations point to the same device")

    video_paths = [Path(c.index_or_path).resolve(strict=True) for c in configs.values() if c.type == "opencv"]
    if len(set(video_paths)) != len(video_paths):
        raise ValueError("The two color-only configurations point to the same device")

    cameras = make_cameras_from_configs(configs)
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=len(cameras)) as pool:
        for camera in cameras.values():
            camera.connect()
            stack.callback(camera.disconnect)
        start = monotonic()
        checks = [pool.submit(probe, key, camera, configs[key], start) for key, camera in cameras.items()]
        for check in checks:
            print(check.result())


if __name__ == "__main__":
    main()
