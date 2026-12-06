"""Check or record the SO-101 setup with macOS UVC and native D415 depth."""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import runpy
import sys
from time import monotonic

from lerobot.cameras.camera import Camera
from lerobot.cameras.configs import CameraConfig
from physicalai.capture import UVCCamera


@CameraConfig.register_subclass("mac_uvc")
@dataclass(kw_only=True)
class MacUVCCameraConfig(CameraConfig):
    uuid: str


class MacUVCCamera(Camera):
    """Expose the same USB device IDs that Studio uses to LeRobot."""

    def __init__(self, config: MacUVCCameraConfig):
        super().__init__(config)
        self._camera = UVCCamera(
            device={"uuid": config.uuid}, width=config.width, height=config.height, fps=config.fps
        )

    @property
    def is_connected(self):
        return self._camera.is_connected

    @staticmethod
    def find_cameras():
        return [
            {"name": device.name, **device.hardware_payload}
            for device in UVCCamera.discover()
            if device.hardware_payload and "uuid" in device.hardware_payload
        ]

    def connect(self, warmup=True):
        self._camera.connect()

    def disconnect(self):
        self._camera.disconnect()

    def read(self):
        return self.async_read()

    def async_read(self, timeout_ms=200):
        return self._camera.read(timeout=timeout_ms / 1000).data

    def read_latest(self, max_age_ms=500):
        frame = self._camera.read_latest()
        if monotonic() - frame.timestamp > max_age_ms / 1000:
            raise TimeoutError(f"Stale frame from {self._camera.device_id}")
        return frame.data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "record", "ui"))
    parser.add_argument("--sdk-directory", type=Path)
    parser.add_argument("--replace-idle", action="store_true")
    args, overrides = parser.parse_known_args()
    project_dir = Path(__file__).resolve().parents[1]
    sdk_dir = args.sdk_directory or project_dir / ".physicalai-data" / "realsense-sdk-2.59.2"
    if args.sdk_directory or sdk_dir.is_dir():
        sys.path.insert(0, str(sdk_dir.resolve(strict=True)))
    os.chdir(project_dir)
    config = "configs/so101-mac-rgbd.yaml"
    if args.mode == "check":
        sys.argv[1:] = [config, "--depth-streams=2", *overrides]
        check_script = Path(__file__).with_name("check-rgbd-cameras.py")
        runpy.run_path(str(check_script))["main"]()
    elif args.mode == "ui":
        panel = Path(__file__).with_name("mac-recording-ui.py")
        runpy.run_path(str(panel))["serve"](Path(config), overrides, replace_idle=args.replace_idle)
    else:
        from lerobot.scripts.lerobot_record import main as record

        sys.argv[1:] = [f"--config_path={config}", *overrides]
        record()


if __name__ == "__main__":
    main()
