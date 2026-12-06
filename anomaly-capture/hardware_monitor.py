"""Sample local host telemetry independently of inspection and robot actions."""

from __future__ import annotations

import ctypes as c
import logging
import math
import plistlib
import subprocess
import sys
import threading
import time

LOGGER = logging.getLogger(__name__)
GIB = 1024 ** 3


def metric(value, unit, detail):
    return {"value": value, "unit": unit, "detail": detail}


def ram_metric(total, available):
    if not total:
        return metric(None, "%", "System memory")
    used = total - available
    return metric(used * 100 / total, "%", f"{used / GIB:.1f} / {total / GIB:.1f} GiB used")


def number(value, minimum, maximum):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and minimum <= value <= maximum:
        return float(value)
    return None


def read_ioreg(class_name):
    try:
        output = subprocess.run(
            ["/usr/sbin/ioreg", "-r", "-c", class_name, "-a"], capture_output=True, check=True, timeout=1,
        ).stdout
        return plistlib.loads(output)
    except (OSError, ValueError, plistlib.InvalidFileException, subprocess.SubprocessError):
        return []


def thermal_state_reader():
    c.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    objc = c.CDLL("/usr/lib/libobjc.A.dylib")
    get_class = c.CFUNCTYPE(c.c_void_p, c.c_char_p)(("objc_getClass", objc))
    selector = c.CFUNCTYPE(c.c_void_p, c.c_char_p)(("sel_registerName", objc))
    get_object = c.CFUNCTYPE(c.c_void_p, c.c_void_p, c.c_void_p)(("objc_msgSend", objc))
    read_state = c.CFUNCTYPE(c.c_long, c.c_void_p, c.c_void_p)(("objc_msgSend", objc))
    process = get_object(get_class(b"NSProcessInfo"), selector(b"processInfo"))
    thermal_state = selector(b"thermalState")
    names = {0: "Nominal", 1: "Fair", 2: "Serious", 3: "Critical"}
    return lambda: names.get(read_state(process, thermal_state))


class PortableTelemetry:
    def __init__(self):
        try:
            import psutil
        except ImportError:
            self.system = None
        else:
            self.system = psutil
            self.system.cpu_percent()
        self.mac = sys.platform == "darwin"
        self.read_thermal_state = lambda: None
        if self.mac:
            try:
                self.read_thermal_state = thermal_state_reader()
            except (OSError, AttributeError) as error:
                LOGGER.debug("macOS thermal state is unavailable: %s", error)

    def sample(self):
        readings = {
            "cpu": metric(None, "%", "All logical processors"),
            "ram": metric(None, "%", "System memory"),
            "igpu": metric(None, "%", "GPU telemetry unavailable"),
            "npu": metric(None, "%", "Accelerator utilization unavailable"),
            "thermal": metric(None, "°C", "No temperature sensor exposed"),
            "power": metric(None, "W", "No power sensor exposed"),
        }
        if self.system:
            memory = self.system.virtual_memory()
            readings["cpu"] = metric(self.system.cpu_percent(), "%", "All logical processors")
            readings["ram"] = ram_metric(memory.total, memory.available)
        if not self.mac:
            return readings
        accelerators = read_ioreg("IOAccelerator")
        for device in accelerators:
            if not device.get("IORegistryEntryName", "").startswith("AGX"):
                continue
            usage = number(device.get("PerformanceStatistics", {}).get("Device Utilization %"), 0, 100)
            readings["igpu"] = metric(usage, "%", "Apple integrated GPU")
            break
        battery = next(iter(read_ioreg("AppleSmartBattery")), {})
        temperature = number(battery.get("Temperature"), 1, 10000)
        load = number(battery.get("PowerTelemetryData", {}).get("SystemLoad"), 1, 500_000)
        readings["npu"] = metric(None, "%", "Apple Neural Engine utilization unavailable")
        readings["thermal"] = metric(
            self.read_thermal_state(), "", f"Battery {temperature / 100:.1f} °C" if temperature is not None else "macOS thermal state",
        )
        power = metric(load / 1000, "W", "Mac system load") if load is not None else metric(None, "W", "No readable power counter")
        if load is None and battery.get("ExternalConnected") is False:
            current = number(battery.get("InstantAmperage"), -50_000, -1)
            voltage = number(battery.get("Voltage"), 1, 30_000)
            if current is not None and voltage is not None:
                power = metric(-current * voltage / 1_000_000, "W", "Battery discharge")
        readings["power"] = power
        return readings

    def close(self):
        pass


class HardwareMonitor:
    def __init__(self):
        self.snapshot = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, name="hardware-telemetry", daemon=True)

    def start(self):
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)

    def run(self):
        try:
            if sys.platform.startswith("linux"):
                from linux_telemetry import LinuxTelemetry

                reader = LinuxTelemetry()
            else:
                reader = PortableTelemetry()
        except (OSError, AttributeError) as error:
            LOGGER.debug("Could not initialize hardware monitoring: %s", error)
            self.snapshot = {"sampled_at": time.time()}
            return
        try:
            ready = False
            while not self.stop.is_set():
                try:
                    readings = reader.sample()
                    # The first sample primes cumulative CPU and engine counters.
                    if ready:
                        self.snapshot = {"sampled_at": time.time(), **readings}
                    ready = True
                except (ValueError, OSError, TypeError) as error:
                    LOGGER.debug("Could not sample hardware: %s", error)
                    self.snapshot = {"sampled_at": time.time()}
                self.stop.wait(2.0)
        finally:
            reader.close()
