"""Intel laptop telemetry from Linux procfs, sysfs, and optional GPU PMU counters."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from hardware_monitor import metric, number, ram_metric


def read_text(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def read_int(path):
    try:
        return int(read_text(path))
    except ValueError:
        return None


def fields(text):
    return {key: value.strip() for key, separator, value in (line.partition(":") for line in text.splitlines()) if separator}


def first_integer(words):
    try:
        return int(words.split()[0])
    except (ValueError, IndexError):
        return None


def cpu_times(proc):
    columns = read_text(proc / "stat").splitlines()
    if not columns:
        return None
    totals = [int(value) for value in columns[0].split()[1:9]]
    if len(totals) < 5:
        return None
    return sum(totals), totals[3] + totals[4]


def battery_power(sysfs):
    watts = []
    for battery in (sysfs / "class/power_supply").glob("*"):
        if read_text(battery / "type") != "Battery" or read_text(battery / "status") != "Discharging":
            continue
        power = read_int(battery / "power_now")
        if power:
            watts.append(abs(power) / 1_000_000)
            continue
        current, voltage = read_int(battery / "current_now"), read_int(battery / "voltage_now")
        if current and voltage and voltage > 0:
            watts.append(abs(current) * voltage / 10**12)
    return sum(watts) if watts else None


def temperatures(sysfs):
    cpu, thermal_zones = [], []
    for sensor in (sysfs / "class/hwmon").glob("hwmon*"):
        if read_text(sensor / "name") == "coretemp":
            for source in sensor.glob("temp*_input"):
                label = read_text(source.with_name(source.name.replace("_input", "_label")))
                temp = number(read_int(source), 1000, 125_000)
                if temp is not None and label.startswith("Package"):
                    cpu.append(temp / 1000)
    for zone in (sysfs / "class/thermal").glob("thermal_zone*"):
        kind = read_text(zone / "type")
        temp = number(read_int(zone / "temp"), 1000, 125_000)
        if temp is not None and kind in ("x86_pkg_temp", "acpitz"):
            (cpu if kind == "x86_pkg_temp" else thermal_zones).append(temp / 1000)
    if cpu:
        return metric(max(cpu), "°C", "CPU package")
    if thermal_zones:
        return metric(max(thermal_zones), "°C", "ACPI thermal zone")
    return metric(None, "°C", "No readable temperature sensor")


class IntelGPUMonitor:
    def __init__(self, card):
        self.process = None
        self.buffer = ""
        self.latest = None
        self.sample_time = 0
        executable = shutil.which("intel_gpu_top")
        if executable and card:
            try:
                self.process = subprocess.Popen(
                    [executable, "-J", "-s", "1000", "-o", "-", "-d", f"drm:/dev/dri/{card.name}"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                )
                os.set_blocking(self.process.stdout.fileno(), False)
            except OSError:
                self.close()

    def sample(self, now):
        if self.process is None:
            return None
        try:
            chunk = os.read(self.process.stdout.fileno(), 1_048_576)
        except BlockingIOError:
            chunk = b""
        self.buffer += chunk.decode("utf-8", errors="replace")
        decoder = json.JSONDecoder()
        while blob := self.buffer.lstrip(" \t\r\n[,"):
            try:
                record, end = decoder.raw_decode(blob)
            except ValueError:
                if len(blob) > 1_048_576:
                    self.buffer = ""
                break
            self.buffer = blob[end:]
            if not isinstance(record, dict) or not isinstance(record.get("engines"), dict):
                continue
            rates = [
                busy for engine in record["engines"].values()
                if isinstance(engine, dict) and (busy := number(engine.get("busy"), 0, 100)) is not None
            ]
            self.latest, self.sample_time = max(rates, default=None), now
        if now - self.sample_time <= 4:
            return self.latest
        return None

    def close(self):
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process.stdout.close()
            self.process = None


def drm_engine_counters(proc, pci_address):
    """Read only this user's open DRM clients for the selected PCI device."""
    clients, counters = set(), {}
    for process in proc.iterdir():
        if not process.name.isdigit():
            continue
        try:
            if process.stat().st_uid != os.getuid():
                continue
            fds = list((process / "fd").iterdir())
        except OSError:
            continue
        for fd in fds:
            try:
                if not os.readlink(fd).startswith("/dev/dri/"):
                    continue
            except OSError:
                continue
            data = fields(read_text(process / "fdinfo" / fd.name))
            client = data.get("drm-client-id")
            if client is None or client in clients or data.get("drm-pdev") != pci_address:
                continue
            clients.add(client)
            for name, value in data.items():
                match = re.fullmatch(r"drm-(engine|cycles)-(.+)", name)
                busy = first_integer(value)
                if not match or busy is None or busy < 0:
                    continue
                unit, engine = match.groups()
                if unit == "engine" and engine.startswith("capacity-"):
                    continue
                capacity = max(1, first_integer(data.get("drm-engine-capacity-" + engine, "")) or 1)
                total_cycles = first_integer(data.get("drm-total-cycles-" + engine, "")) if unit == "cycles" else None
                counters[client, engine, unit] = busy, total_cycles, capacity
    return counters


def drm_load(previous, current, seconds):
    loads = defaultdict(float)
    if seconds <= 0:
        return None
    for key, (busy, total, capacity) in current.items():
        if key not in previous:
            continue
        old_busy, old_total, _ = previous[key]
        _, engine, unit = key
        if unit == "cycles":
            if total is None or old_total is None:
                continue
            interval = total - old_total
        else:
            interval = seconds * 1_000_000_000
        if interval > 0 and busy >= old_busy:
            loads[engine, unit] += (busy - old_busy) / (interval * capacity) * 100
    return min(100.0, max(loads.values())) if loads else None


class LinuxTelemetry:
    def __init__(self, proc=Path("/proc"), sysfs=Path("/sys")):
        self.proc, self.sysfs = proc, sysfs
        self.previous_cpu = None
        self.preceding_time = None
        self.npu_times = {}
        self.energy = {}
        self.drm = {}
        cards = [
            card for card in sorted((sysfs / "class/drm").glob("card[0-9]*"))
            if card.name[4:].isdigit() and read_text(card / "device/vendor") == "0x8086"
        ]
        # The Intel processor's integrated graphics function is PCI device 02.0.
        self.card = next((card for card in cards if (card / "device").resolve().name.endswith(":00:02.0")), None)
        self.gpu = IntelGPUMonitor(self.card)

    def sample(self):
        now = time.monotonic()
        seconds = now - self.preceding_time if self.preceding_time is not None else 0
        self.preceding_time = now
        cpu = None
        current_cpu = cpu_times(self.proc)
        if current_cpu and self.previous_cpu:
            total = current_cpu[0] - self.previous_cpu[0]
            idle = current_cpu[1] - self.previous_cpu[1]
            if total > 0 and 0 <= idle <= total:
                cpu = 100 * (total - idle) / total
        self.previous_cpu = current_cpu
        memory = fields(read_text(self.proc / "meminfo"))
        total, available = (first_integer(memory.get(key, "")) for key in ("MemTotal", "MemAvailable"))
        return {
            "cpu": metric(cpu, "%", "All logical processors"),
            "ram": ram_metric(total * 1024, available * 1024)
                if total and available is not None and 0 <= available <= total else metric(None, "%", "System memory"),
            "igpu": self.gpu_metric(now, seconds),
            "npu": self.npu_metric(seconds),
            "thermal": temperatures(self.sysfs),
            "power": self.power_metric(seconds),
        }

    def gpu_metric(self, now, seconds):
        if not self.card:
            return metric(None, "%", "No Intel iGPU reported by DRM")
        gpu = self.gpu.sample(now)
        if gpu is not None:
            return metric(gpu, "%", "Intel GPU · busiest engine")
        current = drm_engine_counters(self.proc, (self.card / "device").resolve().name)
        gpu = drm_load(self.drm, current, seconds)
        self.drm = current
        return metric(gpu, "%", "Intel GPU · visible DRM clients" if gpu is not None else "No readable Intel GPU engine counter")

    def npu_metric(self, seconds):
        devices = (self.sysfs / "bus/pci/drivers/intel_vpu").glob("*:*")
        current = {device: value for device in devices if (value := read_int(device / "npu_busy_time_us")) is not None}
        loads = [
            min(100.0, (value - self.npu_times[device]) / (seconds * 10_000))
            for device, value in current.items()
            if seconds > 0 and device in self.npu_times and value >= self.npu_times[device]
        ]
        self.npu_times = current
        return metric(max(loads, default=None), "%", "Intel NPU · device busy time" if loads else "No readable Intel NPU counter")

    def power_metric(self, seconds):
        root = self.sysfs / "class/powercap"
        zones = {*root.glob("intel-rapl*:*"), *root.glob("intel-rapl*/intel-rapl*:*")}
        packages = {zone.resolve() for zone in zones if read_text(zone / "name").startswith("package-")}
        current = {zone: energy for zone in packages if (energy := read_int(zone / "energy_uj")) is not None}
        watts = []
        for zone, energy in current.items():
            if seconds <= 0 or zone not in self.energy:
                continue
            delta = energy - self.energy[zone]
            if delta < 0:
                limit = read_int(zone / "max_energy_range_uj")
                if limit is None:
                    continue
                delta += limit
            value = number(delta / (seconds * 1_000_000), 0, 500)
            if value is not None:
                watts.append(value)
        self.energy = current
        battery = battery_power(self.sysfs)
        if battery is not None:
            return metric(battery, "W", "Battery discharge")
        return metric(sum(watts) if watts else None, "W", "CPU package · Intel RAPL" if watts else "No readable power counter")

    def close(self):
        self.gpu.close()
