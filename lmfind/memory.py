"""Live process memory, continuous 5Hz background telemetry, vmmap parsing, and host env state."""

from __future__ import annotations

import glob
import os
import platform
import re
import shutil
import statistics
import subprocess
import threading
import time

from lmfind.schemas import EnvironmentState


def _parse_size_to_gb(val_str: str, unit: str) -> float:
    val = float(val_str)
    u = unit.upper()
    scale = {
        "": 1.0 / (1024**3),
        "B": 1.0 / (1024**3),
        "K": 1.0 / (1024**2),
        "M": 1.0 / 1024.0,
        "G": 1.0,
        "T": 1024.0,
    }.get(u, 0.0)
    return val * scale


def parse_vmmap_summary(text: str) -> dict[str, float]:
    """Parse `vmmap --summary <pid>` on macOS to capture both physical footprint & mmap weights."""
    phys_gb = 0.0
    phys_peak_gb = 0.0
    mapped_virt_gb = 0.0
    mapped_res_gb = 0.0

    m_phys = re.search(r"Physical footprint:\s*(\d+(?:\.\d+)?)([KMGTPB]?)", text)
    if m_phys:
        phys_gb = _parse_size_to_gb(m_phys.group(1), m_phys.group(2))

    m_peak = re.search(r"Physical footprint \(peak\):\s*(\d+(?:\.\d+)?)([KMGTPB]?)", text)
    if m_peak:
        phys_peak_gb = _parse_size_to_gb(m_peak.group(1), m_peak.group(2))

    m_map = re.search(
        r"^mapped file\s+(\d+(?:\.\d+)?)([KMGTPB]?)\s+(\d+(?:\.\d+)?)([KMGTPB]?)",
        text,
        re.MULTILINE,
    )
    if m_map:
        mapped_virt_gb = _parse_size_to_gb(m_map.group(1), m_map.group(2))
        mapped_res_gb = _parse_size_to_gb(m_map.group(3), m_map.group(4))

    base_phys = max(phys_gb, phys_peak_gb)
    # On Apple Silicon, llama-server mmaps GGUF weights (not counted in Physical footprint).
    # During active inference mapped_res_gb holds the resident weights; if paged down between polls,
    # mapped_virt_gb reflects the mapped GGUF weight region.
    if mapped_res_gb >= 0.25:
        total_unified = base_phys + mapped_res_gb
    elif mapped_virt_gb >= 0.5:
        total_unified = max(base_phys, mapped_virt_gb + min(base_phys, 2.5))
    else:
        total_unified = base_phys

    return {
        "physical_footprint_gb": round(phys_gb, 2),
        "physical_footprint_peak_gb": round(phys_peak_gb, 2),
        "mapped_file_virtual_gb": round(mapped_virt_gb, 2),
        "mapped_file_resident_gb": round(mapped_res_gb, 2),
        "total_unified_gb": round(total_unified, 2),
    }


def _macos_vmmap_mem_gb(pid: int) -> float | None:
    if platform.system().lower() != "darwin" or not shutil.which("vmmap"):
        return None
    try:
        out = subprocess.check_output(
            ["vmmap", "--summary", str(pid)],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=8,
        )
        parsed = parse_vmmap_summary(out)
        return parsed["total_unified_gb"] if parsed["total_unified_gb"] > 0 else None
    except Exception:
        return None


def _nvidia_vram_gb(pid: int | None = None) -> float | None:
    if not shutil.which("nvidia-smi"):
        return None
    if pid is not None:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3,
            )
            pid_mb = 0.0
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                    pid_mb += float(parts[1])
            if pid_mb > 0:
                return round(pid_mb / 1024.0, 2)
        except Exception:
            pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        )
        total_mb = sum(float(line.strip()) for line in out.splitlines() if line.strip())
        return round(total_mb / 1024.0, 2) if total_mb > 0 else None
    except Exception:
        return None


def _process_rss_gb(pid: int) -> float | None:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True, timeout=2).strip()
        if out.isdigit():
            kb = int(out)
            return round(kb / (1024**2), 2) if kb > 0 else None
    except Exception:
        pass
    return None


def _macos_top_mem_gb(pid: int) -> float | None:
    if platform.system().lower() != "darwin":
        return None
    try:
        out = subprocess.check_output(
            ["top", "-l", "1", "-pid", str(pid), "-stats", "pid,mem"],
            text=True,
            timeout=3,
        )
        for line in out.splitlines():
            m = re.match(rf"^\s*{pid}\s+(\d+(?:\.\d+)?)([KMGTP])", line)
            if m:
                return round(_parse_size_to_gb(m.group(1), m.group(2)), 2)
    except Exception:
        pass
    return None


def measure_server_memory(
    pid: int | None,
    unified_memory: bool,
    use_vmmap: bool = True,
) -> tuple[float | None, float | None, str]:
    """Measure live (vram_gb, ram_gb, memory_source) for a running inference server."""
    if unified_memory:
        if pid is not None:
            if use_vmmap:
                vm = _macos_vmmap_mem_gb(pid)
                if vm is not None and vm > 0:
                    return vm, vm, "macos-vmmap"
            rss = _process_rss_gb(pid)
            top_mem = _macos_top_mem_gb(pid) if use_vmmap else None
            vals = [v for v in (rss, top_mem) if v is not None and v > 0]
            if vals:
                peak = max(vals)
                src = "macos-footprint" if top_mem and top_mem >= (rss or 0) else "proc-rss"
                return peak, peak, src
        return None, None, "estimated"

    vram = _nvidia_vram_gb(pid=pid)
    ram = _process_rss_gb(pid) if pid is not None else None
    if vram is not None:
        return vram, ram, "nvidia-smi"
    if ram is not None:
        return None, ram, "proc-rss"
    return None, None, "estimated"


def measure_power_watts() -> tuple[float | None, str | None]:
    """Measure live GPU/system power draw in Watts without requiring sudo."""
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                text=True,
                timeout=3,
            )
            watts = sum(
                float(line.strip())
                for line in out.splitlines()
                if line.strip() and line.strip() != "[N/A]"
            )
            if watts > 0:
                return round(watts, 1), "nvidia-smi"
        except Exception:
            pass

    if platform.system().lower() == "linux":
        total_w = 0.0
        for path in glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/power1_average"):
            try:
                with open(path, encoding="utf-8") as fh:
                    uw = int(fh.read().strip())
                if uw > 0:
                    total_w += uw / 1_000_000.0
            except Exception:
                continue
        if total_w > 0:
            return round(total_w, 1), "amd-hwmon"

    if platform.system().lower() == "darwin":
        try:
            out = subprocess.check_output(
                ["ioreg", "-rw0", "-c", "AppleSmartBattery"],
                text=True,
                timeout=2,
            )
            volt_m = re.search(r'"Voltage"\s*=\s*(\d+)', out)
            amp_m = re.search(r'"InstantAmperage"\s*=\s*(-?\d+)', out)
            charging_m = re.search(r'"ExternalConnected"\s*=\s*(Yes|No)', out)
            if volt_m and amp_m and charging_m and charging_m.group(1) == "No":
                volts = int(volt_m.group(1)) / 1000.0
                raw_ma = int(amp_m.group(1))
                if raw_ma > (1 << 63):
                    raw_ma -= 1 << 64
                amps = abs(raw_ma) / 1000.0
                watts = volts * amps
                if 2.0 <= watts <= 250.0:
                    return round(watts, 1), "macos-battery"
        except Exception:
            pass

    return None, None


def compute_efficiency(tg_tps: float, power_watts: float | None) -> tuple[float | None, float | None]:
    """Return (tokens_per_watt, joules_per_token) when power_watts > 0."""
    if not power_watts or power_watts <= 0 or tg_tps <= 0:
        return None, None
    return round(tg_tps / power_watts, 3), round(power_watts / tg_tps, 3)


def capture_environment_state() -> EnvironmentState:
    """Capture host power mode, GPU power limits, thermal state, GPU temp, and CPU load."""
    power_mode = "unknown"
    thermal_state = "unknown"
    gpu_temp_c: float | None = None
    power_limit_watts: float | None = None
    default_power_limit_watts: float | None = None
    cpu_load_1m: float | None = None
    cpu_cores = os.cpu_count() or 1

    try:
        cpu_load_1m = round(os.getloadavg()[0], 2)
    except Exception:
        pass

    sys_name = platform.system().lower()
    if sys_name == "darwin":
        try:
            batt = subprocess.check_output(["pmset", "-g", "batt"], text=True, timeout=2)
            if "AC Power" in batt:
                power_mode = "ac"
            elif "Battery Power" in batt:
                power_mode = "battery"
        except Exception:
            pass
        try:
            pm = subprocess.check_output(["pmset", "-g"], text=True, timeout=2)
            m_lpm = re.search(r"lowpowermode\s+(\d+)", pm)
            if m_lpm and m_lpm.group(1) == "1":
                power_mode = "low_power_mode"
        except Exception:
            pass
        try:
            therm = subprocess.check_output(["pmset", "-g", "therm"], text=True, timeout=2)
            m_spd = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", therm)
            if m_spd:
                pct = int(m_spd.group(1))
                thermal_state = "nominal" if pct >= 95 else "fair" if pct >= 75 else "serious" if pct >= 50 else "critical"
            elif "No thermal warning" in therm:
                thermal_state = "nominal"
        except Exception:
            pass
    elif sys_name == "linux":
        for ac_path in glob.glob("/sys/class/power_supply/AC*/online") + glob.glob("/sys/class/power_supply/ADP*/online"):
            try:
                val = Path(ac_path).read_text(encoding="utf-8").strip()
                power_mode = "ac" if val == "1" else "battery"
                break
            except Exception:
                continue

    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu,power.limit,power.default_limit",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=2,
            )
            temps: list[float] = []
            limits: list[float] = []
            defaults: list[float] = []
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if parts and parts[0] not in ("", "[N/A]"):
                    temps.append(float(parts[0]))
                if len(parts) >= 2 and parts[1] not in ("", "[N/A]"):
                    limits.append(float(parts[1]))
                if len(parts) >= 3 and parts[2] not in ("", "[N/A]"):
                    defaults.append(float(parts[2]))
            if temps:
                gpu_temp_c = round(max(temps), 1)
                if thermal_state == "unknown":
                    thermal_state = "nominal" if gpu_temp_c < 75 else "fair" if gpu_temp_c < 83 else "serious"
            if limits:
                power_limit_watts = round(sum(limits), 1)
            if defaults:
                default_power_limit_watts = round(sum(defaults), 1)
        except Exception:
            pass

    # Derive power tier (stock vs eco power-limited vs battery vs low_power)
    power_tier = "unknown"
    if power_mode == "low_power_mode":
        power_tier = "low_power"
    elif power_mode == "battery":
        power_tier = "battery"
    elif (
        power_limit_watts is not None
        and default_power_limit_watts is not None
        and default_power_limit_watts > 0
        and power_limit_watts <= default_power_limit_watts * 0.85
    ):
        power_tier = "eco"
    elif power_mode == "ac" or power_limit_watts is not None:
        power_tier = "stock"

    host_busy = bool(cpu_load_1m is not None and cpu_load_1m > max(2.0, cpu_cores * 0.6))
    return EnvironmentState(
        power_mode=power_mode,  # type: ignore[arg-type]
        power_tier=power_tier,  # type: ignore[arg-type]
        power_limit_watts=power_limit_watts,
        default_power_limit_watts=default_power_limit_watts,
        thermal_state=thermal_state,  # type: ignore[arg-type]
        gpu_temp_c=gpu_temp_c,
        cpu_load_1m=cpu_load_1m,
        cpu_cores=cpu_cores,
        host_busy=host_busy,
    )


class TelemetrySampler:
    """Background 5Hz sampler capturing true peak memory and active-minus-idle power (ΔW)."""

    def __init__(
        self,
        pid: int | None,
        unified_memory: bool,
        interval_s: float = 0.25,
    ) -> None:
        self.pid = pid
        self.unified_memory = unified_memory
        self.interval_s = interval_s
        self.idle_power_watts: float | None = None
        self.power_source: str | None = None
        self._active_power: list[float] = []
        self._vram_samples: list[float] = []
        self._ram_samples: list[float] = []
        self.memory_source: str = "estimated"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sample_idle_baseline(self, duration_s: float = 1.0) -> float | None:
        """Record a short pre-run idle power baseline."""
        samples: list[float] = []
        deadline = time.monotonic() + max(0.2, duration_s)
        while time.monotonic() < deadline:
            w, src = measure_power_watts()
            if w is not None:
                samples.append(w)
                self.power_source = src
            time.sleep(min(self.interval_s, 0.25))
        if samples:
            self.idle_power_watts = round(statistics.median(samples), 1)
        return self.idle_power_watts

    def _poll_loop(self) -> None:
        while not self._stop.is_set():
            w, src = measure_power_watts()
            if w is not None:
                self._active_power.append(w)
                self.power_source = src
            # Never call `vmmap` mid-inference on macOS (vmmap suspends the target Mach task!).
            # Poll non-invasive nvidia-smi / ps RSS during execution; `stop()` reads kernel-tracked
            # `Physical footprint (peak)` + mapped weights via vmmap once inference completes.
            v, r, msrc = measure_server_memory(
                pid=self.pid,
                unified_memory=self.unified_memory,
                use_vmmap=False,
            )
            if v is not None:
                self._vram_samples.append(v)
                if self.memory_source == "estimated":
                    self.memory_source = msrc
            if r is not None:
                self._ram_samples.append(r)
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, float | str | None]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

        # Final authoritative vmmap/nvidia-smi sample
        v, r, msrc = measure_server_memory(
            pid=self.pid,
            unified_memory=self.unified_memory,
            use_vmmap=True,
        )
        if v is not None:
            self._vram_samples.append(v)
            if msrc in ("macos-vmmap", "nvidia-smi") or self.memory_source == "estimated":
                self.memory_source = msrc
        if r is not None:
            self._ram_samples.append(r)

        active_w: float | None = None
        delta_w: float | None = None
        if self._active_power:
            # Trimmed median of active power samples
            ordered = sorted(self._active_power)
            trim = max(0, len(ordered) // 10)
            core = ordered[trim : len(ordered) - trim] if len(ordered) >= 5 else ordered
            active_w = round(statistics.median(core), 1)
            if self.idle_power_watts is not None:
                delta_w = round(max(0.0, active_w - self.idle_power_watts), 1)

        return {
            "peak_vram_gb": round(max(self._vram_samples), 2) if self._vram_samples else None,
            "peak_ram_gb": round(max(self._ram_samples), 2) if self._ram_samples else None,
            "memory_source": self.memory_source,
            "power_watts": active_w,
            "idle_power_watts": self.idle_power_watts,
            "delta_power_watts": delta_w,
            "power_source": self.power_source,
        }


# Needed for Linux sysfs path reading inside capture_environment_state
from pathlib import Path  # noqa: E402
