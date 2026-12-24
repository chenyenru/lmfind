"""Cross-platform local hardware & inference-engine fingerprinting for lmfind CLI."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from lmfind.schemas import BackendKind, GPUDevice, HardwareProfile, OSKind


def _run(cmd: list[str], timeout: int = 5) -> str | None:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=timeout)
        return out.decode("utf-8", errors="replace").strip()
    except Exception:
        return None


def _detect_os() -> OSKind:
    sys_name = platform.system().lower()
    if sys_name == "darwin":
        return "macos"
    if sys_name == "windows":
        return "windows"
    return "linux"


def _detect_ram_gb(os_kind: OSKind) -> float:
    if os_kind == "macos":
        raw = _run(["sysctl", "-n", "hw.memsize"])
        if raw and raw.isdigit():
            return round(int(raw) / (1024**3), 1)
    elif os_kind == "linux":
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024**2), 1)
        except OSError:
            pass
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
        return round((page_size * pages) / (1024**3), 1)
    except Exception:
        return 16.0


def _detect_cpu(os_kind: OSKind) -> str:
    if os_kind == "macos":
        brand = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        if brand:
            return brand
    elif os_kind == "linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if "model name" in line:
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    elif os_kind == "windows":
        wmic = _run(["wmic", "cpu", "get", "Name"])
        if wmic:
            lines = [ln.strip() for ln in wmic.splitlines() if ln.strip() and ln.strip().lower() != "name"]
            if lines:
                return lines[0]
    return platform.processor() or platform.machine() or "Unknown CPU"


def _detect_cpu_topology(os_kind: OSKind) -> tuple[int | None, int | None, list[str]]:
    """Detect physical CPU cores, logical threads, and key SIMD extensions (AVX-512/AVX2/AMX/NEON)."""
    threads = os.cpu_count()
    cores: int | None = None
    simd: list[str] = []

    if os_kind == "macos":
        phys = _run(["sysctl", "-n", "hw.physicalcpu"])
        if phys and phys.isdigit():
            cores = int(phys)
        mach = platform.machine().lower()
        if mach in ("arm64", "aarch64"):
            simd.append("NEON")
            amx = _run(["sysctl", "-n", "hw.optional.amx_version"])
            if amx and amx.isdigit() and int(amx) > 0:
                simd.append("AMX")
            sme = _run(["sysctl", "-n", "hw.optional.arm.FEAT_SME"])
            if sme == "1":
                simd.append("SME")
        else:
            feats = (_run(["sysctl", "-n", "machdep.cpu.features"]) or "").lower()
            leaf7 = (_run(["sysctl", "-n", "machdep.cpu.leaf7_features"]) or "").lower()
            all_f = f"{feats} {leaf7}"
            if "avx512" in all_f:
                simd.append("AVX-512")
            if "avx2" in all_f:
                simd.append("AVX2")
    elif os_kind == "linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                text = fh.read()
            phys_pairs: set[tuple[str, str]] = set()
            cur_phys = "0"
            flags_str = ""
            for line in text.splitlines():
                if line.startswith("physical id"):
                    cur_phys = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    phys_pairs.add((cur_phys, line.split(":", 1)[1].strip()))
                elif (line.startswith("flags") or line.startswith("Features")) and not flags_str:
                    flags_str = line.split(":", 1)[1].lower()
            if phys_pairs:
                cores = len(phys_pairs)
            flag_set = set(flags_str.split())
            if flag_set & {"amx_bf16", "amx_int8", "amx_tile"}:
                simd.append("AMX")
            if "avx512f" in flag_set:
                simd.append("AVX-512")
            if "avx2" in flag_set:
                simd.append("AVX2")
            if flag_set & {"avx512_vnni", "avx_vnni"}:
                simd.append("VNNI")
            if flag_set & {"asimd", "neon"}:
                simd.append("NEON")
            if flag_set & {"sve", "sve2"}:
                simd.append("SVE")
            if "i8mm" in flag_set:
                simd.append("I8MM")
        except OSError:
            pass

    if cores is None and threads:
        cores = threads
    return cores, threads, simd


def _detect_nvidia() -> tuple[list[GPUDevice], str | None]:
    if not shutil.which("nvidia-smi"):
        return [], None
    out = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if not out:
        return [], None

    grouped: dict[tuple[str, float], int] = {}
    driver: str | None = None
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        name = parts[0]
        vram_gb = round(float(parts[1]) / 1024.0, 1)
        if len(parts) >= 3 and not driver:
            driver = f"NVIDIA Driver {parts[2]}"
        key = (name, vram_gb)
        grouped[key] = grouped.get(key, 0) + 1

    gpus = [
        GPUDevice(name=name, vendor="nvidia", vram_gb=vram, count=count)
        for (name, vram), count in grouped.items()
    ]
    return gpus, driver


def _detect_amd_or_vulkan() -> tuple[list[GPUDevice], BackendKind | None, str | None]:
    """Detect AMD ROCm / Linux DRM VRAM or Vulkan GPUs (AMD/Intel) so non-NVIDIA rigs aren't CPU-only."""
    # 1. Linux DRM sysfs (works for AMD amdgpu & Intel Xe/i915 with zero extra tools)
    if platform.system().lower() == "linux":
        import glob

        gpus: list[GPUDevice] = []
        for vram_path in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_total")):
            try:
                vram_bytes = int(open(vram_path, encoding="utf-8").read().strip())
                vram_gb = round(vram_bytes / (1024**3), 1)
                if vram_gb <= 0:
                    continue
                vendor_path = vram_path.replace("mem_info_vram_total", "vendor")
                vendor_hex = open(vendor_path, encoding="utf-8").read().strip().lower() if os.path.exists(vendor_path) else ""
                vendor = "amd" if "1002" in vendor_hex else "intel" if "8086" in vendor_hex else "amd"
                name = "AMD Radeon GPU" if vendor == "amd" else "Intel Arc GPU"
                gpus.append(GPUDevice(name=name, vendor=vendor, vram_gb=vram_gb, count=1))  # type: ignore[arg-type]
            except Exception:
                continue
        if gpus:
            backend: BackendKind = "rocm" if shutil.which("rocm-smi") and gpus[0].vendor == "amd" else "vulkan"
            return gpus, backend, f"Linux DRM / {backend.upper()}"

    # 2. Cross-platform vulkaninfo fallback (AMD/Intel on Linux/Windows)
    if shutil.which("vulkaninfo"):
        out = _run(["vulkaninfo", "--summary"], timeout=4)
        if out:
            names = re.findall(r"deviceName\s*=\s*(.+)", out)
            discrete = [n.strip() for n in names if not any(sw in n.lower() for sw in ("llvmpipe", "swiftshader"))]
            if discrete:
                name = discrete[0]
                low = name.lower()
                vendor = "amd" if ("amd" in low or "radeon" in low) else "intel" if "intel" in low else "nvidia"
                # Extract heap size if reported
                heap_m = re.search(r"size\s*=\s*(\d+)\s*\(", out)
                vram_gb = round(int(heap_m.group(1)) / (1024**3), 1) if heap_m else 8.0
                return [GPUDevice(name=name, vendor=vendor, vram_gb=max(vram_gb, 1.0), count=1)], "vulkan", "Vulkan"  # type: ignore[arg-type]
    return [], None, None


def _detect_apple_gpu(cpu: str, ram_gb: float) -> tuple[list[GPUDevice], str | None]:
    # Respect custom macOS Metal wired memory limit when configured (`sysctl iogpu.wired_limit_mb`)
    usable_vram = round(ram_gb * 0.78, 1)
    wired_raw = _run(["sysctl", "-n", "iogpu.wired_limit_mb"])
    if wired_raw and wired_raw.isdigit() and int(wired_raw) > 0:
        usable_vram = round(min(ram_gb, int(wired_raw) / 1024.0), 1)
    gpu_name = cpu if "Apple" in cpu else "Apple Silicon GPU"
    sp = _run(["system_profiler", "SPDisplaysDataType"])
    if sp:
        chip_match = re.search(r"Chipset Model:\s*(.+)", sp)
        cores_match = re.search(r"Total Number of Cores:\s*(\d+)", sp)
        if chip_match:
            chip = chip_match.group(1).strip()
            if cores_match:
                gpu_name = f"{chip} {cores_match.group(1)}-core GPU"
            else:
                gpu_name = chip
    mac_ver = platform.mac_ver()[0]
    driver = f"macOS {mac_ver} / Metal" if mac_ver else "Apple Metal"
    return [GPUDevice(name=gpu_name, vendor="apple", vram_gb=usable_vram, count=1)], driver


def detect_hardware() -> HardwareProfile:
    os_kind = _detect_os()
    ram_gb = _detect_ram_gb(os_kind)
    cpu = _detect_cpu(os_kind)
    cpu_cores, cpu_threads, cpu_simd = _detect_cpu_topology(os_kind)

    gpus: list[GPUDevice] = []
    unified_memory = False
    backend: BackendKind = "cpu"
    driver: str | None = None

    if os_kind == "macos" and platform.machine().lower() in ("arm64", "aarch64"):
        gpus, driver = _detect_apple_gpu(cpu, ram_gb)
        unified_memory = True
        backend = "metal"
    else:
        gpus, driver = _detect_nvidia()
        if gpus:
            backend = "cuda"
        else:
            alt_gpus, alt_backend, alt_driver = _detect_amd_or_vulkan()
            if alt_gpus and alt_backend:
                gpus = alt_gpus
                backend = alt_backend
                driver = alt_driver

    total_vram = round(sum(g.vram_gb * g.count for g in gpus), 1)

    if unified_memory and gpus:
        summary = f"{gpus[0].name} ({ram_gb:.0f} GB Unified)"
    elif gpus:
        gpu_desc = " + ".join(f"{g.count}x {g.name}" for g in gpus)
        summary = f"{gpu_desc} ({total_vram:.0f} GB VRAM) + {ram_gb:.0f} GB RAM"
    else:
        simd_tag = f" · {'/'.join(cpu_simd[:2])}" if cpu_simd else ""
        cores_tag = f" {cpu_cores}c" if cpu_cores else ""
        summary = f"CPU Only ({cpu}{cores_tag}{simd_tag}) + {ram_gb:.0f} GB RAM"

    return HardwareProfile(
        summary=summary,
        gpus=gpus,
        unified_memory=unified_memory,
        total_vram_gb=total_vram,
        system_ram_gb=ram_gb,
        cpu=cpu,
        cpu_cores=cpu_cores,
        cpu_threads=cpu_threads,
        cpu_simd=cpu_simd,
        os=os_kind,
        backend=backend,
        driver_version=driver,
    )


def detect_installed_engines() -> dict[str, str | None]:
    """Return available local inference binaries and versions where detectable."""
    result: dict[str, str | None] = {
        "llama-bench": shutil.which("llama-bench"),
        "llama-server": shutil.which("llama-server"),
        "vllm": shutil.which("vllm"),
        "mlx_lm.server": shutil.which("mlx_lm.server"),
        "ollama": shutil.which("ollama"),
    }
    return result
