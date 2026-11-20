"""`hov env`: what this machine is and whether it is idle enough to measure.

Best effort: a missing tool or property leaves a field out instead of failing.
"""

from __future__ import annotations

import platform
import subprocess

import openvino as ov

from hov import devmon

PACKAGES = ("intel-level-zero-npu", "intel-driver-compiler-npu", "intel-fw-npu", "intel-opencl-icd",
            "libze-intel-gpu1", "intel-igc-core-2", "level-zero")
DEVICE_PROPS = ("FULL_DEVICE_NAME", "DEVICE_ARCHITECTURE", "GPU_DEVICE_TOTAL_MEM_SIZE", "NPU_DRIVER_VERSION",
                "NPU_DEVICE_TOTAL_MEM_SIZE", "OPTIMIZATION_CAPABILITIES")


def _cpu_model() -> str | None:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def _mem_gb() -> float | None:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                return round(int(line.split()[1]) / 2**20, 1)
    except OSError:
        pass
    return None


def _packages() -> dict:
    try:
        out = subprocess.run(["dpkg-query", "-W", "-f=${Package} ${Version}\n", *PACKAGES],
                             capture_output=True, text=True).stdout
    except OSError:
        return {}
    return dict(line.split(" ", 1) for line in out.splitlines() if " " in line)


def preflight(quiet_seconds: float = 2.0) -> dict:
    core = ov.Core()
    devices = {}
    for d in core.available_devices:
        props = {}
        for k in DEVICE_PROPS:
            try:
                v = core.get_property(d, k)
                props[k] = v if isinstance(v, (int, float, str)) else [str(x) for x in v]
            except (RuntimeError, TypeError):
                pass
        devices[d] = props
    return {"openvino": ov.__version__, "python": platform.python_version(), "kernel": platform.release(),
            "cpu": _cpu_model(), "mem_gb": _mem_gb(), "devices": devices, "packages": _packages(),
            "quiet": devmon.quiet(quiet_seconds)}
