"""Device busy counters from sysfs and /proc, read at the start and end of a measurement window.

GPU: Xe gt idle residency (`tile0/gt*/gtidle/idle_residency_ms`); busy = 1 - idle / wall.
NPU: `npu_busy_time_us` of the accel device. CPU: /proc/stat jiffies over all cores.
Counters are system-wide, so another tenant shows up as load: `quiet()` uses the same window.
"""

from __future__ import annotations

import glob
import time
from dataclasses import dataclass


def _read_int(path: str) -> int | None:
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


GT_IDLE = sorted(glob.glob("/sys/class/drm/card[0-9]*/device/tile0/gt*/gtidle/idle_residency_ms"))
NPU_BUSY = sorted(glob.glob("/sys/class/accel/accel*/device/npu_busy_time_us"))


def _cpu() -> tuple[int, int]:
    with open("/proc/stat") as f:
        vals = [int(v) for v in f.readline().split()[1:]]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    return sum(vals) - idle, sum(vals)


@dataclass
class Snapshot:
    t: float
    gt_idle_ms: list[int | None]
    npu_busy_us: int | None
    cpu_busy: int
    cpu_total: int


def snap() -> Snapshot:
    busy, total = _cpu()
    return Snapshot(time.monotonic(), [_read_int(p) for p in GT_IDLE],
                    _read_int(NPU_BUSY[0]) if NPU_BUSY else None, busy, total)


def busy(a: Snapshot, b: Snapshot) -> dict:
    """Busy fractions between two snapshots: gpu (gt0, the render/compute GT), gpu_media (gt1), npu, cpu."""
    wall_ms = (b.t - a.t) * 1000
    out: dict = {"wall_s": round(wall_ms / 1000, 3)}
    if wall_ms <= 0:
        return out
    for i, key in enumerate(("gpu", "gpu_media")):
        if i < len(a.gt_idle_ms) and a.gt_idle_ms[i] is not None and b.gt_idle_ms[i] is not None:
            out[key] = round(min(1.0, max(0.0, 1 - (b.gt_idle_ms[i] - a.gt_idle_ms[i]) / wall_ms)), 3)
    if a.npu_busy_us is not None and b.npu_busy_us is not None:
        out["npu"] = round(min(1.0, (b.npu_busy_us - a.npu_busy_us) / 1000 / wall_ms), 3)
    if b.cpu_total > a.cpu_total:
        out["cpu"] = round((b.cpu_busy - a.cpu_busy) / (b.cpu_total - a.cpu_total), 3)
    return out


QUIET_LIMITS = {"gpu": 0.05, "npu": 0.02, "cpu": 0.15}


def quiet(seconds: float = 2.0, limits: dict | None = None) -> dict:
    """Measure idle load; `quiet` is False when any device is busier than its limit."""
    limits = limits or QUIET_LIMITS
    a = snap()
    time.sleep(seconds)
    load = busy(a, snap())
    loud = {k: v for k, v in load.items() if k in limits and v > limits[k]}
    return {"quiet": not loud, "load": load, "limits": limits, "busy_devices": sorted(loud)}
