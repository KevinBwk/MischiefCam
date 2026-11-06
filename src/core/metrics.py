"""Raw timing records for latency reports (P50 / P95 across many clips).

Every run writes timings.json next to its events: all raw milliseconds, not summaries, so
scripts/latency_report.py can pool clips. Warm-up samples are flagged and excluded by the report:
the first frames of every run for the detector (measured 2026-10-24: ~100 ms vs ~20 ms after, the
tracker restarts per clip), but only the first call per process for a judge (later clips' first
calls were as fast as the rest; a per-clip rule would drop every one-per-clip explanation).
"""

from __future__ import annotations

import json
import math
import platform
import subprocess
from pathlib import Path

WARMUP_DETECTOR_FRAMES = 5  # first frames of a run
WARMUP_JUDGE_CALLS = 1      # first call of each judge in this process
_judges_seen: set[str] = set()


def wilson_interval(hits: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson interval of a proportion; with few clips it says more than the point estimate."""
    if n == 0:
        return None
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(max(0.0, centre - margin), 3), round(min(1.0, centre + margin), 3)


def is_false_alert(pts_s: float, entry: dict, grace_s: float = 5.0) -> bool:
    """An alert outside every positive or uncertain segment. `grace_s` after a segment still counts: the
    dwell time and the judge make alerts arrive late. end_s < 0 means until the end of the clip."""
    for segment in entry.get("segments", []):
        if segment["label"] in ("positive", "uncertain") and segment["start_s"] <= pts_s \
                and (segment["end_s"] < 0 or pts_s <= segment["end_s"] + grace_s):
            return False
    return True


def write_timings(stats, path: Path, mode: str) -> None:
    """mode: "batch" (as fast as possible) or "realtime" (paced playback / camera)."""
    judge_warmup = {}
    for name, values in stats.judge_ms.items():
        judge_warmup[name] = 0 if name in _judges_seen else min(WARMUP_JUDGE_CALLS, len(values))
        if values:
            _judges_seen.add(name)
    data = {
        "mode": mode,
        "warmup": {"detector_frames": WARMUP_DETECTOR_FRAMES, "judge_calls": judge_warmup},
        "detector_ms": [round(v, 2) for v in stats.detector_ms],
        "judge_ms": stats.judge_ms,
    }
    path.write_text(json.dumps(data), encoding="utf-8")


def machine_info() -> dict:
    """Model, chip and RAM of this machine (macOS via sysctl; best effort elsewhere)."""
    info = {"platform": platform.platform(), "machine": platform.processor() or platform.machine()}

    def sysctl(key: str) -> str | None:
        try:
            return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=5).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            return None
    model, chip, mem = sysctl("hw.model"), sysctl("machdep.cpu.brand_string"), sysctl("hw.memsize")
    if model:
        info["model"] = model
    if chip:
        info["chip"] = chip
    if mem and mem.isdigit():
        info["ram_gb"] = round(int(mem) / 2**30)
    return info
