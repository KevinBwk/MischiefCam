"""Shared Hailo-10H (ASUS UGen300) device for the three Stage II backends.

Detector, CLIP encoder and VLM all run on the same chip, so the whole process opens exactly one
`VDevice` and hands it to every backend (the layout ugen300-demos uses and the one HailoRT's default
ROUND_ROBIN scheduler is built for). `hailo_platform` only exists on the Linux / Windows host with the
HailoRT wheel installed, never on the Mac, so it is imported inside functions only; importing this
module is always safe.

See notes/research/2026-11-03_ugen300_integration.md, section 5, for the sources behind these choices.
"""

from __future__ import annotations

import atexit
import ctypes
import threading

# Defaults mirror `[hailo]` in config/default.toml; `configure()` overlays the real config on top.
DEFAULTS: dict = {
    "release_on_exit": False,
    "vlm_on_demand": False,
    "idle_unload_s": 60.0,
    "optimize_memory_on_device": False,
}

_lock = threading.RLock()
_vdevice = None
_settings: dict | None = None


def configure(cfg: dict | None) -> None:
    """Install the `[hailo]` config section (call once at start-up, before the first backend is built)."""
    global _settings
    with _lock:
        _settings = {**DEFAULTS, **(cfg or {})}


def settings() -> dict:
    """The active `[hailo]` settings; falls back to config/default.toml if `configure()` was never called."""
    global _settings
    with _lock:
        if _settings is None:
            from .config import load_config

            _settings = {**DEFAULTS, **load_config().get("hailo", {})}
        return _settings


def hailort_version() -> str:
    """Installed HailoRT Python version. HEFs must be built for the same version: nothing is downloaded here."""
    import hailo_platform

    version = getattr(hailo_platform, "__version__", None)
    if version:
        return str(version)
    try:
        from importlib.metadata import version as dist_version

        return dist_version("hailort")
    except Exception:
        return "unknown"


def shared_vdevice():
    """The process-wide VDevice, created on first use (lazy, thread-safe singleton)."""
    global _vdevice
    with _lock:
        if _vdevice is None:
            from hailo_platform import VDevice

            params = VDevice.create_params()
            # group_id "SHARED" is what Hailo's own multi-model samples use and lets other processes
            # (e.g. hailo-apps) share the chip. The scheduler stays at its default, ROUND_ROBIN.
            params.group_id = "SHARED"
            print(f"[hailo] HailoRT {hailort_version()}: opening VDevice (group SHARED); "
                  "HEF files must be built for this version")
            _vdevice = VDevice(params)
            atexit.register(release_vdevice)
            if not settings()["release_on_exit"]:
                # VDevice.__del__ calls release() too: this extra reference stops it running at shutdown
                ctypes.pythonapi.Py_IncRef(ctypes.py_object(_vdevice))
        return _vdevice


def release_vdevice(force: bool = False) -> None:
    """Release the shared VDevice if `[hailo] release_on_exit` is true (or `force`).

    Off by default on purpose: users of HailoRT 5.3.2 on Windows report that VDevice.release() (or its
    destructor) over USB can raise LIBUSB_ERROR_IO and make the UGen300 vanish from the system until it is
    replugged (Classroom/hailo_vdevice.py in erp0917-stack/ugen300-demos, the demo code ASUS's official demo repo
    links to; not a Hailo statement, and unchecked on 5.4 / 5.5). Leaving the handle open until the process exits
    is the safer default; scripts/hailo_bringup.py --release-test checks it on the real host.
    Set release_on_exit = true on hosts where release is known to be clean.
    """
    global _vdevice
    with _lock:
        if _vdevice is None:
            return
        if not (force or settings()["release_on_exit"]):
            return  # keep the reference too: dropping it could run the same destructor
        device, _vdevice = _vdevice, None
        device.release()
