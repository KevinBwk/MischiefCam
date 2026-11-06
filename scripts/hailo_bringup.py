"""UGen300 bring-up: answer the open device questions of docs/STAGE2_PORT.md in one run.

Every check runs even if an earlier unrelated one fails, and the report says what to change. The default
judge needs the detector and the VLM; CLIP is optional, so it loads last and cannot sink the other two.

    uv run python scripts/hailo_bringup.py --image dog_on_sofa.jpg
    uv run python scripts/hailo_bringup.py --image dog_on_sofa.jpg --release-test

Pass a real photo with a dog and a sofa: without one the detector boxes cannot be compared with the ONNX
model, and the VLM only sees a grey frame. --release-test is off by default because VDevice.release() may
drop the UGen300 until it is replugged; run it last.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from core import hailo
from core.config import load_config, resolve
from core.crop import letterbox
from core.detector import HAILO_NMS_SIZE, COCO80, HailoDetector, YoloxOnnxDetector, make_detector
from core.detector import letterbox as detector_letterbox
from core.probe import ONNX_CLIP_PATH, HailoCLIPEmbedder, OnnxCLIPEmbedder
from core.types import VLMRequest
from core.vlm import HailoVLMBackend, build_prompt

SCAN_CODE = "from hailo_platform import Device; print(len(Device.scan()))"
MIN_IOU = 0.5  # a Hailo box this close to the ONNX box counts as the same box


class Skip(Exception):
    """The check cannot run here: not a failure of the device."""


@dataclass
class Step:
    name: str
    status: str  # PASS | FAIL | SKIP
    detail: dict = field(default_factory=dict)
    note: str = ""


def iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def compare_boxes(reference: list, boxes: list) -> dict:
    """For each reference detection, the best IoU among same-class `boxes`. One low value means the box
    layout, the coordinate order or the colour channels differ from the ONNX model."""
    best = [max((iou(r.bbox, b.bbox) for b in boxes if b.class_name == r.class_name), default=0.0) for r in reference]
    return {"reference": len(reference), "hailo": len(boxes), "best_iou": [round(v, 3) for v in best],
            "matched": sum(v >= MIN_IOU for v in best)}


def percentiles(ms: list[float]) -> dict:
    return {"n": len(ms), "p50_ms": round(float(np.percentile(ms, 50)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1)}


class Bringup:
    def __init__(self, cfg: dict, image: np.ndarray | None, release_test: bool = False, concurrent_s: float = 20.0):
        self.cfg, self.release_test, self.concurrent_s = cfg, release_test, concurrent_s
        self.frame = image if image is not None else np.full((720, 1280, 3), 127, np.uint8)
        self.real_image = image is not None
        self.steps: list[Step] = []
        self.detector = self.vlm = self.clip = None
        self.hefs = {"detector": resolve(cfg["detector"]["hailo"]["hef"]), "vlm": resolve(cfg["vlm"]["hailo_hef"]),
                     "clip": resolve(cfg["vlm"]["hailo_clip_hef"])}

    def passed(self, name: str) -> bool:
        return any(s.name == name and s.status == "PASS" for s in self.steps)

    def step(self, name: str, fn, needs: tuple = ()) -> None:
        missing = [n for n in needs if not self.passed(n)]
        if missing:
            result = Step(name, "SKIP", note=f"needs {', '.join(missing)}")
        else:
            try:
                result = Step(name, "PASS", fn() or {})
            except Skip as e:
                result = Step(name, "SKIP", note=str(e))
            except Exception as e:  # noqa: BLE001 - the report is the point: keep going and record it
                result = Step(name, "FAIL", note=f"{type(e).__name__}: {e}")
        self.steps.append(result)
        print(f"[{result.status}] {name}" + (f": {result.note}" if result.note else ""))
        for key, value in result.detail.items():
            print(f"       {key}: {value}")

    # ------------------------------------------------------------------ host and files
    def host(self) -> dict:
        return {"hailort": hailo.hailort_version(), "os": platform.platform(), "python": platform.python_version()}

    def scan(self) -> dict:
        from hailo_platform import Device

        ids = [str(d) for d in Device.scan()]
        if not ids:
            raise RuntimeError("no Hailo device found: check the USB connection and the HailoRT install")
        return {"devices": ids, "firmware": self.firmware()}

    def firmware(self) -> str:
        """Via the CLI, before any VDevice: a second Device on a held USB device could trip the release bug in core.hailo."""
        try:
            out = subprocess.run(["hailortcli", "fw-control", "identify"], capture_output=True, text=True, timeout=30)
            return " ".join(out.stdout.split()) or out.stderr.strip()
        except (OSError, subprocess.TimeoutExpired) as e:
            return f"unavailable ({type(e).__name__}: {e})"

    def hef_info(self, key: str) -> dict:
        path = self.hefs[key]
        if not path.exists():
            raise FileNotFoundError(f"{path}: download the HEF built for the installed HailoRT version")
        info: dict = {"bytes": path.stat().st_size}
        try:
            from hailo_platform import HEF

            hef = HEF(str(path))
            info["inputs"] = [f"{v.name} {tuple(v.shape)}" for v in hef.get_input_vstream_infos()]
            info["outputs"] = [f"{v.name} {tuple(v.shape)}" for v in hef.get_output_vstream_infos()]
        except Exception as e:  # noqa: BLE001 - GenAI HEFs may not open this way; the load step decides
            info["inputs"] = f"not readable as a plain HEF ({type(e).__name__}: {e})"
        return info

    def vdevice(self) -> dict:
        hailo.shared_vdevice()
        return {}

    # ------------------------------------------------------------------ detector
    def load_detector(self) -> dict:
        t0 = time.perf_counter()
        self.detector = make_detector(self.cfg["detector"])
        if not isinstance(self.detector, HailoDetector):
            raise RuntimeError("[detector] backend is not 'hailo': pass --config config/ugen300.toml")
        return {"load_s": round(time.perf_counter() - t0, 1)}

    def detector_layout(self) -> dict:
        """The list[80] of (n, 5) arrays that parse_hailo_nms assumes."""
        img = detector_letterbox(self.frame, HAILO_NMS_SIZE)[0]
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        raw = self.detector._infer(rgb)
        if not isinstance(raw, (list, tuple)) or len(raw) != len(COCO80):
            raise ValueError(f"expected a list of {len(COCO80)} classes, got {type(raw).__name__} "
                             f"of length {getattr(raw, '__len__', lambda: '?')()}")
        shapes = {tuple(np.asarray(c).shape) for c in raw if len(c)}
        if any(s[-1] != 5 for s in shapes):
            raise ValueError(f"expected (n, 5) per class, got {sorted(shapes)}")
        rows = np.concatenate([np.asarray(c).reshape(-1, 5) for c in raw if len(c)] or [np.zeros((0, 5))])
        if len(rows) and (rows[:, :4].min() < -0.1 or rows[:, :4].max() > 1.1):
            raise ValueError("boxes are not normalised to 0-1")
        return {"classes": len(raw), "boxes": len(rows)}

    def detector_vs_onnx(self) -> dict:
        if not self.real_image:
            raise Skip("no --image")
        y = self.cfg["detector"]["yolox"]
        model = resolve(y["model"])
        if not model.exists():
            raise Skip(f"{model} not found")
        d = self.cfg["detector"]
        classes = [*d["target_classes"], *d.get("context_classes", [])]
        onnx = YoloxOnnxDetector(str(model), "cpu", classes, d["min_score"], [], y["nms_iou"], y.get("tracker"))
        result = compare_boxes(onnx.detect_once(self.frame), self.detector.detect_once(self.frame))
        if not result["reference"]:
            raise Skip("the ONNX model finds no dog or couch in this image: use another one")
        if result["matched"] < result["reference"]:
            raise ValueError(f"Hailo boxes differ from ONNX: {result} (check coordinate order and colour channels)")
        return result

    def detector_speed(self) -> dict:
        self.detector.detect_once(self.frame)
        ms = []
        for _ in range(50):
            t0 = time.perf_counter()
            self.detector.detect_once(self.frame)
            ms.append((time.perf_counter() - t0) * 1000)
        return percentiles(ms)

    # ------------------------------------------------------------------ VLM
    def request(self) -> VLMRequest:
        return self.request_for(letterbox(self.frame, 336))

    def request_for(self, image) -> VLMRequest:
        v = self.cfg["vlm"]
        return VLMRequest(images=(image,), prompt=build_prompt("sofa", style=v.get("prompt_style", "json")),
                          max_new_tokens=v["max_new_tokens"])

    def load_vlm(self) -> dict:
        h = hailo.settings()
        t0 = time.perf_counter()
        self.vlm = HailoVLMBackend(str(self.hefs["vlm"]), h["optimize_memory_on_device"],
                                   prompt_style=self.cfg["vlm"].get("prompt_style", "json"))
        load_s = round(time.perf_counter() - t0, 1)
        if self.vlm._frame_hw != (336, 336):
            raise ValueError(f"input_frame_shape is {self.vlm._frame_hw}, not (336, 336): update [vlm] input_size")
        return {"load_s": load_s, "input_frame_shape": self.vlm._frame_hw}

    def vlm_verdicts(self) -> dict:
        request = self.request()
        results = [self.vlm.infer(request) for _ in range(3)]  # repeats must agree: greedy and context cleared
        if len({r.raw_text for r in results}) > 1:
            raise ValueError(f"same input gave different replies: {[r.raw_text for r in results]}")
        return {**percentiles([r.elapsed_ms for r in results]), "decision": results[0].decision,
                "raw": results[0].raw_text[:200]}

    def vlm_blank_frames(self) -> dict:
        """A verdict that does not depend on the image looks fine on a real photo: a frame with no dog must not alert."""
        noise = np.random.default_rng(0).integers(60, 200, (336, 336, 3), dtype=np.uint8)
        frames = {"black": Image.new("RGB", (336, 336)), "noise": Image.fromarray(noise)}
        decisions = {name: self.vlm.infer(self.request_for(image)).decision for name, image in frames.items()}
        if "suspect" in decisions.values():
            raise ValueError(f"suspect on a frame with no dog: the prompt ignores the image ({decisions})")
        return decisions

    def detector_during_vlm(self) -> dict:
        """The real load: 5 FPS detection while the VLM answers. The scheduler shares one chip between them."""
        stop = threading.Event()
        ms: list[float] = []
        errors: list[str] = []

        def detect() -> None:
            while not stop.is_set():
                t0 = time.perf_counter()
                try:
                    self.detector.detect_once(self.frame)
                except Exception as e:  # noqa: BLE001
                    errors.append(f"{type(e).__name__}: {e}")
                    return
                ms.append((time.perf_counter() - t0) * 1000)
                stop.wait(max(0.0, 0.2 - ms[-1] / 1000))

        thread = threading.Thread(target=detect, daemon=True)
        thread.start()
        request, verdict_ms, end = self.request(), [], time.monotonic() + self.concurrent_s
        try:
            while time.monotonic() < end:
                verdict_ms.append(self.vlm.infer(request).elapsed_ms)
        finally:
            stop.set()
            thread.join(30)
        if errors:
            raise RuntimeError(errors[0])
        return {"detector": percentiles(ms), "vlm": percentiles(verdict_ms)}

    # ------------------------------------------------------------------ CLIP (optional)
    def load_clip(self) -> dict:
        t0 = time.perf_counter()
        self.clip = HailoCLIPEmbedder(str(self.hefs["clip"]))
        return {"load_s": round(time.perf_counter() - t0, 1)}

    def clip_embedding(self) -> dict:
        image = Image.fromarray(cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB))
        embedding = self.clip.embed([image])
        if embedding.shape != (1, HailoCLIPEmbedder.DIM):
            raise ValueError(f"embedding shape {embedding.shape}, expected (1, {HailoCLIPEmbedder.DIM})")
        info: dict = {"shape": embedding.shape}
        onnx = resolve(ONNX_CLIP_PATH)
        if onnx.exists():
            info["cosine_vs_onnx"] = round(float(embedding[0] @ OnnxCLIPEmbedder(onnx).embed([image])[0]), 4)
        return info

    # ------------------------------------------------------------------ release (opt-in, destructive)
    def release(self) -> dict:
        if not self.release_test:
            raise Skip("pass --release-test to try it (it may drop the device until replugged)")
        if self.vlm is not None:
            self.vlm.close()
        hailo.release_vdevice(force=True)
        time.sleep(2.0)
        out = subprocess.run([sys.executable, "-c", SCAN_CODE], capture_output=True, text=True, timeout=60)
        if out.returncode or out.stdout.strip() in ("", "0"):
            raise RuntimeError("the device is gone after release: keep [hailo] release_on_exit = false and replug it")
        return {"devices_after_release": out.stdout.strip(), "advice": "release_on_exit = true is safe on this host"}

    # ------------------------------------------------------------------
    def run(self) -> list[Step]:
        self.step("host", self.host)
        self.step("device found", self.scan, ("host",))
        for key in self.hefs:
            self.step(f"{key} HEF", lambda k=key: self.hef_info(k), ("host",))
        self.step("vdevice", self.vdevice, ("device found",))
        self.step("detector load", self.load_detector, ("vdevice", "detector HEF"))
        self.step("detector output layout", self.detector_layout, ("detector load",))
        self.step("detector vs ONNX", self.detector_vs_onnx, ("detector load",))
        self.step("detector speed", self.detector_speed, ("detector load",))
        self.step("VLM load beside detector", self.load_vlm, ("vdevice", "vlm HEF"))
        self.step("VLM verdicts", self.vlm_verdicts, ("VLM load beside detector",))
        self.step("VLM on blank frames", self.vlm_blank_frames, ("VLM load beside detector",))
        self.step("detector during VLM", self.detector_during_vlm, ("detector load", "VLM load beside detector"))
        self.step("CLIP load beside both", self.load_clip, ("vdevice", "clip HEF"))
        self.step("CLIP embedding", self.clip_embedding, ("CLIP load beside both",))
        self.step("release", self.release, ("vdevice",))
        return self.steps

    def advice(self) -> list[str]:
        out = []
        vlm_load = next((s for s in self.steps if s.name == "VLM load beside detector"), None)
        if vlm_load and vlm_load.status == "FAIL" and "ValueError" not in vlm_load.note \
                and self.passed("vlm HEF") and self.passed("detector load"):
            out.append("The VLM may not fit beside the detector: try [hailo] vlm_on_demand = true "
                       "or optimize_memory_on_device = true.")
        if not self.passed("CLIP load beside both") and self.passed("clip HEF") and self.passed("VLM load beside detector"):
            out.append("CLIP does not fit beside both: the default VLM-only judge is unaffected; "
                       "backend = \"either\" needs vlm_on_demand = true.")
        return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Check the UGen300, HailoRT and the HEFs before running the pipeline.")
    ap.add_argument("--image", help="Photo with a dog and a sofa (default: a grey frame, which proves much less)")
    ap.add_argument("--config", default="config/ugen300.toml", help="TOML override")
    ap.add_argument("--release-test", action="store_true", help="Also try VDevice.release(); may drop the device")
    ap.add_argument("--concurrent-s", type=float, default=20.0, help="Seconds of detector + VLM load")
    ap.add_argument("--report", help="Report path (default: outputs/bringup_<time>.json)")
    args = ap.parse_args()

    image = cv2.imread(args.image) if args.image else None
    if args.image and image is None:
        ap.error(f"cannot read {args.image}")
    cfg = load_config(args.config)
    hailo.configure(cfg.get("hailo"))
    runner = Bringup(cfg, image, args.release_test, args.concurrent_s)
    steps = runner.run()
    advice = runner.advice()
    for line in advice:
        print(f"[advice] {line}")

    report = Path(args.report) if args.report else resolve("outputs") / f"bringup_{datetime.now():%Y%m%d_%H%M%S}.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"steps": [asdict(s) for s in steps], "advice": advice}, indent=2, default=str), encoding="utf-8")
    counts = {status: sum(s.status == status for s in steps) for status in ("PASS", "FAIL", "SKIP")}
    print(f"{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped. Report: {report}")
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
