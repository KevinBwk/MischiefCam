"""Detector backends.

- "ultralytics": Stage I, YOLOv8m + Ultralytics ByteTrack on Apple MPS (both AGPL-3.0).
- "yolox": Stage II, YOLOX ONNX (Apache-2.0) from the Hailo Model Zoo (`yolox_l_leaky`, the same
  weights as its Hailo-10H HEF) on onnxruntime, with the vendored MIT ByteTrack in `core.bytetrack`.
  Only target classes (dogs) are tracked; context boxes (couch) come back untracked.
- "hailo": Stage II on the UGen300, the same `yolox_l_leaky` as a Hailo-10H HEF (`hailo_platform` is
  imported lazily, so this module still imports on a Mac). Same tracking as "yolox".
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .device import torch_gpu_lock
from .types import Detection


class DetectorBackend(Protocol):
    def detect(self, image_bgr: np.ndarray) -> list[Detection]: ...


class UltralyticsDetector:
    def __init__(
        self,
        model: str = "yolov8m.pt",
        device: str = "mps",
        target_classes: list[str] | None = None,
        min_score: float = 0.35,
        tracker: str = "bytetrack.yaml",
        context_classes: list[str] | None = None,
    ):
        from ultralytics import YOLO

        self.model = YOLO(model)
        self.device = device
        self.min_score = min_score
        self.tracker = tracker
        names = self.model.names  # {id: name}
        # context classes (e.g. couch) come back from the same pass so crops can zoom on dog-sofa contact
        wanted = set(target_classes or ["dog"]) | set(context_classes or [])
        unknown = wanted - set(names.values())
        if unknown:
            raise ValueError(f"Classes not in model: {sorted(unknown)}")
        self.class_ids = [i for i, n in names.items() if n in wanted]
        self.names = names

    def reset_tracks(self) -> None:
        """Forget tracker state (call between unrelated videos)."""
        self.model.predictor = None  # the tracker lives on the predictor; it is rebuilt on the next track() call

    def detect_once(self, image_bgr: np.ndarray) -> list[Detection]:
        """Detection without tracking (for offline sampling of single frames)."""
        with torch_gpu_lock:
            res = self.model.predict(image_bgr, classes=self.class_ids, conf=self.min_score, device=self.device,
                                     verbose=False)[0]
            boxes = res.boxes
            if boxes is None or len(boxes) == 0:
                return []
            xyxy, conf, cls = boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()
        return [Detection(bbox=tuple(float(v) for v in b), score=float(s), class_name=self.names[int(c)])
                for b, s, c in zip(xyxy, conf, cls)]

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        with torch_gpu_lock:
            results = self.model.track(
                image_bgr,
                persist=True,
                tracker=self.tracker,
                classes=self.class_ids,
                conf=self.min_score,
                device=self.device,
                verbose=False,
            )
            boxes = results[0].boxes
            if boxes is None or len(boxes) == 0:
                return []
            xyxy = boxes.xyxy.cpu().numpy()
            conf = boxes.conf.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(xyxy)
        return [
            Detection(
                bbox=tuple(float(v) for v in xyxy[i]),
                score=float(conf[i]),
                class_name=self.names[int(cls[i])],
                track_id=None if ids[i] is None else int(ids[i]),
            )
            for i in range(len(xyxy))
        ]


# COCO-80 class order used by YOLOX
COCO80 = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)


def letterbox(image_bgr: np.ndarray, size: int = 640, pad: int = 114) -> tuple[np.ndarray, float]:
    """Resize keeping aspect ratio and pad bottom/right (YOLOX / Hailo yolox preprocessing)."""
    import cv2

    h, w = image_bgr.shape[:2]
    r = min(size / h, size / w)
    out = np.full((size, size, 3), pad, dtype=np.uint8)
    nh, nw = int(round(h * r)), int(round(w * r))
    out[:nh, :nw] = cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r


def decode_yolox(raw: np.ndarray, size: int = 640, strides: tuple[int, ...] = (8, 16, 32)) -> np.ndarray:
    """Raw head output (A, 5 + C) in grid units -> boxes as (A, 5 + C) with x1, y1, x2, y2 in input pixels.

    Objectness and class scores in this export are already sigmoid-ed; only the box needs decoding:
    centre = (offset + grid cell) * stride, size = exp(log-size) * stride.
    """
    grids, mults = [], []
    for st in strides:
        n = size // st
        yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        grids.append(np.stack([xx, yy], -1).reshape(-1, 2))
        mults.append(np.full((n * n, 1), st))
    grid, mult = np.concatenate(grids).astype(np.float32), np.concatenate(mults).astype(np.float32)
    if len(grid) != len(raw):
        raise ValueError(f"expected {len(grid)} anchors for {size}px input, got {len(raw)}")
    out = raw.astype(np.float32).copy()
    cxcy = (raw[:, :2] + grid) * mult
    wh = np.exp(raw[:, 2:4]) * mult
    out[:, :2], out[:, 2:4] = cxcy - wh / 2, cxcy + wh / 2
    return out


def nms_per_class(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou: float) -> np.ndarray:
    """Indices kept by class-aware NMS (greedy, highest score first)."""
    keep = []
    for c in np.unique(classes):
        idx = np.where(classes == c)[0]
        idx = idx[np.argsort(-scores[idx])]
        while len(idx):
            i, rest = idx[0], idx[1:]
            keep.append(i)
            x1 = np.maximum(boxes[i, 0], boxes[rest, 0]); y1 = np.maximum(boxes[i, 1], boxes[rest, 1])
            x2 = np.minimum(boxes[i, 2], boxes[rest, 2]); y2 = np.minimum(boxes[i, 3], boxes[rest, 3])
            inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
            area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])  # noqa: E731
            idx = rest[inter / (area(boxes[i]) + area(boxes[rest]) - inter + 1e-9) <= iou]
    return np.array(sorted(keep, key=lambda k: -scores[k]), dtype=int)


class YoloxOnnxDetector:
    def __init__(
        self,
        model: str = "models/yolox_l_leaky/yolox_l_leaky.onnx",
        device: str = "cpu",
        target_classes: list[str] | None = None,
        min_score: float = 0.35,
        context_classes: list[str] | None = None,
        nms_iou: float = 0.65,
        tracker: dict | None = None,
    ):
        import onnxruntime as ort

        from .bytetrack import BYTETracker

        # name the providers explicitly: never fall through to AzureExecutionProvider (remote inference)
        providers = {"cpu": ["CPUExecutionProvider"],
                     "coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"]}[device]
        self.session = ort.InferenceSession(model, providers=providers)
        inp = self.session.get_inputs()[0]
        self.input_name, self.size = inp.name, int(inp.shape[-1])
        self.min_score, self.nms_iou = min_score, nms_iou
        self.targets = set(target_classes or ["dog"])
        wanted = self.targets | set(context_classes or [])
        unknown = wanted - set(COCO80)
        if unknown:
            raise ValueError(f"Classes not in model: {sorted(unknown)}")
        self.class_ids = np.array([i for i, n in enumerate(COCO80) if n in wanted])
        self.tracker_args = dict(tracker or {})
        self.tracker = BYTETracker(**self.tracker_args)

    def reset_tracks(self) -> None:
        """Forget tracker state (call between unrelated videos)."""
        self.tracker.reset()

    def _boxes(self, image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        img, r = letterbox(image_bgr, self.size)
        x = np.ascontiguousarray(img.transpose(2, 0, 1))[None].astype(np.float32)  # BGR, 0-255, no mean/std
        out = decode_yolox(self.session.run(None, {self.input_name: x})[0][0], self.size)
        cls_scores = out[:, 5:][:, self.class_ids] * out[:, 4:5]
        best = cls_scores.argmax(1)
        scores = cls_scores[np.arange(len(best)), best]
        ok = scores >= self.min_score
        boxes, scores, classes = out[ok, :4] / r, scores[ok], self.class_ids[best[ok]]
        h, w = image_bgr.shape[:2]
        boxes = np.clip(boxes, 0, [w, h, w, h])
        keep = nms_per_class(boxes, scores, classes, self.nms_iou)
        return boxes[keep], scores[keep], classes[keep]

    def detect_once(self, image_bgr: np.ndarray) -> list[Detection]:
        """Detection without tracking (for offline sampling of single frames)."""
        return untracked_detections(*self._boxes(image_bgr))

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        return track_targets(self.tracker, self.targets, *self._boxes(image_bgr))


def untracked_detections(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray) -> list[Detection]:
    return [Detection(bbox=tuple(float(v) for v in b), score=float(s), class_name=COCO80[int(c)])
            for b, s, c in zip(boxes, scores, classes)]


def track_targets(tracker, targets: set[str], boxes: np.ndarray, scores: np.ndarray,
                  classes: np.ndarray) -> list[Detection]:
    """Shared by the YOLOX backends: only target classes (dogs) go through ByteTrack and get a track_id;
    context boxes (couch) are returned untracked."""
    is_target = np.array([COCO80[int(c)] in targets for c in classes], dtype=bool)
    tracks = tracker.update(np.hstack([boxes[is_target], scores[is_target, None]]).reshape(-1, 5))
    dets = [Detection(bbox=tuple(float(v) for v in t.xyxy), score=float(t.score),
                      class_name=COCO80[int(classes[is_target][t.det_index])], track_id=int(t.track_id))
            for t in tracks]
    return dets + untracked_detections(boxes[~is_target], scores[~is_target], classes[~is_target])


HAILO_NMS_SIZE = 640  # network input side of yolox_l_leaky; the NMS boxes are normalised to it


def parse_hailo_nms(by_class, scale: float, image_shape: tuple, class_ids, min_score: float,
                    size: int = HAILO_NMS_SIZE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """HAILO_NMS_BY_CLASS output -> (boxes xyxy in original-image pixels, scores, class ids).

    `by_class` is a list with one (n, 5) array per class, columns [y_min, x_min, y_max, x_max, score]
    (y first!), coordinates normalised to the `size` x `size` letterboxed network input. HailoRT does not
    clip them, so they are clipped to 0-1 here; then x `size` -> letterbox pixels, / `scale` (the letterbox
    resize ratio; the image sits top-left so there is no pad offset) -> original pixels, clipped to the image.
    Only `class_ids` with score >= `min_score` are kept. HailoRT already ran NMS (iou 0.65, per class).
    """
    h, w = image_shape[:2]
    boxes, scores, classes = [], [], []
    for cid in class_ids:
        if cid >= len(by_class):
            continue
        dets = np.asarray(by_class[cid], dtype=np.float32).reshape(-1, 5)
        dets = dets[dets[:, 4] >= min_score]
        if not len(dets):
            continue
        norm = np.clip(dets[:, [1, 0, 3, 2]], 0.0, 1.0)  # -> x1, y1, x2, y2
        boxes.append(np.clip(norm * size / scale, 0, [w, h, w, h]))
        scores.append(dets[:, 4])
        classes.append(np.full(len(dets), cid, dtype=int))
    if not boxes:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int)
    return np.concatenate(boxes), np.concatenate(scores), np.concatenate(classes)


class HailoDetector:
    """yolox_l_leaky HEF (NMS inside the HEF, run by HailoRT on the host CPU) on the shared Hailo-10H VDevice."""

    def __init__(
        self,
        hef: str = "models/hailo/yolox_l_leaky.hef",
        target_classes: list[str] | None = None,
        min_score: float = 0.35,
        context_classes: list[str] | None = None,
        tracker: dict | None = None,
        timeout_ms: int = 10000,
    ):
        import threading

        from hailo_platform import FormatType  # lazy: only installed on the Hailo host

        from .bytetrack import BYTETracker
        from .hailo import shared_vdevice

        self.min_score, self.timeout_ms, self.size = min_score, timeout_ms, HAILO_NMS_SIZE
        self.targets = set(target_classes or ["dog"])
        wanted = self.targets | set(context_classes or [])
        unknown = wanted - set(COCO80)
        if unknown:
            raise ValueError(f"Classes not in model: {sorted(unknown)}")
        self.class_ids = [i for i, n in enumerate(COCO80) if n in wanted]
        self.tracker = BYTETracker(**dict(tracker or {}))

        infer_model = shared_vdevice().create_infer_model(str(hef))
        infer_model.set_batch_size(1)
        infer_model.input().set_format_type(FormatType.UINT8)
        infer_model.output().set_format_type(FormatType.FLOAT32)
        self._infer_model = infer_model  # keep alive: the configured model does not own it
        self._configured = infer_model.configure()
        self._lock = threading.Lock()  # one frame at a time through this model

    def reset_tracks(self) -> None:
        """Forget tracker state (call between unrelated videos)."""
        self.tracker.reset()

    def _boxes(self, image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import cv2

        img, r = letterbox(image_bgr, self.size)
        # Feed RGB, unlike the ONNX backend (BGR). The HEF was compiled with input_conversion(bgr_to_rgb):
        # that on-chip layer swaps R and B so the network sees the BGR it was trained on. Padding 114 is gray,
        # so converting after the letterbox is the same as before it.
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))  # uint8 640x640x3, 0-255, no mean/std
        with self._lock:
            bindings = self._configured.create_bindings()
            bindings.input().set_buffer(rgb)
            # TODO: run_async + wait_for_async_ready would overlap host pre/post-processing with the chip.
            self._configured.run([bindings], self.timeout_ms)
            by_class = bindings.output().get_buffer()  # list[80] of (n, 5)
        return parse_hailo_nms(by_class, r, image_bgr.shape, self.class_ids, self.min_score, self.size)

    def detect_once(self, image_bgr: np.ndarray) -> list[Detection]:
        """Detection without tracking (for offline sampling of single frames)."""
        return untracked_detections(*self._boxes(image_bgr))

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        return track_targets(self.tracker, self.targets, *self._boxes(image_bgr))


def make_detector(cfg: dict, classes: list[str] | None = None) -> DetectorBackend:
    """Build the backend named by `[detector] backend`. `classes` overrides target + context classes."""
    from .config import resolve

    targets = classes if classes is not None else cfg["target_classes"]
    context = [] if classes is not None else cfg.get("context_classes", [])
    backend = cfg.get("backend", "yolox")
    if backend == "ultralytics":
        try:
            import ultralytics  # noqa: F401
        except ImportError as exc:
            raise ImportError('detector.backend = "ultralytics" needs the optional Stage I extra '
                              "(AGPL-3.0): uv sync --extra stage1") from exc
        return UltralyticsDetector(str(resolve(cfg["model"])), cfg["device"], targets, cfg["min_score"],
                                   cfg["tracker"], context)
    if backend == "yolox":
        y = cfg["yolox"]
        return YoloxOnnxDetector(str(resolve(y["model"])), y["device"], targets, cfg["min_score"], context,
                                 y["nms_iou"], y.get("tracker"))
    if backend == "hailo":
        h = cfg["hailo"]
        return HailoDetector(str(resolve(h["hef"])), targets, cfg["min_score"], context, h.get("tracker"))
    raise ValueError(f"unknown detector backend {backend!r} (expected 'ultralytics', 'yolox' or 'hailo')")
