"""Detector backends.

- "ultralytics": Stage I, YOLOv8m + Ultralytics ByteTrack on Apple MPS (both AGPL-3.0).
- "yolox": Stage II, YOLOX ONNX (Apache-2.0) from the Hailo Model Zoo (`yolox_l_leaky`, the same
  weights as its Hailo-10H HEF) on onnxruntime, with the vendored MIT ByteTrack in `core.bytetrack`.
  Only target classes (dogs) are tracked; context boxes (couch) come back untracked.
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
        boxes, scores, classes = self._boxes(image_bgr)
        return [Detection(bbox=tuple(float(v) for v in b), score=float(s), class_name=COCO80[int(c)])
                for b, s, c in zip(boxes, scores, classes)]

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        boxes, scores, classes = self._boxes(image_bgr)
        is_target = np.array([COCO80[int(c)] in self.targets for c in classes], dtype=bool)
        tracks = self.tracker.update(np.hstack([boxes[is_target], scores[is_target, None]]).reshape(-1, 5))
        dets = [Detection(bbox=tuple(float(v) for v in t.xyxy), score=float(t.score),
                          class_name=COCO80[int(classes[is_target][t.det_index])], track_id=int(t.track_id))
                for t in tracks]
        dets += [Detection(bbox=tuple(float(v) for v in b), score=float(s), class_name=COCO80[int(c)])
                 for b, s, c in zip(boxes[~is_target], scores[~is_target], classes[~is_target])]
        return dets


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
    raise ValueError(f"unknown detector backend {backend!r} (expected 'ultralytics' or 'yolox')")
