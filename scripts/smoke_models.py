"""Smoke test: load the configured detector and Qwen2-VL-2B (MLX), run each once, print timings.

Without --image a plain grey frame is used: this proves the stack loads and runs, not that
dog behaviour is recognised. Pass one of your own frames to see detections.

    source scripts/env.sh && uv run python scripts/smoke_models.py [--image path.jpg] [--config file.toml]
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from core.config import load_config
from core.detector import make_detector


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="Image to test (default: a plain grey 1280x720 frame)")
    ap.add_argument("--config", help="TOML override (e.g. another [detector] backend)")
    ap.add_argument("--skip-vlm", action="store_true")
    args = ap.parse_args()

    frame = cv2.imread(args.image) if args.image else np.full((720, 1280, 3), 127, np.uint8)
    assert frame is not None, f"cannot read {args.image}"
    print(f"image: {args.image or 'grey frame'} {frame.shape}")

    cfg = load_config(args.config)["detector"]
    t0 = time.perf_counter()
    detector = make_detector(cfg)
    print(f"detector load ({cfg['backend']}): {time.perf_counter() - t0:.1f} s")
    detector.detect_once(frame)  # warm-up
    t0 = time.perf_counter()
    dets = detector.detect_once(frame)
    ms = (time.perf_counter() - t0) * 1000
    print(f"detector: {ms:.1f} ms, {len(dets)} boxes: {sorted({d.class_name for d in dets})}")

    if args.skip_vlm:
        return 0

    from PIL import Image

    from core.crop import letterbox
    from core.types import VLMRequest
    from core.vlm import MLXVLMBackend

    t0 = time.perf_counter()
    backend = MLXVLMBackend("mlx-community/Qwen2-VL-2B-Instruct-4bit")
    print(f"VLM load: {time.perf_counter() - t0:.1f} s")
    img: Image.Image = letterbox(frame, 336)
    prompt = (
        "Describe this image for a home camera log. Reply with JSON only: "
        '{"decision": "normal" | "suspect" | "insufficient", "reason": "<at most 12 words>"} '
        "where suspect means a dog is chewing furniture."
    )
    for i in range(2):
        r = backend.infer(VLMRequest(images=(img,), prompt=prompt, max_new_tokens=48))
        print(f"VLM run {i + 1}: {r.elapsed_ms:.0f} ms -> decision={r.decision!r} reason={r.reason!r}")
        print(f"   raw: {r.raw_text.strip()[:200]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
