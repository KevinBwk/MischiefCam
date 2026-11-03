# Third-party notices

MischiefCam's own code is licensed under the [Apache License 2.0](LICENSE). This file lists the
third-party code, models and packages it uses, with their licenses. Last reviewed 2026-11-03.

## Code included in this repository

| Component | Where | License | Notes |
|---|---|---|---|
| ByteTrack (ifzhang/ByteTrack) | `src/core/bytetrack/` (except `kalman_filter.py`) | MIT, © 2021 Yifu Zhang | Full text in [`src/core/bytetrack/LICENSE`](src/core/bytetrack/LICENSE); changes listed at the top of each file |
| Kalman filter | `src/core/bytetrack/kalman_filter.py` | Apache-2.0 (this project) | Written independently from the published constant-velocity model (Wojke et al., 2017). ByteTrack's own copy comes from DeepSORT (GPL-3.0) and is **not** included |

## Models (downloaded at setup, not stored in the repository)

| Model | Used for | License | Source |
|---|---|---|---|
| YOLOX-L, leaky-ReLU variant (`yolox_l_leaky`) | Dog and sofa detection (`detector.backend = "yolox"`) | Apache-2.0 | Hailo Model Zoo (MIT) pretrained ONNX of its Hailo-10H HEF; YOLOX code by Megvii, Apache-2.0. Hailo lists the model as Apache-2.0; no separate weights license is published |
| CLIP ViT-B/16 image encoder (`clip_vit_b_16`) | Image embeddings for the optional chewing classifier (not loaded by default) | MIT (openai/CLIP) | Hailo Model Zoo (MIT) pretrained ONNX of its Hailo-10H HEF; same weights as `openai/clip-vit-base-patch16`, whose Hugging Face card has no license field |
| Qwen2-VL-2B-Instruct (`mlx-community/Qwen2-VL-2B-Instruct-4bit` on Mac, Hailo GenAI HEF on the UGen300) | Default judge and visual assessment | Apache-2.0 | Qwen / Alibaba; MLX 4-bit conversion by mlx-community |

The detector was trained on COCO 2017; the license terms of that dataset were not reviewed.

## Python packages (default install)

Direct dependencies, from `pyproject.toml` / `uv.lock`:

| Package | License |
|---|---|
| numpy | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 (bundled libgfortran / libgcc: GPL-3.0 with the GCC Runtime Library Exception) |
| scipy | BSD-3-Clause (bundled libgfortran / libgcc: GPL-3.0 with the GCC Runtime Library Exception) |
| opencv-python | Apache-2.0, **see the FFmpeg note below** |
| pillow | MIT-CMU (bundled FreeType under the FreeType License) |
| lap | BSD-2-Clause |
| onnxruntime 1.28.0 | MIT (no telemetry on macOS or Linux in this release) |
| mlx-vlm (macOS only) | MIT (pulls transformers, Apache-2.0) |

Optional extra `hf` (Hugging Face CLIP / SigLIP experiments): torch (BSD-3-Clause with bundled
Apache-2.0, BSD-2-Clause, BSL-1.0 and MIT parts) and transformers (Apache-2.0).

No dependency in the default install is AGPL, SSPL or non-commercial. A full per-package table was
produced during the review and is available on request.

## Known licensing caveats

- **FFmpeg inside opencv-python.** The PyPI `opencv-python` wheels bundle FFmpeg built with
  `--enable-gpl --enable-version3` and linked to x264 / x265 (GPL), although the wheel's own
  third-party notice describes FFmpeg as LGPL-2.1. MischiefCam uses OpenCV to read video files and
  cameras. The repository ships source code only and does not redistribute these binaries.
- **Ultralytics (Stage I only).** The Stage I detector (YOLOv8 code and weights) is AGPL-3.0. It is
  not a dependency of this project; a wrapper for it is kept in `archive/stage1/` to reproduce Stage I
  results and needs Ultralytics installed separately. It is not part of the product.
- **NVIDIA wheels.** torch is not in the default install. With the optional `hf` extra on Linux,
  torch installs NVIDIA CUDA libraries under NVIDIA's license; a CPU-only torch build avoids them.
