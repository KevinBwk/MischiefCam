# Stage II: porting to the ASUS UGen300 (Hailo-10H)

The Stage I prototype ran on a Mac (Apple M4 Pro, 24 GB). The UGen300 is a USB accelerator
(Hailo-10H, 8 GB LPDDR4, 40 TOPS INT4 / 20 TOPS INT8) that plugs into a host. ASUS lists Windows,
Linux and Android hosts, not macOS ([spec](https://www.asus.com/motherboards-components/ai-accelerator/ugen/ugen300-usb-8g/techspec/)),
so Stage II runs on a Windows or Linux host. Bring-up starts on Windows 11: the ASUS driver package ships
HailoRT 5.3.2 with the USB driver, and its `hailort` wheels cover Python 3.10 to 3.13. Vendor facts below
were checked 2026-10-24 to 2026-11-06; our own on-device numbers do not exist yet.

## What moves where

The Hailo backends are unit-tested with a mocked `hailo_platform`, and their API use was checked against
the real HailoRT 5.3.2 package and the v5.3.0 HEFs (no device needed: see Plan, step 1). They have **not run
on the device yet**.

| Component | On the Mac (development) | On the UGen300 | Config |
|---|---|---|---|
| Detector (dog + couch, COCO-80) | YOLOX-L leaky, Hailo Model Zoo ONNX, onnxruntime (CoreML or CPU) | the same `yolox_l_leaky` as a Hailo-10H HEF (`HailoDetector`) | `detector.backend = "yolox"` / `"hailo"` |
| Tracker | ByteTrack, vendored in `src/core/bytetrack/` (MIT; Kalman filter written independently) | the same, on the host CPU | `[detector.*] tracker` |
| VLM judge (verdict + visual assessment) | Qwen2-VL-2B-Instruct, MLX 4-bit (`MLXVLMBackend`) | Hailo GenAI `Qwen2-VL-2B-Instruct` HEF, A8W4, 336×336 (`HailoVLMBackend`, `hailo_platform.genai`) | `vlm.backend = "mlx"` / `"hailo"` |
| Optional classifier (`probe`, `either`) | CLIP ViT-B/16 image encoder, Hailo Model Zoo ONNX on onnxruntime (`OnnxCLIPEmbedder`, HEF preprocessing) + logistic head | `clip_vit_b_16` image-encoder HEF (`HailoCLIPEmbedder`) + the same head | `vlm.backend = "probe"` / `"either"`, `vlm.runtime` |
| Zones, crops, state machine, events | host CPU | host CPU, unchanged | – |

Detector, VLM and CLIP use the same weights on both sides, so Mac results carry over except for
quantisation effects. All Hailo backends share one `VDevice` (`src/core/hailo.py`) so the
models are scheduled on one NPU; `[hailo] vlm_on_demand` loads the VLM only when it is asked
and releases it after `idle_unload_s`, in case three models do not fit in device memory.

The default judge is the VLM alone. The Stage I classifier was trained on synthetic clips that
may not be used in Stage II (see Training data); it is kept in [`archive/stage1/`](../archive/stage1/)
and is not loaded by default. A new classifier would be trained with `mcam-train` on Stage II
data and, on the UGen300, on HEF embeddings (CLIP top-1 drops 68.6% → 64.6% on CIFAR-100 on
hardware, so Mac thresholds would not transfer).

## Expected timing (vendor single-model figures, not measured together)

| Stage | Mac (measured, 2026-11-03) | Hailo-10H (vendor figure) | Implication |
|---|---|---|---|
| Detector per frame | YOLOX-L on CoreML, P50 ≈ 26–29 ms | yolox_l_leaky 44.9 FPS ≈ 22 ms (batch 1) | fine at 5–10 FPS |
| VLM verdict (~20–30 tokens) | P50 ≈ 375 ms (four real clips) | 1.02 s first token + 7.04 tokens/s ≈ 4–5 s | alerts arrive seconds later than on the Mac |
| VLM visual assessment (~60–80 tokens) | – | ≈ 10–12 s | the card updates later; the alert itself is not delayed |
| Classifier per review (optional) | ≈ 20 ms (Stage I) | clip_vit_b_16 51.5 FPS ≈ 19 ms | fine |

Qwen2-VL alone is 2.18 GB of the 8 GB. Whether detector, VLM (and CLIP) stay resident together
is **unverified**.

## Plan

1. **Bring-up** (Windows host + UGen300): install HailoRT 5.3.2 from the
   [ASUS driver page](https://www.asus.com/motherboards-components/ai-accelerator/ugen/ugen300-usb-8g/helpdesk_download?model2Name=UGen300-USB-8G)
   with the CLI, runtime, Python package and USB driver, then update the firmware with **Hailo USB FW Update**
   and reboot ([ASUS guide](https://github.com/Asus-UGen-Series/UGen300-Demo-Package-Windows-User-Guide)). The Linux
   `UGen300_USB_FW_Upgrade` package does not apply on Windows. Use HEFs from the matching v5.3.0 paths in
   `models/hailo/`; the code never downloads them.
2. **Verify the backends on the device** with `scripts/hailo_bringup.py`: HEF input / output names, the detector's NMS output
   layout, the CLIP output size (512), the VLM `input_frame_shape`, memory with all models loaded,
   and whether `VDevice.release()` is safe on the host (`[hailo] release_on_exit`).
3. **Collect real, consented footage** (see Training data); label it blind with `mcam-label`.
4. **Tune and evaluate** on that footage: detector thresholds (YOLOX scores some dogs lower than
   YOLOv8 did, e.g. a curled white dog on a blanket), zone settings, VLM prompt. Then run a frozen,
   new held-out set once (the Stage I test set is not reused).
5. **Measure on device** with `scripts/batch_run.py` and `scripts/latency_report.py`: per-stage
   P50 / P95, chewing-to-alert delay, precision and recall with Wilson intervals, false alerts per hour,
   all per scene, on real footage.

## Licensing and training data

- **Models and code.** Everything in the default install and every model it loads has a
  permissive license; see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md), which also lists
  the remaining caveats (the GPL FFmpeg build inside the `opencv-python` wheel, NVIDIA wheels
  pulled by `torch` on Linux).
- **Detector choice.** Stage I used Ultralytics YOLOv8m and its ByteTrack (AGPL-3.0, not
  licensable to the organisers for commercial use); that code is now only in `archive/stage1/`.
  `yolox_l_leaky` (YOLOX, Apache-2.0) replaced it because Hailo publishes both the ONNX and the
  HEF of the same weights. `damoyolo_tinynasL35_M` (DAMO-YOLO, Apache-2.0 code) was the other
  candidate: faster on Hailo-10H, but its weights have no stated license, the official download
  links returned 404 on 2026-11-03, and the Hailo model's origin is unclear.
- **Training data.** Stage I clips were generated with Google Flow (Veo). Google's Terms of
  Service do not allow using AI-generated content from its services to develop machine-learning
  models, so none of those clips, labels or the classifier trained on them is used in Stage II.
  Stage II trains and calibrates on real footage recorded with the owners' consent (or on data
  whose license permits training) and reports results on that footage.
