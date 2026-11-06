# Stage II: porting to the ASUS UGen300 (Hailo-10H)

The Stage I prototype ran on a Mac (Apple M4 Pro, 24 GB). The UGen300 is a USB accelerator
(Hailo-10H, 8 GB LPDDR4, 40 TOPS INT4 / 20 TOPS INT8) that plugs into a host. ASUS lists Windows,
Linux and Android hosts, not macOS ([spec](https://www.asus.com/motherboards-components/ai-accelerator/ugen/ugen300-usb-8g/techspec/)),
so Stage II runs on a Windows or Linux host. Bring-up starts on Windows 11: the ASUS driver package ships
HailoRT 5.3.2 with the USB driver, and its `hailort` wheels cover Python 3.10 to 3.13. Vendor facts below
were checked 2026-10-24 to 2026-11-06. On-device numbers below are from a first run on 2026-11-06.

## What moves where

The Hailo backends run on a real UGen300 (HailoRT and firmware 5.3.2, v5.3.0 HEFs): `scripts/hailo_bringup.py`
passes all checks and `mcam` completes a clip with detection, VLM review and an alert. No accuracy has been
measured on the device yet.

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

## Timing

| Stage | Mac (2026-11-03) | Hailo-10H vendor figure | UGen300 measured (2026-11-06) |
|---|---|---|---|
| Detector per frame | YOLOX-L on CoreML, P50 ≈ 26–29 ms | 44.9 FPS ≈ 22 ms | P50 57 ms, P95 59 ms |
| VLM verdict | P50 ≈ 375 ms | 1.02 s first token + 7.04 tokens/s | about 2.3 s + 0.25 s per token (4 tokens/s): 2.4 s for yes / no, 11.3 s for a full JSON reply |
| Classifier per review (optional) | ≈ 20 ms (Stage I) | 51.5 FPS ≈ 19 ms | not measured |

Measured on a laptop USB-C port that advertises 0.9 A; HailoRT warns that the module may then run in
reduced-performance mode, so these may improve on a 3 A port.

- **Memory:** detector, VLM and CLIP all load together in the 8 GB.
- **The VLM blocks the chip.** A detector frame waits for the whole VLM reply, and raising its scheduler priority
  to 31 changes nothing. Detection pauses for each review, so
  `config/ugen300.toml` keeps replies short and the backends wait up to 30 s per frame.
- **`VDevice.release()`** was safe here: the device came back after a forced release and a new process could
  open it (one run, HailoRT 5.3.2 on Windows). `release_on_exit` stays false by default.

## The quantised VLM needs a yes / no prompt

On the Hailo A8W4 weights the JSON prompt returns its first option whatever the image shows: `suspect` on 5 of 6
test photos, on a room with no dog, and on black and noise images, and `normal` on all six when the options were
reversed. Frames reach the model correctly (its open descriptions are accurate). `config/ugen300.toml` therefore uses
`prompt_style = "yes_no"` ("Is a dog biting a sofa in this image? Answer yes or no."); `scripts/hailo_bringup.py` fails
if a black or noise frame gives `suspect`. Mac and GPU backends keep the JSON prompt.

Measured 2026-11-06 with 3 tokens: 2.4 s per verdict, 2.5 s detector gap. No on the five dog photos and on blank
frames; on six generated frames one yes and five no, and two of those no answers were chewing frames. This is a
check on a handful of frames, not an accuracy result.

**Verdicts near the boundary flip.** The dog chewing a toy on an armchair gave yes or no as the crop or the resolution
changed slightly, and the full pipeline alerted on it. The reply has no "insufficient" and no reason. Whether
`[state] vlm_confirmations` or `[vlm] frames` helps has to be measured on footage.

## Plan

1. **Bring-up** (Windows host + UGen300): install HailoRT 5.3.2 from the
   [ASUS driver page](https://www.asus.com/motherboards-components/ai-accelerator/ugen/ugen300-usb-8g/helpdesk_download?model2Name=UGen300-USB-8G)
   with the CLI, runtime, Python package and USB driver, then update the firmware with **Hailo USB FW Update**
   and reboot ([ASUS guide](https://github.com/Asus-UGen-Series/UGen300-Demo-Package-Windows-User-Guide)). The Linux
   `UGen300_USB_FW_Upgrade` package does not apply on Windows. Use HEFs from the matching v5.3.0 paths in
   `models/hailo/`; the code never downloads them.
2. **Verify the backends on the device** with `scripts/hailo_bringup.py` (done 2026-11-06, see Timing).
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
