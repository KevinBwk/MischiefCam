# Models

What MischiefCam loads, on the Mac (development) and on the ASUS UGen300 (Hailo-10H). Sources
checked 2026-10-24 and 2026-11-03; sizes marked *local* were measured on the dev machine. Anything
we could not confirm is marked **unverified**. Licenses: [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

| Role | Model | Mac | UGen300 | License |
|---|---|---|---|---|
| Detector (dog + couch, COCO-80) | YOLOX-L, leaky-ReLU variant (`yolox_l_leaky`) | Hailo Model Zoo pretrained ONNX, onnxruntime 1.28 (CoreML or CPU); `models/yolox_l_leaky/`, provenance and checksums in its `PROVENANCE.md` | the HEF of the same weights, `models/hailo/yolox_l_leaky.hef` | Apache-2.0 |
| Tracker | ByteTrack, vendored (`src/core/bytetrack/`) | host CPU | host CPU | MIT; Kalman filter Apache-2.0 (this project) |
| VLM judge (verdict + visual assessment) | Qwen2-VL-2B-Instruct | [`mlx-community/Qwen2-VL-2B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen2-VL-2B-Instruct-4bit) @ `01af461`, MLX 4-bit, 1.25 GB (*local*) | Hailo GenAI HEF, A8W4, 336×336, `models/hailo/Qwen2-VL-2B-Instruct.hef` | Apache-2.0 |
| Optional classifier backbone (`vlm.backend = "probe"` / `"either"`) | OpenAI CLIP ViT-B/16 image encoder, frozen | Hailo Model Zoo pretrained ONNX, onnxruntime CPU (~40 ms per crop); `models/clip_vit_b_16/`, same weights as [`openai/clip-vit-base-patch16`](https://huggingface.co/openai/clip-vit-base-patch16), checksums in its `PROVENANCE.md` | `clip_vit_b_16` image-encoder HEF, 224×224 | MIT (openai/CLIP) |
| Optional classifier head | logistic regression (ours), `mcam-train` | host CPU | host CPU | this repo |

On Windows or Linux with an NVIDIA GPU, `vlm.backend = "torch"` runs the Hugging Face float16 weights of the
same model ([`Qwen/Qwen2-VL-2B-Instruct`](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct) @ `895c3a4`, Apache-2.0,
4.42 GB). It is for development only: its CUDA PyTorch stays out of the default install, and its verdicts can
differ from the quantised models. Measured 2026-11-05 on an RTX 2060 with a noise image: about 1.6 s per verdict,
peak 4.3 GB of VRAM.

No classifier is shipped: the Stage I head (`archive/stage1/classifier.json`) was trained on
synthetic clips that may not be used in Stage II, so the default judge is the VLM alone.

## Hailo-10H figures (vendor pages, single model, not measured by us)

| Model | Input | Hailo accuracy | Throughput | Source |
|---|---|---|---|---|
| yolox_l_leaky | 640×640×3 | COCO mAP 46.5 on hardware | 44.9 FPS (batch 1) | [Model Zoo, object detection](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO10H/HAILO10H_object_detection.rst) |
| clip_vit_b_16 | 224×224×3 | CIFAR-100 top-1 68.6% float → 64.6% on hardware | 51.5 FPS (batch 1) | [Model Zoo, zero-shot classification](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO10H/HAILO10H_zero_shot_classification.rst) |
| Qwen2-VL-2B-Instruct | 336×336×3 | – | 7.04 tokens/s; time to first token 1.02 s; 2.18 GB | [Hailo Model Explorer](https://hailo.ai/products/hailo-software/model-explorer/generative-ai/qwen2-vl-2b/) |

The CLIP accuracy drop on hardware is why a classifier head has to be trained (or at least
re-thresholded) on embeddings produced by the HEF itself; see [STAGE2_PORT.md](STAGE2_PORT.md).

## Detector on the Mac vs Stage I

On the real clips (2026-11-03), YOLOX-L matched 92% of YOLOv8m's dog boxes (median IoU 0.948).
It also returns extra couch boxes, mostly parts of the same sofa, and scores some dogs lower
(a curled white dog on a blanket: 0.24 vs 0.60), so that clip gives no zone alert at the default
`min_score`. Thresholds are tuned on Stage II development footage, not on these clips. CoreML and
CPU give the same boxes (median IoU 0.999) at about 25 vs 120 ms per frame.

## Open items

1. How many HEFs stay resident together in the UGen300's 8 GB (no official guidance found).
2. Whether the detector's NMS boxes are normalised to 0-1: not documented, so `scripts/hailo_bringup.py`
   checks it on the device. The v5.3.0 HEFs match the backends: `yolox_l_leaky` takes (640, 640, 3) and returns
   NMS_BY_CLASS (80, 5, 100); CLIP takes (224, 224, 3) and returns (1, 1, 512).
