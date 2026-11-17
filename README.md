# MischiefCam

> On-device AI that tells you when your dog chews your furniture, and stays quiet when it doesn't.
> Alerts come from **Michelle**, the app's friendly mascot.

Built for the **ASUS UGen AI League** (Battlefield Lightning, ASUS UGen300 / Hailo-10H).
Development runs on a Mac; Stage II runs the same pipeline on the UGen300
([plan](docs/STAGE2_PORT.md)). *Product name is provisional; see [`config/branding.toml`](config/branding.toml).*

**Stage I demo video:** [youtu.be/M-MiTSTHQsw](https://youtu.be/M-MiTSTHQsw) · **Models:** [docs/MODELS.md](docs/MODELS.md) ·
**Stage II plan:** [docs/STAGE2_PORT.md](docs/STAGE2_PORT.md)

## Why

Pet cameras already send "dog activity" or generic behaviour alerts, and smart cameras can
describe scenes in the cloud for a monthly fee. What owners actually want to know is narrower:
*is the dog damaging the thing I care about, right now?* MischiefCam watches a zone the owner
protects (the sofa), decides whether the dog is **chewing it** rather than resting,
sniffing or chewing its own toy, and only then raises an alert with a snapshot and a short visual
assessment (on screen today; phone push planned). Inference runs entirely on the local
device (no cloud inference, no subscription); only the alert itself is meant to leave the device.

## Status (Stage II, 2026-11-16)

| Item | Status |
|---|---|
| Video / camera source, YOLOX-L detector + vendored ByteTrack, protected zones (drawn, or auto = detected couch), episode state machine | implemented, unit-tested, runs on real clips on the Mac |
| Qwen2-VL-2B judge (verdict + visual assessment), alert card, demo view | implemented; default judge |
| Hailo-10H backends (detector, VLM, optional CLIP) on one shared NPU device | run on a real UGen300 (first run 2026-11-06); the quantised VLM uses a yes / no prompt ([details](docs/STAGE2_PORT.md#the-quantised-vlm-needs-a-yes--no-prompt)) |
| Detector tiling for a whole-room camera (`[detector] tiles`) | implemented; off by default, `[2, 1]` fits the UGen300 at 5 fps ([results](docs/STAGE2_PORT.md#evaluation-on-simulated-clips)) |
| Windows host (detector on CPU, VLM on an NVIDIA GPU for development) | runs; verdicts checked on a handful of photos only |
| Optional CLIP classifier (`probe`, `either`) | code kept; trained and tested on Stage II data (with 205 long generated clips as capped, training-only data via `mcam-train --extra`), but it adds no chewing the VLM misses, so none ships ([details](docs/STAGE2_PORT.md#evaluation-on-simulated-clips)) |
| Latency instrumentation (raw per-stage timings, P50 / P95) | implemented |
| Evaluation set: 82 Wan clips (34 chewing, 48 not), AI pre-labels reviewed by a person | done 2026-11-11; simulated only, no real footage ([details](docs/STAGE2_PORT.md#evaluation-on-simulated-clips)) |
| Full pipeline on the UGen300 over that set (precision, recall, alert delay, per scene) | first run 2026-11-11; rerun 2026-11-16 on 205 long generated clips: 51 / 183 chewing clips caught, 3 / 22 non-chewing clips falsely alerted, alert P50 1.75 s after chewing starts ([results](docs/STAGE2_PORT.md#evaluation-on-simulated-clips)) |
| Continuous demo stream (106 s, stitched from generated clips) | runs on the UGen300: first chewing bout alerts, second is missed, no false alerts ([details](docs/STAGE2_PORT.md#evaluation-on-simulated-clips)) |

On the Mac (M4 Pro, 2026-11-03, four real clips): detector P50 ≈ 26–29 ms per frame (YOLOX-L on
CoreML), VLM verdict P50 ≈ 375 ms. These are development checks, not evaluation results.

**Stage I results** (14 / 21 chewing clips caught, 3 / 34 false alerts on a held-out set of 55 clips) were
measured on AI-generated clips with a YOLOv8m detector; they are kept with their protocol in
[archive/stage1/](archive/stage1/README.md) and are not Stage II numbers.

## How it works

```mermaid
flowchart LR
    CAM["Camera or video<br/>(host)"] --> DET["YOLOX-L + ByteTrack<br/>dog, couch<br/>(NPU on the UGen300)"]
    DET --> ZONE["Protected zone: drawn once,<br/>or auto = detected couch<br/>+ episode state machine<br/>dwell 2 s, re-look, cooldown<br/>(host CPU)"]
    ZONE -->|review| CROP["Crop of the dog<br/>(host CPU)"]
    CROP --> VLM["Qwen2-VL-2B verdict<br/>chewing / normal / can't tell<br/>(NPU on the UGen300)"]
    VLM -->|suspect| ALERT["Alert + snapshot<br/>Michelle notification<br/>+ visual assessment"]
```

- **Zone first, judge second.** Nothing is judged until a dog has stayed in the protected zone
  for 2 seconds, so a dog walking past the sofa never reaches the VLM.
- **Honest uncertainty.** "Can't tell" is never turned into "normal" or "yes": the card says
  *Limited view of the mouth — check the snapshot* unless the VLM reports visible evidence.
- **Same models on both sides.** The Mac runs the YOLOX ONNX and Qwen2-VL-2B that Hailo compiles
  into its Hailo-10H HEFs, so development on the Mac carries over to the UGen300.
- **Built to port.** Detector, embedder, VLM and frame source are protocols
  (`src/core/detector.py`, `probe.py`, `vlm.py`, `sources.py`); the Hailo backends sit behind them.
- **Optional cheap judge.** A linear classifier on frozen CLIP embeddings (`vlm.backend =
  "either"`) can decide first in milliseconds and ask the VLM only when it says "normal". It
  needs a classifier trained on Stage II data.

## Data

- **Stage II** develops and evaluates on locally generated clips, because real footage of dogs
  biting sofas is not available. They are made with Wan 2.2 (Apache-2.0) and Lightning LoRAs, and are not
  committed. Each clip is accepted by two AI reviewers, and its labels are
  AI pre-labels checked by a person. Results on them are reported as simulated, never as real-home results.
- **Stage I** used AI-generated clips (Google Flow). Google's terms do not allow using them to
  develop machine-learning models, so they are not used in Stage II; their prompts and labels are
  in [archive/stage1/](archive/stage1/README.md).
- **Auto zone risk:** the auto zone protects every couch the detector finds, which can include a
  dog bed or other furniture. A home camera should use a zone confirmed by the owner (draw once
  with `mcam-roi`).

## License

MischiefCam's own code is licensed under the [Apache License 2.0](LICENSE).
Third-party code, models and packages keep their own licenses: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
The detector is YOLOX (Apache-2.0) with a vendored ByteTrack (MIT). The Stage I detector, Ultralytics
YOLOv8 (AGPL-3.0), is not a dependency; its wrapper is kept only in `archive/stage1/`.

---

## Developer guide

### Setup (macOS, Apple Silicon)

Development runs on macOS (Apple Silicon). The UGen300 needs a Windows or Linux host (no macOS);
there HailoRT and the HEFs in `models/hailo/` replace the Mac models ([plan](docs/STAGE2_PORT.md)).
Model files are not committed: put the detector ONNX in `models/yolox_l_leaky/` and, for the optional
classifier, the CLIP ONNX in `models/clip_vit_b_16/` (sources in [docs/MODELS.md](docs/MODELS.md)); the VLM
downloads from Hugging Face on first use.

```bash
brew install ffmpeg
uv sync
source scripts/env.sh
uv run pytest -q
uv run python scripts/smoke_models.py
```

`scripts/env.sh` keeps the model cache inside the project (`.hf_cache/`) and disables telemetry.
After models are downloaded, `source scripts/env.sh --offline` makes any Hugging Face network access an error.

### Setup (Windows)

```bash
uv sync
uv run pytest -q
uv run mcam --video data/your_clip.mp4 --config config/windows.toml
```

`config/windows.toml` runs the detector on the CPU and uses the fake judge, because CoreML and MLX are
macOS only: verdicts with this file are placeholders. For real verdicts use the UGen300
(`--config config/ugen300.toml`, see below) or an NVIDIA GPU. Pass the same
`--config` to `mcam-demo`, `mcam-train` and `scripts/batch_run.py`. `scripts/env.sh` and
`scripts/smoke_models.py` are Mac only.

To get real verdicts on an NVIDIA GPU (about 4.3 GB of VRAM), keep CUDA PyTorch in a separate environment so
the default install stays free of NVIDIA wheels:

```bash
uv venv .venv-gpu --python 3.12
uv pip install --python .venv-gpu/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-gpu/Scripts/python.exe -e . transformers accelerate
.venv-gpu/Scripts/mcam --video data/your_clip.mp4 --config config/windows_gpu.toml
```

These are the Hugging Face float16 weights, not the 4-bit MLX or A8W4 Hailo ones, so verdicts can differ.

### Bring up the UGen300

Install HailoRT and update the firmware ([steps](docs/STAGE2_PORT.md#plan)), then keep `hailort` in its own
environment, because its wheel comes from the HailoRT install, not from a package index:

```bash
uv venv .venv-hailo --python 3.12
uv pip install --python .venv-hailo/Scripts/python.exe -e . "C:/Program Files/HailoRT/python/hailort-5.3.2-cp312-cp312-win_amd64.whl"
```

Put the HEFs in `models/hailo/` and pass a photo with a dog and a sofa:

```bash
.venv-hailo/Scripts/python.exe scripts/hailo_bringup.py --image dog_on_sofa.jpg
```

It checks the HEF inputs and outputs, the detector output against the ONNX model, the VLM and CLIP, and
whether the models fit together, then writes a report to `outputs/`. `--release-test` also tries
`VDevice.release()`, which may drop the device until it is replugged. To run the pipeline on the device, use
`--config config/ugen300.toml`.

### Draw protected zones

```bash
uv run mcam-roi --video data/raw/your_clip.mp4 --at 2
```

Opens a local page (http://127.0.0.1:8765, localhost only) showing a snapshot of the clip.
Click **New zone**, click around the sofa, click the first point to close, name it, choose
**Forbidden** (alert) or **Allowed** (ignore), and **Save**. Zones are saved to `config/rois.json`
(git-ignored: it is your home layout) in normalized coordinates.

### Label, train, evaluate

| Step | Command | What it does |
|---|---|---|
| Label | `uv run mcam-label --folder FOLDER --labels LABELS.json` | Local page: mark time segments positive / negative / uncertain. Blind unless `--suggest` is given. With `--manifest` (and `--key` for anonymised copies), "影片無法使用" moves a clip out of the dataset into `--removed-dir` |
| Evaluate | `scripts/batch_run.py`, `scripts/latency_report.py` | Run a folder of clips, score against labels, per-stage P50 / P95 |
| Train (optional classifier) | `uv run mcam-train --set FOLDER:LABELS ...` | CLIP embeddings of contact crops → logistic regression, scene-grouped CV, 5% frame false-alert budget |

### Demo view

```bash
uv run mcam-demo --video data/your_clip.mp4       # any clips, repeat --video
uv run mcam-demo --camera 0                       # live camera: device index, or rtsp/http URL
uv run mcam-demo --playlist my_playlist.json      # clips with captions
```

Local page (127.0.0.1:8768): camera view with zone / dog / state overlay and Michelle's
notification cards with snapshots. It opens paused: start the screen recording, then press
Start or Space. Default judge: the VLM (`--vlm mlx`).

### Run on one clip

```bash
uv run mcam --video data/your_clip.mp4 --annotate
```

Outputs go to `outputs/run_*/`: `events.jsonl`, `summary.json`, `timings.json` (raw per-stage
milliseconds), `crops/`, and `annotated.mp4` with `--annotate`.

### Configuration

| File | Purpose |
|---|---|
| `config/default.toml` | detector, zones, state-machine timings, judge backend, crops, outputs |
| `config/rois.example.json` | protected zones as normalized polygons, each `forbidden` or `allowed` |
| `config/rois.auto.json` | auto zone: every detected couch is the protected zone (evaluation, demo clips) |
| `config/branding.toml` | product name, mascot name, notification copy |

### Repository layout

```
archive/   Stage I material (synthetic-clip prompts, labels, results, AGPL detector wrapper)
config/    runtime, zones, branding
docs/      models, Stage II porting plan
models/    model files (not committed)
scripts/   batch evaluation, latency report, smoke test, env setup
src/core/  pipeline (sources, detector, roi, state, crop, probe, vlm, worker, events, demo, ...)
tests/     unit tests (no models needed)
```
