# Stage I archive (synthetic clips, AGPL detector)

Everything here belongs to the Stage I submission (2026-10-28) and is **not used by the Stage II
pipeline**. It is kept so the Stage I results can be read, re-scored and compared against.

- **Why it is archived.** The Stage I clips were generated with Google Flow (Veo). Google's Terms
  of Service do not allow using AI-generated content from its services to develop
  machine-learning models, so these prompts, labels, the classifier trained on them and the
  results measured on them are not used for Stage II development. The Stage I detector
  (Ultralytics YOLOv8m + ByteTrack) is AGPL-3.0 and was replaced by YOLOX + a vendored ByteTrack.
- **Videos are not here.** They were never committed; the scripts expect them under `data/`.

| Path | What it is |
|---|---|
| `prompts/` | video-generation prompts: training views, hard negatives, contrast pairs, held-out test set, demo |
| `data/labels_*.json` | human, time-segmented labels of the synthetic clips (`labels_test.json`: the blind held-out set) |
| `data/video_prompt_map.json` | which prompt produced which close-view clip |
| `classifier.json` | the Stage I classifier head (CLIP ViT-B/16 contact crop + logistic regression); **not published**, kept locally only (git-ignored) |
| `eval/` | Stage I evaluation protocol and results (held-out test run 2026-10-26, latency reports) |
| `demo/playlist.json` | the four scenes of the Stage I demo video |
| `scripts/` | prompt generators, AI pre-labelling and label comparison, label report, `eval_combined.py` |
| `ultralytics_detector.py` | the Stage I `UltralyticsDetector` (AGPL-3.0 dependency) |

## Running the old tools

Run from the repository root. The scripts import the current `core` package; paths to the
archived labels and prompts are already updated. Ultralytics is not a project dependency any
more, so add it for that command only:

```bash
PYTHONPATH=src:archive/stage1 uv run --with ultralytics python archive/stage1/scripts/eval_combined.py _ct _ct2 _ct3 --crop contact --fpr 0.04
uv run python archive/stage1/scripts/label_report.py
uv run mcam-demo --playlist archive/stage1/demo/playlist.json
```

The Stage I classifier was trained on the synthetic clips and is not published, so it is not in this
repository. With a local copy, to use it in the current pipeline, set `vlm.backend = "either"` and
`vlm.classifier = "archive/stage1/classifier.json"` in a config override. Its crops were made with
YOLOv8m boxes, so numbers with the YOLOX detector are not comparable to the Stage I results.
These tools are kept as they were and are not maintained.
