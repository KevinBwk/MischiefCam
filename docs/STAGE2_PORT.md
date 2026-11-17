# Stage II: porting to the ASUS UGen300 (Hailo-10H)

The Stage I prototype ran on a Mac (Apple M4 Pro, 24 GB). The UGen300 is a USB accelerator
(Hailo-10H, 8 GB LPDDR4, 40 TOPS INT4 / 20 TOPS INT8) that plugs into a host. ASUS lists Windows,
Linux and Android hosts, not macOS ([spec](https://www.asus.com/motherboards-components/ai-accelerator/ugen/ugen300-usb-8g/techspec/)),
so Stage II runs on a Windows or Linux host. Bring-up starts on Windows 11: the ASUS driver package ships
HailoRT 5.3.2 with the USB driver, and its `hailort` wheels cover Python 3.10 to 3.13. Vendor facts below
were checked 2026-10-24 to 2026-11-06. On-device numbers below are from a first run on 2026-11-06.

## What moves where

The Hailo backends run on a real UGen300 (HailoRT and firmware 5.3.2, v5.3.0 HEFs): `scripts/hailo_bringup.py`
passes all checks and `mcam` completes a clip with detection, VLM review and an alert. Accuracy has been
measured on simulated clips only ([Evaluation on simulated clips](#evaluation-on-simulated-clips)); there is no
real-home result.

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

## Evaluation on simulated clips

Every number in this section comes from generated clips, not from real homes. Real footage of a dog biting a
sofa, recorded with the owners' consent, was not available for Stage II.

**Dataset (2026-11-11).** 82 Wan 2.2 clips (Apache-2.0) in `data/stage2/manifest.json` (git-ignored), in 25
generated living rooms (`sofaB` … `sofaAA`), 2 to 5 s each, fabric damage only (no stuffing). Each clip was
accepted by two reviewers (Claude and Codex, from frames and motion checks), then watched again during labelling,
where the user removed 3 more (a sofa floating, a paw touching nothing). 12 test clips made with MiniMax H3 were
also dropped, because its Community License restricts the use of its outputs. Removed clips and the reasons are
kept in `data/stage2_removed/`.

**Labels.** `mcam-label` showed the clips under anonymous names (`c001` …, shuffled) with segments
pre-filled from the reviewers' agreed spans. The user then checked every clip, moved the spans on 36, changed the
clip-level answer on 5, and marked unusable clips (the page removes them from the manifest). So the labels are
"AI pre-label, human review", not blind. Result: 34 clips with chewing on the sofa, 48 without (toy, sniffing,
licking, paw on sofa, sitting, walking, resting). Every clip is marked simulated.

**Detector tiling (whole-room camera).** A home camera that sees the whole room shows the dog much smaller than
the generated clips do (dog ≈ 13% of the frame). To simulate that, each frame was shrunk to 0.3 inside a
1664×960 canvas (dog ≈ 1.2% of the frame). Share of sampled frames where the dog was found (score ≥ 0.35), and
detector time per frame, on the UGen300, detector alone:

| `[detector] tiles` | dog ≈ 13% | dog ≈ 1.2% | time per frame |
|---|---|---|---|
| `[]` (single pass) | 95.6% | 88.4% | 56 ms |
| `[2, 1]` | 98.2% | 96.7% | 169 ms |
| `[2, 2]` | 98.9% | 98.4% | 282 ms |

At 5 frames per second the budget is 200 ms, so `[2, 1]` fits and `[2, 2]` does not. Tiling is off by default;
use `tiles = [2, 1]` for a whole-room camera.

**Full pipeline on the UGen300** (detector, ByteTrack, auto zone on the detected couch, yes / no VLM; all 82
clips; `scripts/batch_run.py`). "Whole room" is the 0.3 shrink above:

| Run | chewing clips caught | clips with a false alert | chewing → alert (media time) | detector P50 | VLM verdict | longest detector pause |
|---|---|---|---|---|---|---|
| clips as generated, single pass | 10 / 34 (29%, 95% CI 17–46%) | 4 / 48 | P50 2.0 s, P95 2.0 s | 58 ms | 2.44 s | 2.5 s |
| whole room, single pass | 6 / 34 (18%, 95% CI 8–34%) | 2 / 48 | P50 2.1 s, P95 4.5 s | 58 ms | 2.44 s | 2.5 s |
| whole room, `tiles = [2, 1]` | 12 / 34 (35%, 95% CI 22–52%) | 2 / 48 | P50 2.0 s, P95 3.3 s | 173 ms | 2.45 s | 5.1 s |
| clips as generated, single pass, `crop = "union"` | 15 / 34 (44%, 95% CI 29–61%) | 7 / 48 | P50 2.0 s, P95 4.5 s | 58 ms | 2.42 s | 2.5 s |
| whole room, `tiles = [2, 1]`, `crop = "union"` | 18 / 34 (53%, 95% CI 37–69%) | 10 / 48 | P50 2.0 s, P95 2.4 s | 173 ms | 2.42 s | 5.1 s |

The first three rows send the VLM the dog's box (`crop = "animal"`, the default). The last two send the dog's
box united with the couch zone.

What limits recall:

- **The VLM verdict.** Even on the clips as generated, the VLM said yes on 10 of the 23 chewing clips it was
  shown. The quantised 2B VLM with a yes / no prompt is the main bottleneck, not the distance.
- **Clip length.** The detector found the dog in 95–96% of the frames of the chewing clips in every run, yet 11
  (as generated), 15 (whole room) and 6 (whole room, tiled) chewing clips were never sent to the VLM. The zone
  needs 2 s of dwell and a verdict takes 2.5 s, while the clips are 2 to 5 s long, so a clip can end first. A
  continuous camera may miss fewer this way; that is not measured here.
- **Tiling** brings the whole-room run back to the clips-as-generated level (12 vs 10 caught, 2 vs 4 clips
  with a false alert). It costs three times the detector time and doubles the longest pause while a verdict
  runs (5.1 s), because tiles and VLM share the chip.
- **What the VLM sees.** `scripts/vlm_variants.py` asked the VLM about three frames from each clip with
  different crops and prompts. The union crop said yes on 54% of chewing frames and 8% of other frames, against
  43% and 10% for the dog's box alone. A tight crop on where the dog meets the couch said yes more often on both
  (70% and 17%). Prompts about the mouth or teeth, and four frames in one call, did not help. In the full
  pipeline the union crop turned 15 of the 23 chewing clips that reached the VLM into alerts (10 of 23 with the
  dog's box), but also alerted on more licking, sniffing and paw-on-sofa clips (7 and 10 of 48). It is a
  higher-recall setting, not a free gain, so the default stays `animal`.

The numbers are small (34 chewing clips, wide intervals) and simulated; they rank settings, they do not predict a
real home.

The longest detector pause is the VLM blocking the chip ([Timing](#timing)): while a verdict runs, no frame is
detected for about 2.5 s.

**Classifier probe (preliminary).** A logistic head on CLIP image embeddings of the contact crop, trained
leave-one-scene-out on 84 of the generated clips with the reviewers' labels (before the human review), separated
chewing from not chewing with a clip AUC of 0.88 (0.90 within scenes; permutation p = 0.005). Positives from
rooms unlike the others scored lowest; paw-on-sofa and licking were the hardest negatives.

Rerun on the reviewed labels with the UGen300's own CLIP HEF (`--embed-model
hailo/clip_vit_b_16_image_encoder`), split into two halves by room and each half judged by a head trained on the
other: alerting when either the head or the VLM says chewing caught 10 / 34 with 6 / 48 clips falsely alerted,
against 10 / 34 and 4 / 48 for the VLM alone on the same clips. Held to a low false-alert rate, the head finds
only chewing the VLM already finds. With 16 to 18 chewing clips per half it has too little to learn from, so no
Stage II classifier is shipped.

**Long generated clips for the head (2026-11-16).** To give the head more to learn from, 205 longer Wan 2.2 clips
were added as training-only data (`data/stage2_long_prelabels.json`, git-ignored; never used as test clips):

- 183 chewing clips of up to 10 s in the 82-clip rooms, plus 22 hard negatives of 2 to 4 s (the dog licking or
  sniffing the armrest, never biting) in 4 of those rooms. Clips are cut where the camera drifts more than 15 px
  or the dog climbs onto the sofa.
- Each clip was accepted by both reviewers, and spans are kept only where they agree; a disagreement drops the
  clip. Generated negatives drifted within 1 s in most rooms and only 4 rooms gave usable ones.
- The person reviewing the labels checked all 22 negatives (no changes) and a random 25 of the 165 not yet
  reviewed chewing clips (`data/stage2_long_spotcheck.txt`). No AI chewing span was wrong; the AI left the first
  0.25 to 0.75 s and short pauses as uncertain where the person marked the whole clip as chewing (17% of the time).

Learning curve, room halves as above, adding 0 to 100% of the training half's long clips (`learning_curve.py`
and `learning_curve_cap.py`, 5 random draws per fraction):

| long clips added | clip AUC | chewing clips caught | clips with a false alert |
|---|---|---|---|
| none | 0.77 | 16 / 34 | 9 / 48 |
| all, every frame | 0.72 | 3 / 34 | 1 / 48 |
| all, chewing frames capped | 0.76 | 13 / 34 | 5 / 48 |

Used as they are, the long chewing frames outnumber the short ones about 7 to 1 and push the threshold up until
real chewing no longer alerts. So `mcam-train --extra FOLDER:LABELS` treats extra clips as training-only: they
never set the threshold, a fold leaves out the extra clips from any room it tests, and their chewing frames are
capped at the main set's (`--no-cap-extra` turns the cap off). With the cap, the long clips cut false alerts by
about a third in the room-split curve but do not raise AUC. In `mcam-train`'s own 5-fold cross-validation on the
82 clips they made no difference (13, 12 and 11 of 34 caught with none, capped and uncapped; 3, 3 and 4 of 48
falsely alerted). Twenty-two more negatives from 4 rooms did not move AUC either. More clips from the same
generator look like diminishing returns; the decision above (no Stage II classifier) stands.

**Full pipeline on the long clips (2026-11-16).** The same 205 long clips, run through the whole pipeline on the
UGen300 (clips as generated, single pass, `crop = "animal"`; `outputs/long205_ugen300/`). Labels: 65 clips
checked by a person, the other 140 are the reviewers' agreed AI spans. The head was not used here, so these clips
are a fair test of the VLM path:

| | chewing clips caught | clips with a false alert | chewing → alert (media time) |
|---|---|---|---|
| all 205 | 51 / 183 (28%, 95% CI 22–35%) | 3 / 22 (2 licking, 1 sniffing; all in `sofaQ`) | P50 1.75 s, P95 7.5 s |
| `sofaQ` | 29 / 63 | 3 / 11 | |
| `sofaP` | 9 / 37 | 0 / 1 | |
| `sofaAA` | 2 / 40 | 0 / 5 | |
| `sofaY` | 1 / 23 | 0 / 5 | |
| 6 small rooms | 10 / 20 | – | |

Of the 54 alerts, 51 were on chewing (precision 94%, 95% CI 85–98%). Recall is about the same as on the 82
short clips (29%), even though most long clips last long enough for a verdict, so the VLM, not clip length, is
the main limit. It also varies a lot by room (46% in `sofaQ`, 4% in `sofaY`).

**Continuous stream (demo, simulated and stitched).** To see the cooldown and the quiet time between bouts, 23
`sofaQ` clips were joined into one 106 s video (`data/stage2_demo/`, git-ignored; the list of parts is in
`sofaQ_demo_stream.sources.json`). In order: 21 s of sitting, sniffing and licking, then a 10 s chewing clip,
then 61 s of the same kinds of non-chewing clips (some repeated), then a second 10 s chewing clip, then 5 s of
sitting. The cuts are visible. The chewing clips and the negatives were picked among the ones the VLM got right
when each clip was run alone (above); the clips that caused false alerts were left out. Three runs on the UGen300:

| Run | 2nd chewing clip | 1st bout | 2nd bout | false alerts |
|---|---|---|---|---|
| 1 | `chewlong_34` (right after a licking clip) | alert 3.7 s after chewing starts | missed (2 verdicts "no") | 0 |
| 2 | `chewlong_34` (licking clip moved earlier) | same | missed (3 verdicts "no") | 0 |
| 3 | `chewlong_31` | same | missed (2 verdicts "no") | 0 |

The second clip alerted when run alone and was missed every time inside the stream, although the crop the VLM saw
was almost the same picture. The yes / no verdict of the quantised VLM is fragile: a small change in the input
(here most likely the re-encode) can flip it. The negatives were chosen because they did not alert, so this stream shows how an alert looks
and that the cooldown and quiet stretches work; it does not measure false alerts per hour.

**Asking the VLM more often (2026-11-16).** Because the verdict flips on near-identical input, more looks per
episode should catch more. Rooms were split once, before tuning: development = the `stage2_halfA` rooms (35 short
clips plus the 97 long clips from `sofaAA`, `sofaJ`, `sofaL`, `sofaP`, `sofaT`), held out = the `stage2_halfB`
rooms (47 short clips plus 108 long clips from `sofaQ`, `sofaS`, `sofaU`, `sofaW`, `sofaY`). Six settings were
compared on the development rooms only (UGen300, clips as generated):

| Setting | long chewing caught | short chewing caught | clips with a false alert (of 25) | chewing → alert P50 |
|---|---|---|---|---|
| `config/ugen300.toml` (ask again after 6 s, dog's box) | 20 / 91 | 6 / 16 | 2 | 2.0 s |
| ask again after 3 s | 23 / 91 | 7 / 16 | 3 | 1.75–2.0 s |
| ask again after 1 s | 41 / 91 | 7 / 16 | 4 | 2.0–2.75 s |
| 1 s, two "yes" in a row | 15 / 91 | 3 / 16 | 1 | 3.0–3.75 s |
| 1 s, union crop | 82 / 91 | 10 / 16 | 8 | 2.0 s |
| 1 s, union crop, two "yes" in a row | 61 / 91 | 7 / 16 | 2 | 3.0 s |

Asking every second keeps the VLM busy all the time; the longest detector pause stays at 2.5 s. The last row was
picked and run once on the held-out rooms, against the default:

| Held-out rooms | chewing clips caught | clips with a false alert |
|---|---|---|
| `config/ugen300.toml` | 35 / 110 (32%) | 5 / 45 |
| `config/ugen300_sensitive.toml` | 70 / 110 (64%) | 11 / 45 |

Short clips alone were 4 → 6 of 18 caught, 2 → 2 of 29 false. The long clips decide it: in `sofaQ` the
sensitive setting caught all 63 chewing clips but also alerted on 9 of its 11 licking and sniffing clips, and in
`sofaY` it caught none of 23. On the stitched `sofaQ` stream it alerted on licking at 8.5 s, which started the
60 s cooldown over the first chewing bout, and again on sniffing at 77.8 s. The union crop shows the mouth on the
armrest; from one frame the VLM cannot tell licking from biting.

Two follow-ups to tell licking from biting, on the development rooms only (the held-out rooms were not used again):

| Setting (1 s, union crop) | long chewing caught | short chewing caught | clips with a false alert (of 25) | VLM verdict | longest detector pause |
|---|---|---|---|---|---|
| two "yes" in a row (above) | 61 / 91 | 7 / 16 | 2 | 2.4 s | 2.5 s |
| 2 frames 1 s apart, two "yes" | 74 / 91 | 9 / 16 | 7 | 4.3 s | 4.4 s |
| 4 frames 0.5 s apart, two "yes" | 72 / 91 | 9 / 16 | 7 | 7.5 s | 7.7 s |
| 4 frames, one "yes" | 84 / 91 | 10 / 16 | 11 | 7.5 s | 7.6 s |
| confirming look with the dog's box (`confirm_crop = "animal"`) | 18 / 91 | 4 / 16 | 1 | 2.4 s | 2.5 s |

Several frames per call make the VLM say yes more often to everything, licking and paw-on-sofa included, and stop
the detector for 4 to 8 s. Confirming with the dog's box removes nearly every alert, chewing included: on that
crop the VLM rarely says yes. Neither separates licking from biting.

So the setting doubles what is caught and doubles false alerts, and the gain depends on the room. The default
stays `config/ugen300.toml`; `config/ugen300_sensitive.toml` is kept for owners who prefer more alerts. The
held-out rooms have now been used and are not used for further tuning.

## Plan

1. **Bring-up** (Windows host + UGen300): install HailoRT 5.3.2 from the
   [ASUS driver page](https://www.asus.com/motherboards-components/ai-accelerator/ugen/ugen300-usb-8g/helpdesk_download?model2Name=UGen300-USB-8G)
   with the CLI, runtime, Python package and USB driver, then update the firmware with **Hailo USB FW Update**
   and reboot ([ASUS guide](https://github.com/Asus-UGen-Series/UGen300-Demo-Package-Windows-User-Guide)). The Linux
   `UGen300_USB_FW_Upgrade` package does not apply on Windows. Use HEFs from the matching v5.3.0 paths in
   `models/hailo/`; the code never downloads them.
2. **Verify the backends on the device** with `scripts/hailo_bringup.py` (done 2026-11-06, see Timing).
3. **Build the evaluation set** from generated clips (done 2026-11-11, see
   [Evaluation on simulated clips](#evaluation-on-simulated-clips)). Real footage is not expected for Stage II.
4. **Tune** detector thresholds, zone settings and the VLM prompt on the generated rooms, scored leave-one-room-out.
5. **Measure on device** with `scripts/batch_run.py` and `scripts/latency_report.py`: per-stage
   P50 / P95, chewing-to-alert delay, precision and recall with Wilson intervals, false alerts, per scene
   (first full run done 2026-11-11; long clips and a stitched stream 2026-11-16). Report every result as simulated.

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
  Stage II uses clips generated locally with Wan 2.2 in Wan2GP: a text-only start frame from the
  official 5B model, then motion from the official 14B image-to-video model with the lightx2v
  Lightning 4-step LoRAs (all Apache-2.0). The rehosted weights were not byte-compared with the
  originals because they are converted files. Each clip is accepted by two reviewers, its
  labels are AI pre-labels checked by a person, and its model, prompt, seed and hash are in
  `data/stage2/manifest.json`. Evaluation clips are 2 to 5 seconds long; the training-only long clips run up to
  10 seconds. Clips from models whose licence restricts
  the use of outputs (MiniMax H3) are not used. Results are reported as simulated and counted separately
  from any real footage, which needs the owners' consent.
