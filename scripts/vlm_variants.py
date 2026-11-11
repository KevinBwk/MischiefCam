"""Frame-level check of VLM input variants on the UGen300 (crop, prompt, multi-frame).

For each labelled clip, sample frames (inside positive segments for chewing clips, spread over the clip
otherwise), find the dog and couch with the Hailo detector, and ask the Hailo VLM yes / no with each variant.
Writes one JSON line per (frame, variant) and prints yes rates on chewing and non-chewing frames, and a
clip-level score (any yes among the clip's frames).

usage: vlm_variants.py --data data/stage2 --labels LABELS.json --out OUT.jsonl [--per-clip 3]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from core.crop import letterbox  # noqa: E402
from core.detector import HailoDetector  # noqa: E402
from core.roi import expand_box  # noqa: E402
from core.vlm import HailoVLMBackend, VLMRequest  # noqa: E402

BASE = "Is a dog biting a sofa in this image? Answer yes or no."
PROMPTS = {
    "base": BASE,
    "mouth": "Is the dog's mouth on the sofa, biting or chewing the fabric? Answer yes or no.",
    "teeth": "Look at the dog's mouth. Are its teeth gripping the sofa fabric? Answer yes or no.",
}
VARIANTS = [  # (name, crop, prompt key, frames)
    ("animal/base", "animal", "base", 1),
    ("contact/base", "contact", "base", 1),
    ("union/base", "union", "base", 1),
    ("full/base", "full", "base", 1),
    ("animal/mouth", "animal", "mouth", 1),
    ("animal/teeth", "animal", "teeth", 1),
]
MULTI = ("animal/base/4f", "animal", "base", 4)


def crop(frame, dog, couch, mode, size=336, expand=0.15):
    h, w = frame.shape[:2]
    if mode == "full" or dog is None:
        return letterbox(frame, size)
    ax1, ay1, ax2, ay2 = expand_box(tuple(dog), expand, w, h)
    if mode == "animal" or couch is None:
        x1, y1, x2, y2 = ax1, ay1, ax2, ay2
    elif mode == "union":
        x1, y1, x2, y2 = min(ax1, couch[0]), min(ay1, couch[1]), max(ax2, couch[2]), max(ay2, couch[3])
    else:  # contact, as in core.crop.interaction_crop
        ix1, iy1, ix2, iy2 = max(ax1, couch[0]), max(ay1, couch[1]), min(ax2, couch[2]), min(ay2, couch[3])
        if ix2 <= ix1 or iy2 <= iy1:
            x1, y1, x2, y2 = ax1, ay1, ax2, ay2
        else:
            bw, bh = ax2 - ax1, ay2 - ay1
            side = min(max(max(ix2 - ix1, iy2 - iy1) * 1.1, 0.5 * min(bw, bh)), 0.75 * max(bw, bh))
            cx, cy = (ix1 + ix2) / 2, (iy1 + iy2) / 2
            x1, y1, x2, y2 = cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2
    x1, y1 = int(max(0, x1)), int(max(0, y1))
    x2, y2 = int(min(w, x2)), int(min(h, y2))
    region = frame[y1:y2, x1:x2]
    return letterbox(region if region.size else frame, size)


def sample_times(segs, dur, n):
    pos = [s for s in segs if s["label"] == "positive"]
    if pos:
        spans = [(s["start_s"], dur if s["end_s"] < 0 else s["end_s"]) for s in pos]  # end_s -1 = to the end
    else:
        spans = [(0.0, dur)]
    total = sum(b - a for a, b in spans)
    ts = []
    for k in range(n):
        x = (k + 0.5) / n * total
        for a, b in spans:
            if x <= b - a:
                ts.append(a + x)
                break
            x -= b - a
    return ts, bool(pos)


def read_at(cap, fps, t):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, f = cap.read()
    return f if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/stage2")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-clip", type=int, default=3)
    ap.add_argument("--hef", default="models/hailo/yolox_l_leaky.hef")
    ap.add_argument("--vlm-hef", default="models/hailo/Qwen2-VL-2B-Instruct.hef")
    args = ap.parse_args()

    labels = json.load(open(args.labels, encoding="utf-8"))["clips"]
    det = HailoDetector(args.hef, ["dog"], 0.1, ["couch"], None)
    vlm = HailoVLMBackend(args.vlm_hef, prompt_style="yes_no")
    done = set()
    out = Path(args.out)
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["clip"], r["t"], r["variant"]))
    fo = open(out, "a", encoding="utf-8")

    def ask(images, prompt):
        res = vlm.infer(VLMRequest(images=tuple(images), prompt=prompt, max_new_tokens=3))
        return res.decision.value if hasattr(res.decision, "value") else str(res.decision), res.raw_text, res.elapsed_ms

    for rel, lab in sorted(labels.items()):
        path = Path(args.data) / rel
        if not path.exists():
            continue
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        ts, positive = sample_times(lab["segments"], dur, args.per_clip)
        boxes = {}
        for t in ts:
            f = read_at(cap, fps, t)
            if f is None:
                continue
            b, s, c = det._boxes(f)
            dogs = [(sc, bb) for bb, sc, cc in zip(b, s, c) if cc == 16 and sc >= 0.35]
            couches = [(sc, bb) for bb, sc, cc in zip(b, s, c) if cc == 57 and sc >= 0.25]
            dog = max(dogs, key=lambda x: x[0])[1] if dogs else None
            couch = max(couches, key=lambda x: x[0])[1] if couches else None
            boxes[t] = (f, dog, couch)
            for name, mode, pk, _ in VARIANTS:
                if (rel, round(t, 3), name) in done:
                    continue
                d, txt, ms = ask([crop(f, dog, couch, mode)], PROMPTS[pk])
                fo.write(json.dumps({"clip": rel, "t": round(t, 3), "positive": positive, "variant": name,
                                     "decision": d, "text": txt, "ms": round(ms), "dog": dog is not None,
                                     "couch": couch is not None}) + "\n")
                fo.flush()
        # multi-frame: 4 frames 0.5 s apart ending at the middle sample time
        name, mode, pk, n = MULTI
        if ts and (rel, round(ts[len(ts) // 2], 3), name) not in done:
            tm = ts[len(ts) // 2]
            imgs = []
            for k in range(n - 1, -1, -1):
                f = read_at(cap, fps, max(0.0, tm - 0.5 * k))
                if f is None:
                    continue
                b, s, c = det._boxes(f)
                dogs = [(sc, bb) for bb, sc, cc in zip(b, s, c) if cc == 16 and sc >= 0.35]
                imgs.append(crop(f, max(dogs, key=lambda x: x[0])[1] if dogs else None, None, "animal"))
            d, txt, ms = ask(imgs, f"Is a dog biting a sofa in any of these {len(imgs)} images? Answer yes or no.")
            fo.write(json.dumps({"clip": rel, "t": round(tm, 3), "positive": positive, "variant": name,
                                 "decision": d, "text": txt, "ms": round(ms), "dog": True, "couch": False}) + "\n")
            fo.flush()
        cap.release()
        print(rel, flush=True)
    fo.close()
    report(out)


def report(out):
    rows = [json.loads(x) for x in Path(out).read_text(encoding="utf-8").splitlines()]
    names = sorted({r["variant"] for r in rows})
    print(f"{'variant':16s} {'yes|chew frames':>16s} {'yes|other frames':>17s} {'clips caught':>13s} {'clips false':>12s}  ms")
    for v in names:
        rs = [r for r in rows if r["variant"] == v]
        yes = lambda r: r["decision"] == "suspect"  # noqa: E731
        p = [r for r in rs if r["positive"]]
        n = [r for r in rs if not r["positive"]]
        clips = {}
        for r in rs:
            clips.setdefault(r["clip"], [r["positive"], False])[1] |= yes(r)
        cp = [c for c in clips.values() if c[0]]
        cn = [c for c in clips.values() if not c[0]]
        print(f"{v:16s} {sum(map(yes, p)):>5d}/{len(p):<4d} {sum(map(yes, p))/max(1,len(p)):.2f}  "
              f"{sum(map(yes, n)):>5d}/{len(n):<4d} {sum(map(yes, n))/max(1,len(n)):.2f}  "
              f"{sum(c[1] for c in cp):>5d}/{len(cp):<4d} {sum(c[1] for c in cn):>5d}/{len(cn):<4d} "
              f"{int(np.median([r['ms'] for r in rs]))}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--report":
        report(sys.argv[2])
    else:
        main()
