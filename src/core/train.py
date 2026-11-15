"""Train and evaluate the chewing classifier from labeled clips.

    uv run mcam-train --folder data/raw --labels data/labels.json --out models/classifier.json
    uv run mcam-train --set A:A.json --set B:B.json --extra data/stage2:data/stage2_long_prelabels.json

Prints a grouped-by-clip cross-validation report and writes the classifier JSON
(weights, threshold, embedding model, crop settings, and the report itself).
"""

from __future__ import annotations

import argparse
import json

from . import labels as L
from .config import resolve
from .probe import DEFAULT_EMBED_MODEL, SAMPLER_VERSION, build_dataset, make_embedder, make_sampler, save_classifier, train_and_evaluate


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train the chewing classifier (linear probe on CLIP embeddings).")
    ap.add_argument("--folder", help="clip folder (with --labels; or use --set)")
    ap.add_argument("--labels", help="labels JSON for --folder")
    ap.add_argument("--set", action="append", metavar="FOLDER:LABELS",
                    help="train on several folders (repeatable); overrides --folder/--labels")
    ap.add_argument("--extra", action="append", metavar="FOLDER:LABELS", default=[],
                    help="training-only clips (e.g. long generated clips; repeatable): never tested on, never set "
                         "the threshold, left out of folds that test the same room")
    ap.add_argument("--no-cap-extra", action="store_true",
                    help="use every --extra positive frame (default caps them at the main set's positive frames)")
    ap.add_argument("--out", default="models/classifier.json")
    ap.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL,
                    help="hailo-zoo/clip_vit_b_16 (ONNX, default) or a Hugging Face CLIP/SigLIP id (needs --extra hf)")
    ap.add_argument("--crop", default="contact", choices=["animal", "contact", "union"],
                    help="must match [vlm].crop at run time (the pipeline gives the classifier the same crop)")
    ap.add_argument("--fps", type=float, default=2.0, help="frames sampled per second inside labeled segments")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-fp-rate", type=float, default=0.05,
                    help="frame-level FP rate allowed when picking the threshold (0.05 chosen 2026-10-23, see notes)")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--config", help="runtime config override; its [detector] backend makes the crops")
    args = ap.parse_args(argv)

    from .config import load_config
    from .detector import make_detector

    pairs = [tuple(s.split(":", 1)) for s in args.set] if args.set else [(args.folder, args.labels)]
    if not args.set and not (args.folder and args.labels):
        raise SystemExit("give --set FOLDER:LABELS (repeatable) or both --folder and --labels")
    det_cfg = load_config(args.config)["detector"]
    detector = make_detector(det_cfg, ["dog", "couch"])
    # crops depend on the detector, so each backend has its own embedding cache
    backend = det_cfg.get("backend", "yolox")
    cache_key = f"{args.crop}-{SAMPLER_VERSION}-{backend}"
    embedder = make_embedder(args.embed_model)
    sampler = make_sampler(detector, crop=args.crop)

    def load(folder, lab, prefix):
        labels = L.load(resolve(lab))
        print(f"labels: {len(labels['clips'])} clips in {resolve(lab)}")
        got = build_dataset(resolve(folder), labels, embedder, sampler, args.fps,
                            resolve("outputs/cache/embeddings"), crop=cache_key)
        for c in got:
            c.clip = f"{folder}/{c.clip}" if prefix else c.clip
        return got

    clips = [c for folder, lab in pairs for c in load(folder, lab, len(pairs) > 1)]
    extra = [c for s in args.extra for c in load(*s.split(":", 1), True)]
    report = train_and_evaluate(clips, args.folds, args.max_fp_rate, args.k, args.m,
                                extra=extra, cap=not args.no_cap_extra)
    data = save_classifier(resolve(args.out), report, args.embed_model, args.fps, args.crop, 0.15, 336, args.k, args.m)

    tr = data["training"]
    print(json.dumps({k: tr[k] for k in ("clips", "frames", "extra") if k in tr}, ensure_ascii=False))
    cv = tr.get("cross_validation")
    if cv:
        print(f"cross-validation ({cv['method']}): threshold={cv['threshold']}  frame recall={cv['frame_level']['recall']}"
              f"  frame FP rate={cv['frame_level']['fp_rate']}  clips={cv['clip_level']}")
        for r in cv["per_clip"]:
            print(f"  {r['outcome']}  max_p={r['max_p']:.3f}  {r['clip']}")
    else:
        print("WARNING:", tr.get("warning"))
    print(f"classifier written to {resolve(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
