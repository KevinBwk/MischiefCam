"""Run the pipeline over a folder of clips and print a verdict table.

Labels come from the labeling tool's JSON (or a legacy {"<file name>": label} map);
clips without a label are listed as "?". Example:

    uv run python scripts/batch_run.py data/stage2 --labels data/labels_stage2.json --vlm mlx

Each clip gets its own folder under outputs/<batch-name>/. The first folder under the clip folder is
the scene, and results are also split by scene: one good scene must not hide a bad one. Precision and
recall are clip-level, with 95% Wilson intervals; false alerts per hour count every alert outside a
positive or uncertain segment over the labeled video time. Tune on development scenes only: run a
held-out scene once, at the end.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2

from core import labels as L
from core.config import resolve
from core.main import main as run_clip
from core.metrics import is_false_alert, wilson_interval

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--labels", help="JSON mapping file name -> positive/negative/uncertain")
    ap.add_argument("--rois", default="config/rois.auto.json", help="zones (default: the detected couch)")
    ap.add_argument("--name", default=datetime.now().strftime("batch_%Y%m%d_%H%M%S"))
    ap.add_argument("--vlm", help="judge backend passed to mcam (mlx | torch | hailo | probe | either)")
    ap.add_argument("--frames", type=int, help="frames per judgement passed to mcam")
    ap.add_argument("--config", help="TOML override passed to mcam (e.g. a [detector] backend)")
    args = ap.parse_args()

    lab_data = L.load(args.labels) if args.labels else L.empty()
    clips = sorted(p for p in Path(args.folder).rglob("*") if p.suffix.lower() in VIDEO_EXT)
    rows = []
    for clip in clips:
        run_name = f"{args.name}/{clip.stem}"
        with contextlib.redirect_stdout(io.StringIO()):
            extra = (["--vlm", args.vlm] if args.vlm else []) + (["--frames", str(args.frames)] if args.frames else [])
            extra += ["--config", args.config] if args.config else []
            run_clip(["--video", str(clip), "--rois", args.rois, "--run-name", run_name, "--annotate"] + extra)
        run_dir = resolve("outputs") / run_name
        events = [json.loads(l) for l in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        verdicts = [f"{e['pts_s']:.1f}s:{e['decision'] or e['kind']}" for e in events
                    if e["kind"] in ("alert", "insufficient", "error", "dropped")
                    or (e["kind"] == "episode_closed")]
        verdicts = [v for v in verdicts if not v.endswith("episode_closed")]
        alerted = any(e["kind"] == "alert" for e in events)
        first_alert = next((e["pts_s"] for e in events if e["kind"] == "alert"), None)
        rel = clip.relative_to(args.folder).as_posix()
        entry = lab_data["clips"].get(rel) or lab_data["clips"].get(clip.name)
        label = (L.clip_label(entry) if entry else None) or "?"
        outcome = {("positive", True): "TP", ("positive", False): "FN",
                   ("negative", True): "FP", ("negative", False): "TN"}.get((label, alerted), "-")
        chew_start = first_positive_start(entry) if entry else None
        delay = round(first_alert - chew_start, 2) if outcome == "TP" and chew_start is not None else None
        alert_times = [e["pts_s"] for e in events if e["kind"] == "alert"]
        rows.append({"clip": rel, "scene": rel.split("/")[0] if "/" in rel else "-", "label": label, "alert": alerted,
                     "first_alert_s": first_alert, "chew_start_s": chew_start, "alert_delay_s": delay,
                     "outcome": outcome, "verdicts": verdicts, "duration_s": video_duration_s(clip),
                     "false_alerts": sum(is_false_alert(t, entry) for t in alert_times) if entry else 0})

    out = resolve("outputs") / args.name / "batch_summary.json"
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    w = max(len(r["clip"]) for r in rows) if rows else 10
    print(f"{'clip':<{w}}  label      alert  first   outcome  verdicts")
    for r in rows:
        fa = f"{r['first_alert_s']:.1f}s" if r["first_alert_s"] is not None else "-"
        print(f"{r['clip']:<{w}}  {r['label']:<9}  {str(r['alert']):<5}  {fa:<6}  {r['outcome']:<7}  {' '.join(r['verdicts'])}")
    totals = summarize(rows)
    totals["by_scene"] = {scene: summarize(group) for scene, group in by_scene(rows).items()}
    (out.parent / "batch_totals.json").write_text(json.dumps(totals, indent=2), encoding="utf-8")
    print()
    print(*report_lines("all", totals), sep="\n")
    if len(totals["by_scene"]) > 1:
        for scene, scene_totals in totals["by_scene"].items():
            print(*report_lines(scene, scene_totals), sep="\n")
    delays = totals["alert_delay_s"]
    if delays["n"]:
        print(f"chewing start -> first alert (media time, s): P50 {delays['p50']}  P95 {delays['p95']}  "
              f"(n={delays['n']}; add judge latency for wall-clock)")
    print(f"\nsummary: {out}")
    return 0


def video_duration_s(clip: Path) -> float:
    capture = cv2.VideoCapture(str(clip))
    fps, frames = capture.get(cv2.CAP_PROP_FPS), capture.get(cv2.CAP_PROP_FRAME_COUNT)
    capture.release()
    return round(frames / fps, 2) if fps > 0 else 0.0


def by_scene(rows: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["scene"]].append(row)
    return dict(sorted(groups.items()))


def summarize(rows: list[dict]) -> dict:
    """Clip-level counts, precision, recall, false alerts per hour and alert delay. Unlabeled clips add nothing."""
    totals: dict = {k: sum(r["outcome"] == k for r in rows) for k in ("TP", "FN", "FP", "TN")}
    totals["unlabeled"] = sum(r["outcome"] == "-" for r in rows)
    tp, fn, fp = totals["TP"], totals["FN"], totals["FP"]
    totals["precision"] = {"value": round(tp / (tp + fp), 3) if tp + fp else None, "n": tp + fp,
                           "ci95": wilson_interval(tp, tp + fp)}
    totals["recall"] = {"value": round(tp / (tp + fn), 3) if tp + fn else None, "n": tp + fn,
                        "ci95": wilson_interval(tp, tp + fn)}
    hours = sum(r["duration_s"] for r in rows if r["outcome"] != "-") / 3600
    false_alerts = sum(r["false_alerts"] for r in rows)
    totals["false_alerts"] = {"count": false_alerts, "hours": round(hours, 3),
                              "per_hour": round(false_alerts / hours, 1) if hours else None}
    delays = [r["alert_delay_s"] for r in rows if r["alert_delay_s"] is not None]
    totals["alert_delay_s"] = {"n": len(delays), "p50": _pct(delays, 50), "p95": _pct(delays, 95)}
    return totals


def report_lines(name: str, t: dict) -> list[str]:
    def rate(m: dict) -> str:
        return f"{m['value']} (n={m['n']}, 95% CI {m['ci95'][0]}-{m['ci95'][1]})" if m["n"] else "- (n=0)"

    pos, neg = t["TP"] + t["FN"], t["FP"] + t["TN"]
    unlabeled = f"  unlabeled {t['unlabeled']}" if t["unlabeled"] else ""
    return [f"[{name}] caught {t['TP']}/{pos}  missed {t['FN']}/{pos}  false-alert clips {t['FP']}/{neg}{unlabeled}",
            f"  precision {rate(t['precision'])}  recall {rate(t['recall'])}",
            f"  false alerts {t['false_alerts']['count']} in {t['false_alerts']['hours']} h "
            f"({t['false_alerts']['per_hour']}/h)"]


def first_positive_start(entry: dict) -> float | None:
    """When chewing starts in the labels (earliest positive segment), or None."""
    starts = [s["start_s"] for s in entry.get("segments", []) if s["label"] == "positive"]
    return min(starts) if starts else None


def _pct(values: list[float], q: int) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return round(values[0], 2)
    return round(statistics.quantiles(values, n=100, method="inclusive")[q - 1], 2)


if __name__ == "__main__":
    raise SystemExit(main())
