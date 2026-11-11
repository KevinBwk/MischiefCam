"""Take a clip out of a manifest-based dataset (data/stage2/manifest.json) without deleting it.

The video moves to `removed_dir/<same relative path>` and its manifest entry moves to
`removed_dir/manifest.json` with the reason and time, so a removal can be undone by moving both back.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path


def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def remove_clip(manifest_path: Path | str, removed_dir: Path | str, rel_file: str, reason: str,
                by: str = "user") -> dict:
    """Move `rel_file` (as written in the manifest's "file" field) out of the dataset. Returns the moved entry.
    Raises KeyError if the manifest has no such clip (for example it was removed already)."""
    manifest_path, removed_dir = Path(manifest_path), Path(removed_dir)
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    hit = [e for e in entries if e.get("file") == rel_file]
    if not hit:
        raise KeyError(f"{rel_file} is not in {manifest_path}")
    entry = dict(hit[0], removed_reason=reason, removed_by=by, removed_at=datetime.now().isoformat(timespec="seconds"))
    src = manifest_path.parent / rel_file
    dst = removed_dir / rel_file
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
    removed_manifest = removed_dir / "manifest.json"
    gone = json.loads(removed_manifest.read_text(encoding="utf-8")) if removed_manifest.exists() else []
    removed_dir.mkdir(parents=True, exist_ok=True)
    _write_json(removed_manifest, gone + [entry])
    _write_json(manifest_path, [e for e in entries if e.get("file") != rel_file])
    return entry
