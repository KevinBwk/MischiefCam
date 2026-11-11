import json

import pytest

from core.dataset_prune import remove_clip
from core.label_tool import LabelState


def _dataset(tmp_path):
    ds = tmp_path / "stage2"
    (ds / "roomA").mkdir(parents=True)
    for n in ("a_chew_01", "a_sit_01"):
        (ds / "roomA" / f"{n}.mp4").write_bytes(b"x")
    manifest = ds / "manifest.json"
    manifest.write_text(json.dumps([{"file": "roomA/a_chew_01.mp4"}, {"file": "roomA/a_sit_01.mp4"}]), encoding="utf-8")
    return ds, manifest


def test_remove_clip_moves_video_and_entry(tmp_path):
    ds, manifest = _dataset(tmp_path)
    removed = tmp_path / "stage2_removed"
    entry = remove_clip(manifest, removed, "roomA/a_sit_01.mp4", "broken body")
    assert entry["removed_reason"] == "broken body"
    assert [e["file"] for e in json.loads(manifest.read_text(encoding="utf-8"))] == ["roomA/a_chew_01.mp4"]
    assert not (ds / "roomA/a_sit_01.mp4").exists() and (removed / "roomA/a_sit_01.mp4").exists()
    assert json.loads((removed / "manifest.json").read_text(encoding="utf-8"))[0]["file"] == "roomA/a_sit_01.mp4"
    with pytest.raises(KeyError):
        remove_clip(manifest, removed, "roomA/a_sit_01.mp4", "again")


def test_label_tool_unusable_uses_the_key_and_drops_the_label(tmp_path):
    ds, manifest = _dataset(tmp_path)
    shown = tmp_path / "blind"
    shown.mkdir()
    (shown / "c001.mp4").write_bytes(b"x")
    (shown / "c002.mp4").write_bytes(b"x")
    key = tmp_path / "key.json"
    key.write_text(json.dumps({"c001.mp4": "roomA/a_chew_01.mp4", "c002.mp4": "roomA/a_sit_01.mp4"}), encoding="utf-8")
    labels = tmp_path / "labels.json"
    state = LabelState(shown, labels, None, None, manifest, tmp_path / "removed", key)
    state.save_clip(1, {"segments": [{"start_s": 0, "end_s": 1, "label": "negative"}]})
    rec = state.mark_unusable(1, "dog melts")
    assert rec["removed_from_manifest"] is True
    assert [e["file"] for e in json.loads(manifest.read_text(encoding="utf-8"))] == ["roomA/a_chew_01.mp4"]
    saved = json.loads(labels.read_text(encoding="utf-8"))
    assert "c002.mp4" not in saved["clips"] and saved["unusable"]["c002.mp4"]["reason"] == "dog melts"
    assert [c["unusable"] for c in state.listing()] == [None, "dog melts"]
