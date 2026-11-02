import numpy as np

from core.bytetrack import BYTETracker


def box(cx, cy, w=60.0, h=100.0, s=0.9):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, s]


def frame(*boxes):
    return np.array(boxes, dtype=float).reshape(-1, 5)


def test_two_moving_boxes_keep_ids():
    t = BYTETracker()
    ids = {}
    for f in range(40):
        out = t.update(frame(box(100 + 5 * f, 200), box(600 - 4 * f, 400)))
        assert len(out) == 2
        for tr in out:
            cx = (tr.xyxy[0] + tr.xyxy[2]) / 2
            key = "a" if cx < 350 else "b"
            ids.setdefault(key, tr.track_id)
            assert tr.track_id == ids[key]
    assert ids["a"] != ids["b"]


def _run_gap(gap):
    t = BYTETracker()
    first = None
    for f in range(5):
        out = t.update(frame(box(300, 300)))
        first = out[0].track_id
    for _ in range(gap):
        assert t.update(np.zeros((0, 5))) == []
    out = t.update(frame(box(300, 300)))
    # a re-found lost track is Tracked+activated immediately; a brand new one needs a 2nd frame
    out = t.update(frame(box(300, 300)))
    assert len(out) == 1
    return first, out[0].track_id


def test_reappear_within_buffer_keeps_id():
    first, now = _run_gap(10)
    assert now == first


def test_reappear_after_buffer_gets_new_id():
    first, now = _run_gap(31 + 5)
    assert now != first


def test_mid_score_detection_cannot_start_track():
    t = BYTETracker()
    for _ in range(5):
        assert t.update(frame(box(300, 300, s=0.2))) == []
    assert t.tracked_stracks == []


def test_mid_score_detection_continues_existing_track():
    t = BYTETracker()
    for _ in range(3):
        out = t.update(frame(box(300, 300, s=0.9)))
    tid = out[0].track_id
    out = t.update(frame(box(300, 300, s=0.15)))
    assert [o.track_id for o in out] == [tid]
    assert abs(out[0].score - 0.15) < 1e-9


def test_below_low_thresh_ignored():
    t = BYTETracker()
    for _ in range(3):
        out = t.update(frame(box(300, 300, s=0.9)))
    out = t.update(frame(box(300, 300, s=0.05)))
    assert out == []


def test_empty_input():
    t = BYTETracker()
    assert t.update(np.zeros((0, 5))) == []
    assert t.update(np.zeros((0, 5), dtype=np.float32)) == []
    assert t.update(frame(box(100, 100))) == []  # not frame 1: needs a second hit
    assert len(t.update(frame(box(100, 100)))) == 1
    assert t.update(np.zeros((0, 5))) == []


def test_new_track_needs_confirmation_after_first_frame():
    t = BYTETracker()
    assert len(t.update(frame(box(100, 100)))) == 1  # frame 1 activates immediately
    t = BYTETracker()
    t.update(np.zeros((0, 5)))
    assert t.update(frame(box(100, 100))) == []
    assert len(t.update(frame(box(100, 100)))) == 1


def test_reset_restarts_ids_at_one():
    t = BYTETracker()
    for _ in range(3):
        out = t.update(frame(box(100, 100), box(500, 500)))
    assert sorted(o.track_id for o in out) == [1, 2]
    t.reset()
    out = t.update(frame(box(100, 100)))
    assert [o.track_id for o in out] == [1]
    # independent instances do not share counters
    assert [o.track_id for o in BYTETracker().update(frame(box(1, 1)))] == [1]


def test_det_index_points_to_input_row():
    t = BYTETracker()
    a, b = box(100, 100), box(500, 500)
    t.update(frame(a, b))
    # shuffle order, add a junk low-score row first and a below-low row
    dets = frame(box(900, 900, s=0.05), box(505, 505), box(105, 105))
    out = t.update(dets)
    by_id = {o.track_id: o for o in out}
    assert len(by_id) == 2
    assert by_id[1].det_index == 2
    assert by_id[2].det_index == 1
    for o in out:
        assert isinstance(o.track_id, int) and isinstance(o.det_index, int)
        assert len(o.xyxy) == 4 and all(isinstance(v, float) for v in o.xyxy)
        row = dets[o.det_index]
        assert abs(o.xyxy[0] - row[0]) < 20 and abs(o.score - row[4]) < 1e-9


def test_degenerate_boxes_dropped():
    t = BYTETracker()
    assert t.update(frame([10, 10, 10, 50, 0.9], [10, 10, 50, 10, 0.9])) == []
