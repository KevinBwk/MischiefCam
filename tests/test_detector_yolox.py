import numpy as np
import pytest

from core.detector import COCO80, decode_yolox, letterbox, make_detector, nms_per_class


def test_coco80_order():
    assert len(COCO80) == 80 and COCO80[16] == "dog" and COCO80[57] == "couch"


def test_letterbox_pads_bottom_right():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    out, r = letterbox(img, 64)
    assert out.shape == (64, 64, 3) and r == pytest.approx(0.32)
    assert (out[:32] == 0).all() and (out[32:] == 114).all()


def test_decode_grid_offsets_and_strides():
    raw = np.zeros((8400, 85), dtype=np.float32)  # 80x80 + 40x40 + 20x20 anchors at 640 px
    raw[0, :4] = [0.5, 0.5, np.log(2.0), np.log(4.0)]  # stride 8, cell (0, 0)
    raw[6400 + 41, :4] = [0.0, 0.0, 0.0, 0.0]          # stride 16, cell (x=1, y=1)
    out = decode_yolox(raw)
    assert out[0, :4] == pytest.approx([4 - 8, 4 - 16, 4 + 8, 4 + 16])  # centre 4, w 16, h 32
    assert out[6400 + 41, :4] == pytest.approx([16 - 8, 16 - 8, 16 + 8, 16 + 8])
    with pytest.raises(ValueError):
        decode_yolox(raw[:100])


def test_nms_is_per_class():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [0, 0, 10, 10]], dtype=float)
    keep = nms_per_class(boxes, np.array([0.9, 0.8, 0.7]), np.array([16, 16, 57]), 0.5)
    assert sorted(keep.tolist()) == [0, 2]  # the overlapping dog is dropped, the couch is kept


def test_unknown_backend():
    with pytest.raises(ValueError):
        make_detector({"backend": "nope", "target_classes": ["dog"]})


def test_tile_windows_cover_the_frame_with_overlap():
    from core.detector import tile_windows

    wins = tile_windows(832, 480, 2, 1, 0.2)
    assert len(wins) == 2 and wins[0][0] == 0 and wins[-1][2] == 832
    assert all(w[1] == 0 and w[3] == 480 for w in wins)
    assert wins[1][0] < wins[0][2]  # the two tiles overlap
    assert len(tile_windows(832, 480, 2, 2)) == 4
    assert tile_windows(832, 480, 1, 1) == [(0, 0, 832, 480)]


def test_tiled_boxes_shift_tile_boxes_and_merge_duplicates():
    from core.detector import tiled_boxes

    img = np.zeros((40, 100, 3), np.uint8)
    img[10:20, 60:70] = 255  # the "dog"

    def run_one(crop):  # finds the bright patch in crop coordinates; sure of it only in a tile (crop < 100 px)
        ys, xs = np.nonzero(crop[..., 0])
        if not len(xs):
            return np.zeros((0, 4), np.float32), np.zeros(0), np.zeros(0, int)
        box = np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], np.float32)
        return box, np.array([0.3 if crop.shape[1] == 100 else 0.8]), np.array([16])

    b, s, c = tiled_boxes(run_one, img, None, 0.2, 0.65)
    assert s.tolist() == [0.3]  # tiles off: just the single pass
    b, s, c = tiled_boxes(run_one, img, (2, 1), 0.2, 0.65)
    assert len(s) == 1 and s[0] == pytest.approx(0.8)  # duplicates collapse into the strongest box
    assert b[0].tolist() == pytest.approx([60, 10, 70, 20])  # tile box shifted back to frame pixels


def test_make_detector_rejects_bad_tiles():
    with pytest.raises(ValueError, match="tiles"):
        make_detector({"backend": "yolox", "target_classes": ["dog"], "tiles": [2], "min_score": 0.3,
                       "yolox": {"model": "x", "device": "cpu", "nms_iou": 0.65}})
