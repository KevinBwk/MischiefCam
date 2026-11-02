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
