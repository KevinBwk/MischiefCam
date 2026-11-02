# Vendored from ByteTrack (https://github.com/ifzhang/ByteTrack), MIT License,
# Copyright (c) 2021 Yifu Zhang. Full license text: see LICENSE in this directory.
#
# Modified from yolox/tracker/matching.py:
#   - cython_bbox.bbox_overlaps replaced by a numpy IoU implementation.
#   - Removed unused functions (merge_matches, v_iou_distance, embedding_distance,
#     gate_cost_matrix, fuse_motion, fuse_iou) and the cv2 / cdist / time imports.
#   - lap.lapjv uses the lap 0.5 API: lapjv(cost, extend_cost=True, cost_limit=thresh).
#   - np.float (removed in NumPy >= 1.24) replaced by float.
"""Cost matrices and linear assignment for ByteTrack."""
import lap
import numpy as np


def linear_assignment(cost_matrix, thresh):
    """Return (matches (K, 2) int array, unmatched rows, unmatched cols)."""
    if cost_matrix.size == 0:
        return (
            np.empty((0, 2), dtype=int),
            tuple(range(cost_matrix.shape[0])),
            tuple(range(cost_matrix.shape[1])),
        )
    # lap 0.5: returns (total_cost, x, y); x[i] = column of row i or -1, y[j] = row of col j or -1.
    _, x, y = lap.lapjv(cost_matrix, extend_cost=True, cost_limit=thresh)
    matches = np.asarray([[ix, mx] for ix, mx in enumerate(x) if mx >= 0], dtype=int).reshape(-1, 2)
    unmatched_a = np.where(x < 0)[0]
    unmatched_b = np.where(y < 0)[0]
    return matches, unmatched_a, unmatched_b


def ious(atlbrs, btlbrs):
    """Pairwise IoU of two lists/arrays of (x1, y1, x2, y2) boxes -> (len(a), len(b))."""
    a = np.asarray(atlbrs, dtype=float).reshape(-1, 4)
    b = np.asarray(btlbrs, dtype=float).reshape(-1, 4)
    out = np.zeros((len(a), len(b)), dtype=float)
    if out.size == 0:
        return out
    iw = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    ih = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    np.divide(inter, union, out=out, where=union > 0)
    return out


def iou_distance(atracks, btracks):
    """1 - IoU between the current boxes (``.tlbr``) of two track lists."""
    atlbrs = [t.tlbr for t in atracks]
    btlbrs = [t.tlbr for t in btracks]
    return 1 - ious(atlbrs, btlbrs)


def fuse_score(cost_matrix, detections):
    """Multiply IoU similarity by detection score, return as a cost."""
    if cost_matrix.size == 0:
        return cost_matrix
    iou_sim = 1 - cost_matrix
    det_scores = np.array([det.score for det in detections])
    det_scores = np.expand_dims(det_scores, axis=0).repeat(cost_matrix.shape[0], axis=0)
    return 1 - iou_sim * det_scores
