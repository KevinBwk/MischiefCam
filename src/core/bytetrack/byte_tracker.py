# Vendored from ByteTrack (https://github.com/ifzhang/ByteTrack), MIT License,
# Copyright (c) 2021 Yifu Zhang. Full license text: see LICENSE in this directory.
#
# Modified from yolox/tracker/byte_tracker.py:
#   - Removed torch / yolox imports, the (img_info, img_size) rescaling, the 6-column
#     detection format, and the mot20 flag. Input is an (N, 5) array: x1, y1, x2, y2, score.
#   - Thresholds follow Ultralytics bytetrack.yaml semantics: track_high_thresh (first
#     association, score >= high), track_low_thresh (second association, low < score < high),
#     new_track_thresh (a track may only start from an unmatched detection scoring >= this),
#     fuse_score (bool), match_thresh. The original's det_thresh = track_thresh + 0.1 is gone.
#   - max time lost = track_buffer frames (no frame_rate / 30 scaling).
#   - Track IDs are issued per tracker instance, starting at 1 after reset() (the original
#     used the global BaseTrack._count).
#   - Detections with non-positive width/height or non-finite values are dropped (they would
#     break the Kalman aspect-ratio division), as Ultralytics does.
#   - Tracks expose track_id, score, xyxy and det_index (row of the matched input detection).
#   - np.float (removed in NumPy >= 1.24) replaced by float.
#   - Removed-track bookkeeping mirrors Ultralytics (list capped at 1000 entries).
#
# Note: kalman_filter.py is NOT taken from ByteTrack. It is an independent implementation of a
# constant-velocity Kalman filter using the parameters from Wojke et al., 2017 (paper), so the
# ByteTrack MIT notice above does not apply to that file.
"""ByteTrack multi-object tracker (numpy / scipy / lap only)."""
import sys

import numpy as np

from . import matching
from .basetrack import BaseTrack, TrackState
from .kalman_filter import KalmanFilter

_REMOVED_BUFFER = 1000


class Track(BaseTrack):
    shared_kalman = KalmanFilter()

    def __init__(self, tlwh, score, det_index=-1):
        super().__init__()
        self._tlwh = np.asarray(tlwh, dtype=float)
        self.kalman_filter = None
        self.mean, self.covariance = None, None
        self.is_activated = False
        self.score = float(score)
        self.tracklet_len = 0
        self.det_index = int(det_index)

    @staticmethod
    def multi_predict(stracks):
        if len(stracks) > 0:
            multi_mean = np.asarray([st.mean.copy() for st in stracks])
            multi_covariance = np.asarray([st.covariance for st in stracks])
            for i, st in enumerate(stracks):
                if st.state != TrackState.Tracked:
                    multi_mean[i][7] = 0
            multi_mean, multi_covariance = Track.shared_kalman.multi_predict(multi_mean, multi_covariance)
            for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
                stracks[i].mean = mean
                stracks[i].covariance = cov

    def activate(self, kalman_filter, frame_id, track_id):
        """Start a new tracklet. Only frame 1 tracks are confirmed immediately."""
        self.kalman_filter = kalman_filter
        self.track_id = track_id
        self.mean, self.covariance = self.kalman_filter.initiate(self.tlwh_to_xyah(self._tlwh))
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new_track, frame_id):
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_track.tlwh)
        )
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        self.score = new_track.score
        self.det_index = new_track.det_index

    def update(self, new_track, frame_id):
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_track.tlwh)
        )
        self.state = TrackState.Tracked
        self.is_activated = True
        self.score = new_track.score
        self.det_index = new_track.det_index

    @property
    def tlwh(self):
        """(top left x, top left y, width, height) from the Kalman state (or raw box if none yet)."""
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]
        ret[:2] -= ret[2:] / 2
        return ret

    @property
    def tlbr(self):
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    @property
    def xyxy(self):
        """Kalman-state box (x1, y1, x2, y2), same semantics as Ultralytics STrack.xyxy."""
        x1, y1, x2, y2 = self.tlbr.tolist()
        return (x1, y1, x2, y2)

    @staticmethod
    def tlwh_to_xyah(tlwh):
        ret = np.asarray(tlwh, dtype=float).copy()
        ret[:2] += ret[2:] / 2
        ret[2] /= ret[3]
        return ret

    @staticmethod
    def tlbr_to_tlwh(tlbr):
        ret = np.asarray(tlbr, dtype=float).copy()
        ret[2:] -= ret[:2]
        return ret

    def __repr__(self):
        return "OT_{}_({}-{})".format(self.track_id, self.start_frame, self.end_frame)


class BYTETracker:
    def __init__(self, track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.25,
                 track_buffer=30, match_thresh=0.8, fuse_score=True):
        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.new_track_thresh = new_track_thresh
        self.track_buffer = track_buffer
        self.match_thresh = match_thresh
        self.fuse_score = fuse_score
        self.max_frames_lost = track_buffer
        self.reset()

    def reset(self):
        self.tracked_stracks = []  # type: list[Track]
        self.lost_stracks = []  # type: list[Track]
        self.removed_stracks = []  # type: list[Track]
        self.frame_id = 0
        self.kalman_filter = KalmanFilter()
        self._ids = iter(range(1, sys.maxsize))

    def _dists(self, tracks, detections):
        dists = matching.iou_distance(tracks, detections)
        if self.fuse_score:
            dists = matching.fuse_score(dists, detections)
        return dists

    def update(self, dets):
        """dets: (N, 5) float array of x1, y1, x2, y2, score (pixels); N may be 0.

        Returns the activated tracks in Tracked state for this frame.
        """
        dets = np.asarray(dets, dtype=float).reshape(-1, 5) if np.size(dets) else np.zeros((0, 5))
        self.frame_id += 1
        activated_stracks, refind_stracks, lost_stracks, removed_stracks = [], [], [], []

        boxes, scores = dets[:, :4], dets[:, 4]
        wh = boxes[:, 2:4] - boxes[:, 0:2]
        valid = np.isfinite(dets).all(axis=1) & (wh[:, 0] > 0) & (wh[:, 1] > 0)
        high = valid & (scores >= self.track_high_thresh)
        low = valid & (scores > self.track_low_thresh) & (scores < self.track_high_thresh)

        def make(mask):
            return [Track(Track.tlbr_to_tlwh(boxes[i]), scores[i], i) for i in np.flatnonzero(mask)]

        detections = make(high)
        detections_second = make(low)

        # Split into unconfirmed (started last frame, not yet re-matched) and confirmed tracks.
        unconfirmed, tracked_stracks = [], []
        for track in self.tracked_stracks:
            (tracked_stracks if track.is_activated else unconfirmed).append(track)

        # Step 2: first association with high-score detections.
        strack_pool = joint_stracks(tracked_stracks, self.lost_stracks)
        Track.multi_predict(strack_pool)
        dists = self._dists(strack_pool, detections)
        matches, u_track, u_detection = matching.linear_assignment(dists, thresh=self.match_thresh)
        for itracked, idet in matches:
            track, det = strack_pool[itracked], detections[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:
                track.re_activate(det, self.frame_id)
                refind_stracks.append(track)

        # Step 3: second association, remaining Tracked tracks vs low-score detections (IoU only).
        r_tracked = [strack_pool[i] for i in u_track if strack_pool[i].state == TrackState.Tracked]
        if r_tracked and detections_second:
            dists = matching.iou_distance(r_tracked, detections_second)
            matches, u_track2, _ = matching.linear_assignment(dists, thresh=0.5)
            for itracked, idet in matches:
                track, det = r_tracked[itracked], detections_second[idet]
                if track.state == TrackState.Tracked:
                    track.update(det, self.frame_id)
                    activated_stracks.append(track)
                else:
                    track.re_activate(det, self.frame_id)
                    refind_stracks.append(track)
        else:
            u_track2 = list(range(len(r_tracked)))
        for it in u_track2:
            track = r_tracked[it]
            if track.state != TrackState.Lost:
                track.mark_lost()
                lost_stracks.append(track)

        # Unconfirmed tracks (usually only one frame old) vs leftover high-score detections.
        detections = [detections[i] for i in u_detection]
        if unconfirmed:
            dists = self._dists(unconfirmed, detections)
            matches, u_unconfirmed, u_detection = matching.linear_assignment(dists, thresh=0.7)
            for itracked, idet in matches:
                unconfirmed[itracked].update(detections[idet], self.frame_id)
                activated_stracks.append(unconfirmed[itracked])
            for it in u_unconfirmed:
                track = unconfirmed[it]
                track.mark_removed()
                removed_stracks.append(track)
        else:
            u_detection = list(range(len(detections)))

        # Step 4: new tracks from unmatched, sufficiently confident detections.
        for inew in u_detection:
            track = detections[inew]
            if track.score < self.new_track_thresh:
                continue
            track.activate(self.kalman_filter, self.frame_id, next(self._ids))
            activated_stracks.append(track)

        # Step 5: drop lost tracks that have been gone for more than track_buffer frames.
        for track in self.lost_stracks:
            if self.frame_id - track.end_frame > self.max_frames_lost:
                track.mark_removed()
                removed_stracks.append(track)

        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = joint_stracks(self.tracked_stracks, activated_stracks)
        self.tracked_stracks = joint_stracks(self.tracked_stracks, refind_stracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.removed_stracks)
        self.tracked_stracks, self.lost_stracks = remove_duplicate_stracks(self.tracked_stracks, self.lost_stracks)
        self.removed_stracks.extend(removed_stracks)
        if len(self.removed_stracks) > _REMOVED_BUFFER:
            self.removed_stracks = self.removed_stracks[-_REMOVED_BUFFER:]

        return [t for t in self.tracked_stracks if t.is_activated]


def joint_stracks(tlista, tlistb):
    ids = {t.track_id for t in tlista}
    return list(tlista) + [t for t in tlistb if t.track_id not in ids]


def sub_stracks(tlista, tlistb):
    ids = {t.track_id for t in tlistb}
    return [t for t in tlista if t.track_id not in ids]


def remove_duplicate_stracks(stracksa, stracksb, dup_thresh=0.15):
    pdist = matching.iou_distance(stracksa, stracksb)
    dupa, dupb = set(), set()
    for p, q in zip(*np.where(pdist < dup_thresh)):
        timep = stracksa[p].frame_id - stracksa[p].start_frame
        timeq = stracksb[q].frame_id - stracksb[q].start_frame
        if timep > timeq:
            dupb.add(q)
        else:
            dupa.add(p)
    resa = [t for i, t in enumerate(stracksa) if i not in dupa]
    resb = [t for i, t in enumerate(stracksb) if i not in dupb]
    return resa, resb
