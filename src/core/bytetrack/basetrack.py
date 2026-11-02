# Vendored from ByteTrack (https://github.com/ifzhang/ByteTrack), MIT License,
# Copyright (c) 2021 Yifu Zhang. Full license text: see LICENSE in this directory.
#
# Modified from yolox/tracker/basetrack.py:
#   - Dropped unused attributes (history, features, multi-camera location).
#   - The global class variable BaseTrack._count is gone; track IDs are now
#     issued per tracker instance by BYTETracker (see byte_tracker.py).
"""Track state enum and the minimal base track."""


class TrackState:
    New = 0
    Tracked = 1
    Lost = 2
    Removed = 3


class BaseTrack:
    def __init__(self):
        self.track_id = 0
        self.is_activated = False
        self.state = TrackState.New
        self.score = 0.0
        self.start_frame = 0
        self.frame_id = 0

    @property
    def end_frame(self):
        return self.frame_id

    def mark_lost(self):
        self.state = TrackState.Lost

    def mark_removed(self):
        self.state = TrackState.Removed
