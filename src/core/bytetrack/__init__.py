# Vendored from ByteTrack (https://github.com/ifzhang/ByteTrack), MIT License,
# Copyright (c) 2021 Yifu Zhang. See LICENSE in this directory.
# Modified for MischiefCam: numpy/scipy/lap only; Ultralytics-style thresholds; per-instance IDs.
"""Vendored ByteTrack tracker."""
from .byte_tracker import BYTETracker, Track

__all__ = ["BYTETracker", "Track"]
