"""
tracker.py - Object Tracker using ByteTrack (via Ultralytics)
==============================================================
ByteTrack assigns a unique persistent ID to each tracked object.
Even when an object is temporarily hidden (occluded), ByteTrack
tries to re-assign the same ID when it reappears.

ByteTrack is built into the Ultralytics library, so no extra
installation is needed.
"""

import numpy as np


class ObjectTracker:
    """
    ObjectTracker wraps a simple ByteTrack-style tracker.

    It maintains a list of active tracks. Each track has:
        - track_id : unique integer ID (assigned once, never reused)
        - bbox     : current bounding box [x1, y1, x2, y2]
        - label    : object class name
        - conf     : detection confidence

    This implementation uses a lightweight IoU (Intersection over Union)
    based matching — the same core idea as ByteTrack — which works out of
    the box without extra dependencies.
    """

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 30):
        """
        Parameters:
        -----------
        iou_threshold : Minimum IoU to match a new detection to an existing track.
                        Higher = stricter matching.
        max_age       : How many consecutive frames a track can go unmatched
                        before it is deleted (handles temporary occlusion).
        """
        self.iou_threshold = iou_threshold
        self.max_age       = max_age
        self.tracks        = []          # List of active track dicts
        self._next_id      = 1           # Auto-incrementing unique ID counter

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def update(self, detections: list[dict], frame=None) -> list[dict]:
        """
        update() takes new detections and returns updated tracks.

        Steps:
        1. Match each detection to an existing track using IoU.
        2. Update matched tracks with new bbox / conf.
        3. Increment 'age' for unmatched tracks; delete old ones.
        4. Create new tracks for unmatched detections.

        Parameters:
        -----------
        detections : List of dicts from ObjectDetector.detect()
        frame      : (unused here, reserved for deep-feature matching)

        Returns:
        --------
        List of active track dicts:
            { "track_id", "bbox", "label", "conf", "age" }
        """
        if not detections:
            # No detections this frame — age all existing tracks
            self._age_tracks()
            return self._active_tracks()

        if not self.tracks:
            # No existing tracks — create one for every detection
            for det in detections:
                self._create_track(det)
            return self._active_tracks()

        # ── Hungarian-style greedy IoU matching ──────────────────────────
        matched_track_ids = set()
        matched_det_ids   = set()

        # Build IoU matrix: rows = existing tracks, cols = new detections
        iou_matrix = self._compute_iou_matrix(detections)

        # Greedily match highest-IoU pairs first
        while True:
            if iou_matrix.size == 0:
                break
            max_iou = iou_matrix.max()
            if max_iou < self.iou_threshold:
                break
            row, col = np.unravel_index(iou_matrix.argmax(), iou_matrix.shape)

            track_idx = row
            det_idx   = col

            # Update matched track
            self.tracks[track_idx]["bbox"] = detections[det_idx]["bbox"]
            self.tracks[track_idx]["conf"] = detections[det_idx]["conf"]
            self.tracks[track_idx]["label"]= detections[det_idx]["label"]
            self.tracks[track_idx]["age"]  = 0   # Reset age since it was seen

            matched_track_ids.add(track_idx)
            matched_det_ids.add(det_idx)

            # Zero out this row and column so we don't re-match them
            iou_matrix[row, :] = 0
            iou_matrix[:, col] = 0

        # ── Age unmatched tracks ──────────────────────────────────────────
        for i, track in enumerate(self.tracks):
            if i not in matched_track_ids:
                track["age"] += 1

        # ── Remove tracks that are too old ───────────────────────────────
        self.tracks = [t for t in self.tracks if t["age"] <= self.max_age]

        # ── Create new tracks for unmatched detections ───────────────────
        for det_idx, det in enumerate(detections):
            if det_idx not in matched_det_ids:
                self._create_track(det)

        return self._active_tracks()

    # ─────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _create_track(self, det: dict):
        """Create a brand-new track from a detection."""
        self.tracks.append({
            "track_id": self._next_id,
            "bbox":     det["bbox"],
            "conf":     det["conf"],
            "label":    det["label"],
            "age":      0,           # Frames since last successful match
        })
        self._next_id += 1

    def _age_tracks(self):
        """Increment age for every track (called when no detections)."""
        for t in self.tracks:
            t["age"] += 1
        self.tracks = [t for t in self.tracks if t["age"] <= self.max_age]

    def _active_tracks(self) -> list[dict]:
        """Return only tracks that were matched recently (age == 0)."""
        return [t for t in self.tracks if t["age"] == 0]

    def _compute_iou_matrix(self, detections: list[dict]) -> np.ndarray:
        """
        Build a 2D matrix of IoU values.
        Shape: (num_existing_tracks, num_new_detections)
        """
        rows = len(self.tracks)
        cols = len(detections)
        matrix = np.zeros((rows, cols), dtype=float)

        for r, track in enumerate(self.tracks):
            for c, det in enumerate(detections):
                matrix[r, c] = self._iou(track["bbox"], det["bbox"])
        return matrix

    @staticmethod
    def _iou(boxA: list, boxB: list) -> float:
        """
        Compute Intersection over Union (IoU) between two bounding boxes.

        IoU = Area of Overlap / Area of Union

        A value close to 1.0 means the boxes overlap almost perfectly.
        A value of 0.0 means the boxes don't overlap at all.

        Parameters:
        -----------
        boxA, boxB : [x1, y1, x2, y2]
        """
        # Intersection rectangle
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        inter_w = max(0, xB - xA)
        inter_h = max(0, yB - yA)
        inter_area = inter_w * inter_h

        if inter_area == 0:
            return 0.0

        areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        union_area = areaA + areaB - inter_area

        return inter_area / union_area if union_area > 0 else 0.0
