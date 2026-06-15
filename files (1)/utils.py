"""
utils.py - Drawing and Display Utilities
=========================================
Contains helper functions for:
  - Drawing bounding boxes with track IDs and labels
  - Showing FPS counter
  - Printing end-of-session statistics
"""

import cv2
import time


# ── Colour palette ────────────────────────────────────────────────────────────
# We assign a different colour to each track ID so they are easy to tell apart.
# Using modulo means colours repeat after 20 tracks, which is fine in practice.
COLORS = [
    (255,  56,  56), (255, 157,  51), (255, 221,  51), ( 99, 255,  51),
    ( 51, 255, 140), ( 51, 255, 255), ( 51, 153, 255), ( 51,  56, 255),
    (153,  51, 255), (255,  51, 221), (255, 100, 100), (100, 255, 100),
    (100, 100, 255), (255, 200,   0), (  0, 255, 200), (200,   0, 255),
    (255,   0, 100), (  0, 200, 255), (200, 255,   0), (  0, 100, 255),
]

# Track timing for FPS calculation
_fps_start  = time.time()
_fps_frames = 0
_fps_value  = 0.0


def draw_boxes(frame, tracks: list[dict], show_fps: bool = False,
               frame_count: int = 0):
    """
    draw_boxes() overlays bounding boxes and labels on the video frame.

    For each track it draws:
      ┌──────────────────────┐
      │ person #3  conf:0.91 │  ← label bar above the box
      └──────────────────────┘
      (bounding box in track colour)

    Parameters:
    -----------
    frame       : OpenCV BGR image (NumPy array)
    tracks      : List of track dicts from ObjectTracker.update()
    show_fps    : Whether to draw FPS in top-left corner
    frame_count : Current frame number (used for FPS timing)

    Returns:
    --------
    Annotated frame (same array, modified in-place)
    """
    global _fps_start, _fps_frames, _fps_value

    for track in tracks:
        track_id = track["track_id"]
        x1, y1, x2, y2 = track["bbox"]
        label    = track["label"]
        conf     = track["conf"]

        # Pick a consistent colour for this track ID
        colour = COLORS[track_id % len(COLORS)]

        # ── Draw the bounding box ────────────────────────────────────────
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, thickness=2)

        # ── Build the label string ───────────────────────────────────────
        text = f"{label} #{track_id}  {conf:.2f}"

        # Measure text size so we can draw a filled background rectangle
        font       = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness  = 1
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

        # Background rectangle sits above the bounding box
        bg_y1 = max(0, y1 - th - baseline - 6)
        bg_y2 = y1
        cv2.rectangle(frame, (x1, bg_y1), (x1 + tw + 4, bg_y2), colour, -1)

        # White text on the coloured background
        cv2.putText(frame, text,
                    (x1 + 2, y1 - baseline - 2),
                    font, font_scale,
                    (255, 255, 255),   # white text
                    thickness, cv2.LINE_AA)

    # ── FPS counter ──────────────────────────────────────────────────────────
    if show_fps:
        _fps_frames += 1
        elapsed = time.time() - _fps_start
        if elapsed >= 1.0:                       # Update every second
            _fps_value  = _fps_frames / elapsed
            _fps_frames = 0
            _fps_start  = time.time()

        fps_text = f"FPS: {_fps_value:.1f}"
        cv2.putText(frame, fps_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 255, 0), 2, cv2.LINE_AA)

    # ── Object count ─────────────────────────────────────────────────────────
    count_text = f"Objects: {len(tracks)}"
    cv2.putText(frame, count_text, (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 255, 0), 2, cv2.LINE_AA)

    return frame


def print_stats(frame_count: int, max_tracks: int):
    """
    print_stats() shows a summary in the terminal when the session ends.

    Parameters:
    -----------
    frame_count : Total frames processed
    max_tracks  : Maximum simultaneous tracks seen at once
    """
    print("\n" + "=" * 50)
    print("  SESSION SUMMARY")
    print("=" * 50)
    print(f"  Frames processed : {frame_count}")
    print(f"  Max simultaneous : {max_tracks} object(s) tracked at once")
    print("=" * 50)
