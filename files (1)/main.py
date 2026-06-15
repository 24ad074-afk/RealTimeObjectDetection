"""
main.py - Real-Time Object Detection and Tracking with YOLOv8 + ByteTrack
==========================================================================
This is the main entry point for the project.
It reads video (webcam or file), runs YOLO detection, applies ByteTrack,
and displays the result with bounding boxes + tracking IDs.
"""

import cv2                        # OpenCV: for reading/displaying video
import argparse                   # For command-line arguments
from detector import ObjectDetector
from tracker import ObjectTracker
from utils import draw_boxes, print_stats

def parse_args():
    """
    parse_args() reads command-line options when you run the script.
    Example: python main.py --source 0          (webcam)
             python main.py --source video.mp4  (video file)
    """
    parser = argparse.ArgumentParser(description="YOLOv8 + ByteTrack Object Tracking")
    parser.add_argument("--source",     default="0",         help="Video source: 0 for webcam, or path to video file")
    parser.add_argument("--model",      default="yolov8n.pt",help="YOLOv8 model file (yolov8n.pt is the smallest/fastest)")
    parser.add_argument("--conf",       type=float, default=0.4, help="Confidence threshold (0.0 to 1.0)")
    parser.add_argument("--show-fps",   action="store_true", help="Show FPS counter on screen")
    return parser.parse_args()


def open_video_source(source_str):
    """
    Opens either a webcam or a video file.
    If source is a digit (like "0"), it opens that webcam index.
    Otherwise, it treats the string as a file path.
    """
    if source_str.isdigit():
        print(f"[INFO] Opening webcam index {source_str} ...")
        cap = cv2.VideoCapture(int(source_str))
    else:
        print(f"[INFO] Opening video file: {source_str} ...")
        cap = cv2.VideoCapture(source_str)

    if not cap.isOpened():
        raise IOError(f"Cannot open video source: {source_str}")
    return cap


def main():
    args = parse_args()

    # ── Step 1: Open video source (webcam or file) ──────────────────────────
    cap = open_video_source(args.source)

    # ── Step 2: Load YOLOv8 detector ────────────────────────────────────────
    print(f"[INFO] Loading YOLOv8 model: {args.model}")
    detector = ObjectDetector(model_path=args.model, conf_threshold=args.conf)

    # ── Step 3: Create ByteTrack tracker ────────────────────────────────────
    tracker = ObjectTracker()

    print("[INFO] Starting detection loop. Press 'q' to quit.")
    frame_count  = 0
    total_tracks = 0

    while True:
        ret, frame = cap.read()          # Read one frame from the video
        if not ret:
            print("[INFO] End of video stream.")
            break

        frame_count += 1

        # ── Step 4: Detect objects in current frame ──────────────────────
        # detections is a list of dicts:
        #   { "bbox": [x1,y1,x2,y2], "conf": float, "class_id": int, "label": str }
        detections = detector.detect(frame)

        # ── Step 5: Update tracker with new detections ───────────────────
        # tracks is a list of dicts:
        #   { "track_id": int, "bbox": [x1,y1,x2,y2], "label": str, "conf": float }
        tracks = tracker.update(detections, frame)
        total_tracks = max(total_tracks, len(tracks))

        # ── Step 6: Draw bounding boxes and labels on frame ──────────────
        frame = draw_boxes(frame, tracks, show_fps=args.show_fps, frame_count=frame_count)

        # ── Step 7: Show the frame in a window ───────────────────────────
        cv2.imshow("YOLOv8 + ByteTrack | Press Q to quit", frame)

        # ── Exit when 'q' is pressed ─────────────────────────────────────
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[INFO] Quit key pressed.")
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print_stats(frame_count, total_tracks)


if __name__ == "__main__":
    main()
