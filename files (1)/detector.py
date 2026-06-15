"""
detector.py - YOLOv8 Object Detection Wrapper
===============================================
This file wraps the Ultralytics YOLOv8 model.
It takes a frame (image) and returns a clean list of detected objects.
"""

from ultralytics import YOLO   # Ultralytics YOLOv8 library


class ObjectDetector:
    """
    ObjectDetector loads a YOLOv8 model and runs inference on video frames.

    Usage:
        detector = ObjectDetector("yolov8n.pt", conf_threshold=0.4)
        detections = detector.detect(frame)
    """

    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.4):
        """
        __init__ is called when you create an ObjectDetector object.

        Parameters:
        -----------
        model_path     : Path to the YOLOv8 weights file.
                         "yolov8n.pt" = nano (fastest, least accurate)
                         "yolov8s.pt" = small
                         "yolov8m.pt" = medium
                         "yolov8l.pt" = large
                         "yolov8x.pt" = extra-large (slowest, most accurate)
                         The file is auto-downloaded on first run if missing.
        conf_threshold : Minimum confidence score (0-1) to keep a detection.
                         Lower value → more detections (including false positives).
                         Higher value → fewer but more confident detections.
        """
        print(f"[Detector] Loading model: {model_path}")
        self.model          = YOLO(model_path)   # Load model weights
        self.conf_threshold = conf_threshold
        self.class_names    = self.model.names   # Dict: {0: 'person', 1: 'bicycle', ...}
        print(f"[Detector] Model loaded. Classes available: {len(self.class_names)}")

    def detect(self, frame) -> list[dict]:
        """
        detect() runs YOLOv8 on a single frame and returns detections.

        Parameters:
        -----------
        frame : A NumPy array (BGR image from OpenCV).

        Returns:
        --------
        A list of detection dicts, each containing:
            - bbox     : [x1, y1, x2, y2]  (top-left and bottom-right corners)
            - conf     : float              (confidence score, e.g. 0.87)
            - class_id : int                (class index, e.g. 0 for 'person')
            - label    : str                (class name, e.g. 'person')
        """
        # Run inference. verbose=False suppresses per-frame console output.
        results = self.model(frame, verbose=False)[0]

        detections = []

        # results.boxes contains all detected bounding boxes
        for box in results.boxes:
            conf = float(box.conf[0])          # Confidence score

            # Skip if below our threshold
            if conf < self.conf_threshold:
                continue

            # Get bounding box coordinates as integers
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            class_id = int(box.cls[0])         # Numeric class ID
            label    = self.class_names.get(class_id, f"class_{class_id}")

            detections.append({
                "bbox":     [x1, y1, x2, y2],
                "conf":     conf,
                "class_id": class_id,
                "label":    label,
            })

        return detections
