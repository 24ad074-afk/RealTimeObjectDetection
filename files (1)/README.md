# 🎯 Real-Time Object Detection & Tracking
## YOLOv8 + ByteTrack | Python + OpenCV

---

## 📁 Project Folder Structure

```
yolo_tracker/
│
├── main.py            ← Entry point. Ties everything together.
├── detector.py        ← YOLOv8 wrapper. Detects objects in each frame.
├── tracker.py         ← ByteTrack-style tracker. Assigns persistent IDs.
├── utils.py           ← Drawing helpers (boxes, labels, FPS counter).
├── requirements.txt   ← Python package list.
└── README.md          ← This file.
```

---

## 🛠️ Step-by-Step Installation

### Prerequisites
- Python 3.10 or newer  
- A webcam **or** a `.mp4` / `.avi` video file  
- VS Code installed (https://code.visualstudio.com)

---

### Step 1 — Install Python (if not already installed)
Download from https://www.python.org/downloads/  
✅ During install, check **"Add Python to PATH"**

---

### Step 2 — Open the project in VS Code
```
File → Open Folder → select the yolo_tracker folder
```

---

### Step 3 — Open the VS Code Terminal
```
Terminal → New Terminal   (or Ctrl + ` )
```

---

### Step 4 — Create a virtual environment (recommended)
A virtual environment keeps your project's packages separate from system Python.

```bash
# Create the environment
python -m venv venv

# Activate it  (Windows)
venv\Scripts\activate

# Activate it  (Mac / Linux)
source venv/bin/activate
```
You'll see `(venv)` at the start of your terminal prompt.

---

### Step 5 — Install dependencies
```bash
pip install -r requirements.txt
```
This installs:
| Package | What it does |
|---------|-------------|
| `ultralytics` | YOLOv8 model + ByteTrack (all-in-one) |
| `opencv-python` | Reads webcam/video, draws boxes, shows window |
| `numpy` | Array maths used by the tracker |

> 💡 The first time you run the project, YOLOv8 will automatically
> download the `yolov8n.pt` model weights (~6 MB). You need internet.

---

## ▶️ How to Run

### Using your webcam (default):
```bash
python main.py
```

### Using your webcam with FPS counter:
```bash
python main.py --show-fps
```

### Using a video file:
```bash
python main.py --source path/to/video.mp4
```

### Change confidence threshold (default 0.4):
```bash
python main.py --conf 0.6
```

### Use a larger, more accurate model:
```bash
python main.py --model yolov8s.pt
```

### Press **Q** to quit the window.

---

## 🔍 What Each File Does

### `main.py` — The Director
- Parses your command-line arguments (`--source`, `--model`, etc.)
- Opens the video source (webcam or file)
- Runs the main loop: read frame → detect → track → draw → display
- Prints a summary when you quit

### `detector.py` — The Eyes
- Loads the YOLOv8 model (downloads it if not present)
- Runs the model on each frame
- Returns a clean list of detected objects with their bounding boxes

### `tracker.py` — The Memory
- Keeps track of objects across multiple frames
- Assigns a unique ID (#1, #2, …) to each new object
- Matches new detections to existing tracks using IoU (bounding box overlap)
- Handles temporary disappearances (occlusion) for up to 30 frames

### `utils.py` — The Artist
- Draws coloured bounding boxes
- Draws label bars showing: class name, track ID, confidence score
- Optionally shows FPS and object count
- Prints session statistics at the end

---

## 📊 Sample Output Description

When running, you will see a live window like this:

```
┌─────────────────────────────────────────────────────┐
│  FPS: 28.4                                          │
│                                                     │
│   ┌──────────────────┐                              │
│   │ person #1  0.93  │                              │
│   │                  │                              │
│   │    (red box)     │                              │
│   └──────────────────┘                              │
│                           ┌──────────────────┐      │
│                           │ car #2  0.88     │      │
│                           │                  │      │
│                           │   (blue box)     │      │
│                           └──────────────────┘      │
│                                                     │
│  Objects: 2                                         │
└─────────────────────────────────────────────────────┘
```

- Each tracked object gets a **unique colour** and **ID number**
- The ID **stays the same** as the object moves across frames
- The **confidence score** (e.g. 0.93) shows how certain the model is
- **FPS** (top-left) shows processing speed
- **Object count** (bottom-left) shows how many are currently tracked

---

## 🧠 How It All Works (Beginner Explanation)

```
  Webcam/File
      │
      ▼
  ┌──────────┐    frame (image)    ┌────────────────┐
  │  OpenCV  │ ──────────────────► │  YOLOv8        │
  │  (cap)   │                     │  (detector.py) │
  └──────────┘                     └───────┬────────┘
                                           │
                                  detections list
                                  [{bbox, label, conf}, ...]
                                           │
                                           ▼
                                  ┌────────────────────┐
                                  │  ByteTrack         │
                                  │  (tracker.py)      │
                                  │                    │
                                  │  Match detection   │
                                  │  to existing track │
                                  │  using IoU overlap │
                                  └──────────┬─────────┘
                                             │
                                    tracks list
                                    [{track_id, bbox, label}, ...]
                                             │
                                             ▼
                                  ┌────────────────┐
                                  │  utils.py      │
                                  │  draw_boxes()  │
                                  └───────┬────────┘
                                          │
                                          ▼
                                  ┌────────────────┐
                                  │  cv2.imshow()  │
                                  │  Live Window   │
                                  └────────────────┘
```

---

## 🔧 Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: ultralytics` | Run `pip install -r requirements.txt` |
| Webcam doesn't open | Try `--source 1` (if you have multiple cameras) |
| Very slow (< 5 FPS) | Use `yolov8n.pt` (already the default, fastest model) |
| Nothing detected | Lower confidence: `--conf 0.2` |
| Too many false detections | Raise confidence: `--conf 0.6` |
| Black screen on Mac | Update OpenCV: `pip install --upgrade opencv-python` |

---

## 🎓 YOLOv8 Model Size Comparison

| Model | Speed | Accuracy | File Size |
|-------|-------|----------|-----------|
| yolov8n.pt | ⚡⚡⚡ Fastest | ★★☆ | ~6 MB |
| yolov8s.pt | ⚡⚡ Fast | ★★★ | ~22 MB |
| yolov8m.pt | ⚡ Medium | ★★★★ | ~50 MB |
| yolov8l.pt | 🐢 Slow | ★★★★★ | ~87 MB |

For real-time on a laptop, stick with **yolov8n.pt** or **yolov8s.pt**.
