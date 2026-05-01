# Hockey Analytics Pipeline

A production-style computer vision system that processes broadcast hockey video to detect players, classify teams, recognize jersey numbers, and render a real-time 2D minimap — all in a single annotated output video.

---
Dev/Creator=tubakhxn
---
##  Features

| Module | Technology |
|---|---|
| Player Detection | YOLOv8n (Ultralytics) — auto-downloads |
| Multi-Object Tracking | ByteTrack-style + Kalman Filter |
| Team Classification | KMeans clustering on HSV jersey colors |
| Jersey Number OCR | EasyOCR (digit-only mode) |
| Rink Mapping | OpenCV Homography → top-down view |
| Trajectory Smoothing | Kalman Filter position smoothing |
| Visualization | OpenCV overlays: boxes, labels, trails, minimap |

---

##  Quick Start (One Command)

```bash
# Place your video as input.mp4 in the project root, then:
bash install_and_run.sh input.mp4
```

The script will:
1. Create a Python virtual environment
2. Install all dependencies automatically
3. Download YOLOv8 weights (first run only, ~6MB)
4. Process the video
5. Save the annotated output to `outputs/`

---

##  Requirements

- **Python** 3.8+
- **pip** (bundled with Python)
- **ffmpeg** *(optional)* — for final MP4 re-encoding (better compatibility)

No CUDA required — runs on CPU. GPU acceleration auto-detected if available.

---

##  Advanced Usage

```bash
# Process every other frame (2x faster)
bash install_and_run.sh input.mp4 --skip 2

# Disable OCR for maximum speed
bash install_and_run.sh input.mp4 --no-ocr

# Lower confidence threshold (detect more players)
bash install_and_run.sh input.mp4 --conf 0.25

# Force CPU mode
bash install_and_run.sh input.mp4 --device cpu

# Combine options
bash install_and_run.sh input.mp4 --skip 2 --no-ocr --conf 0.3
```

Or run `main.py` directly (after activating the venv):

```bash
source .venv/bin/activate
python main.py input.mp4 --output outputs/my_output.mp4 --conf 0.35
```

---

##  Project Structure

```
hockey_analytics/
├── main.py                  ← Pipeline entry point
├── requirements.txt         ← Python dependencies
├── install_and_run.sh       ← One-command setup + run
├── README.md                ← This file
│
├── utils/
│   ├── tracker.py           ← ByteTrack + Kalman Filter tracking
│   ├── team_classifier.py   ← Jersey color KMeans team ID
│   ├── jersey_ocr.py        ← EasyOCR jersey number reader
│   ├── rink_mapper.py       ← Homography → top-down rink
│   └── visualizer.py        ← Overlays, minimap, HUD rendering
│
├── models/                  ← YOLO weights cached here (auto-download)
└── outputs/                 ← Annotated output videos saved here
```

---

##  Output Overlay Guide

| Overlay Element | Description |
|---|---|
| **Colored boxes** | Per-team color — yellow vs blue-orange |
| **Corner accents** | Stylized bounding box corners |
| **Label badge** | Jersey number (if detected) or Player ID |
| **Trail lines** | Fading trajectory over last ~60 frames |
| **Top-right minimap** | Real-time top-down rink with dots per player |
| **Bottom HUD** | Timestamp + player count |

---

##  Calibration (Optional Improvement)

For best minimap accuracy, you can manually set homography calibration points in `utils/rink_mapper.py` by providing known pixel positions in your broadcast frame that correspond to known rink locations (e.g., face-off dots, blue lines):

```python
# In your code, after creating the mapper:
mapper.set_calibration_points(
    src_pts=[[x1,y1], [x2,y2], [x3,y3], [x4,y4]],  # broadcast pixels
    dst_pts=[[rx1,ry1], [rx2,ry2], [rx3,ry3], [rx4,ry4]]  # rink canvas pixels
)
```

---

##  Troubleshooting

| Problem | Solution |
|---|---|
| `Python not found` | Install Python 3.8+ and ensure it's in PATH |
| `YOLO download fails` | Check internet connection; weights auto-download |
| `Very slow processing` | Use `--skip 2` or `--no-ocr`; GPU greatly helps |
| `OCR finds no numbers` | Numbers need to be large and clear in frame |
| `Wrong team colors` | Lighting-dependent; works best with distinct jersey colors |
| `ffmpeg not found` | Install ffmpeg or ignore — raw output still works |

---

##  Performance Expectations

| Hardware | Speed (1080p, all features) |
|---|---|
| CPU only | ~3–6 fps (use `--skip 2`) |
| NVIDIA GPU (CUDA) | ~20–30 fps |
| Apple M-series (MPS) | ~10–18 fps |

---

##  Architecture

```
Input MP4
    │
    ▼
YOLOv8n Detection (person class)
    │
    ▼
ByteTrack + Kalman Filter → Stable Track IDs
    │
    ├──► KMeans Jersey Color → Team Assignment
    │
    ├──► EasyOCR Crop → Jersey Number
    │
    ├──► Homography → Rink Position (x, y)
    │
    └──► Visualizer
              ├── Bounding boxes + labels
              ├── Trajectory trails
              ├── Top-down minimap
              └── HUD overlay
                    │
                    ▼
              Output MP4
```

---

##  License

MIT License — free for academic and commercial use.
