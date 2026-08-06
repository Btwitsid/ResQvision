# Drone AI Recon Dashboard

Real-time object detection on a Wi-Fi toy drone's camera feed, built for a
hackathon. Fly the drone manually while a laptop watches the live stream,
runs YOLOv8 on every frame, and overlays a HUD showing detected targets —
with a "human detected" alert as a starting point for a search-and-rescue /
disaster-recon style demo.

## What's in this repo

| File                   | Purpose                                                                 |
|-------------------------|--------------------------------------------------------------------------|
| `drone_diagnostic.py`   | Run this **first**. Finds the drone's IP, scans for open video ports, and tests common stream URLs until one works. |
| `drone_ai_dashboard.py` | Run this **second**. Connects to the working stream URL and runs live YOLO detection with a HUD overlay. |
| `requirements.txt`      | Python dependencies for both scripts. |

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

# 2. (Recommended) create a virtual environment
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

## How to use — in order

### Step 1: Connect to the drone
Turn on the drone and connect your laptop's Wi-Fi to the drone's hotspot
network.

### Step 2: Find the stream URL
```bash
python3 drone_diagnostic.py
```
This auto-detects your gateway IP (the drone), scans common ports, and
tries a list of typical RTSP/HTTP stream URLs. If one works, it pops up a
preview window and prints something like:

```
🚀 WORKING STREAM URL: rtsp://192.168.1.1:7070/webcam
```

Copy that URL — you'll need it in the next step.

### Step 3: Update the stream URL
Open `drone_ai_dashboard.py` and set `STREAM_URL` to the URL printed in
Step 2:

```python
STREAM_URL = "rtsp://192.168.1.1:7070/webcam"
```

### Step 4: Run the live AI dashboard
```bash
python3 drone_ai_dashboard.py
```
This loads YOLOv8 Nano (downloads weights automatically on first run),
opens the stream, and shows a live window with bounding boxes, an FPS
counter, a target count, and an on-screen alert when a person is detected.

Press **`q`** with the video window focused to exit cleanly (or `Ctrl+C` in
the terminal as a fallback).

## Notes

- Fly the drone manually via its normal remote/app — these scripts only
  handle the video feed and detection, not flight control.
- Staying connected to the drone's Wi-Fi disconnects you from the internet
  on most laptops. If you need internet at the same time (e.g. for a live
  dashboard elsewhere), use a second connection — phone USB tethering or a
  wired Ethernet adapter — so Wi-Fi stays dedicated to the drone.
- `yolov8n.pt` (the model weights) is git-ignored since it's large and
  downloads automatically the first time you run the dashboard script.

## Roadmap / next steps

- [ ] Add an Arduino base station (buzzer + LED) over serial, triggered on detection
- [ ] Log detections with timestamps to a file
- [ ] Add a simple web dashboard view (Streamlit/Flask) instead of the OpenCV window
