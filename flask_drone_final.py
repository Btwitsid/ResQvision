import cv2
import threading
import json
from datetime import datetime
from flask import Flask, Response, render_template_string
from flask_socketio import SocketIO, emit
import time
from ultralytics import YOLO

# Initialize Flask + SocketIO
app = Flask(__name__)
app.config['SECRET_KEY'] = 'drone_reconnaissance'
socketio = SocketIO(app, cors_allowed_origins="*")

# Drone stream configuration
DRONE_STREAM_URL = "rtsp://192.168.1.1:7070/webcam"  # Change if needed
WEBCAM_FALLBACK = 0  # 0 = default built-in webcam
CONNECT_TIMEOUT_SEC = 5  # how long to try the drone before falling back

# YOLO model configuration
YOLO_MODEL_PATH = "yolov8n.pt"  # COCO model: person, laptop, chair, etc.
FIRE_MODEL_PATH = "fire_best.pt"  # fire/smoke model: place your downloaded .pt here
CONFIDENCE_THRESHOLD = 0.25  # ignore detections below this confidence (lowered for blurry/partial views)
FIRE_CONFIDENCE_THRESHOLD = 0.15  # lowered temporarily to diagnose zero-detection issue
# Only these classes get counted/highlighted from the COCO model; None keeps all
CLASSES_OF_INTEREST = {"person", "laptop", "chair"}

print(f"[*] Loading YOLO model: {YOLO_MODEL_PATH}")
yolo_model = YOLO(YOLO_MODEL_PATH)
print("[+] YOLO model loaded")

print(f"[*] Loading fire detection model: {FIRE_MODEL_PATH}")
try:
    fire_model = YOLO(FIRE_MODEL_PATH)
    print(f"[+] Fire model loaded. Classes: {fire_model.names}")
except Exception as e:
    print(f"[-] Could not load fire model ({e}). Fire detection disabled.")
    fire_model = None

latest_detections = {
    "humans": 0,
    "laptops": 0,
    "total": 0,
    "detections": [],
    "timestamp": None,
    "fps": 0,
    "source": None  # "drone" or "webcam", shown in the UI
}


def open_capture():
    """
    Try to connect to the drone stream first. If it fails (or times out),
    fall back to the local webcam so the dashboard can still be tested.
    Returns (cv2.VideoCapture, source_label)
    """
    print(f"[*] Attempting to connect to drone stream: {DRONE_STREAM_URL}")
    cap = cv2.VideoCapture(DRONE_STREAM_URL)

    start = time.time()
    while time.time() - start < CONNECT_TIMEOUT_SEC:
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                print("[+] Connected to drone stream!")
                return cap, "drone"
        time.sleep(0.5)

    print("[-] Could not connect to drone RTSP stream within timeout.")
    print("[*] Make sure:")
    print("    1. Your laptop is connected to the drone's Wi-Fi")
    print("    2. The drone is powered on")
    print("    3. The DRONE_STREAM_URL is correct")
    cap.release()

    print(f"[*] Falling back to local webcam (index {WEBCAM_FALLBACK})...")
    fallback_cap = cv2.VideoCapture(WEBCAM_FALLBACK)
    if fallback_cap.isOpened():
        print("[+] Connected to local webcam! (fallback mode)")
        return fallback_cap, "webcam"

    print("[-] ERROR: Could not connect to drone stream OR local webcam.")
    return None, None


def process_drone_stream():
    """
    Stream drone video (or webcam fallback) with rotation fix + mock detection data
    """
    global latest_detections

    cap, source = open_capture()
    if cap is None:
        return

    frame_count = 0
    fps_start = datetime.now()
    fps = 0

    while cap.isOpened():
        ret, frame = cap.read()

        if not ret or frame is None:
            print("[-] Frame capture failed, retrying...")
            continue

        # Only rotate for the drone feed (webcam is already right-side up)
        if source == "drone":
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

        # Calculate FPS
        frame_count += 1
        elapsed = (datetime.now() - fps_start).total_seconds()
        if elapsed >= 1.0:
            fps = frame_count
            frame_count = 0
            fps_start = datetime.now()

        # REAL YOLO DETECTION
        results = yolo_model(frame, verbose=False)[0]

        human_count = 0
        laptop_count = 0
        fire_count = 0
        detections_list = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            class_name = yolo_model.names[cls_id]
            confidence = float(box.conf[0])

            if confidence < CONFIDENCE_THRESHOLD:
                continue
            if CLASSES_OF_INTEREST is not None and class_name not in CLASSES_OF_INTEREST:
                continue

            if class_name == "person":
                human_count += 1
            elif class_name == "laptop":
                laptop_count += 1

            detections_list.append({
                "class": class_name,
                "confidence": round(confidence * 100, 1),
                "timestamp": datetime.now().isoformat()
            })

            # Draw the box directly on the frame
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            box_color = (0, 0, 255) if class_name == "person" else (255, 200, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
            cv2.putText(frame, f"{class_name} {confidence*100:.0f}%", (x1, max(y1 - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

        # FIRE / SMOKE DETECTION (separate model, since COCO has no fire class)
        if fire_model is not None:
            fire_results = fire_model(frame, verbose=False)[0]

            # DEBUG: log raw fire-model output every ~15 frames so we can see
            # actual confidence values even when nothing clears the threshold
            if frame_count % 15 == 0:
                if len(fire_results.boxes) == 0:
                    print("[FIRE DEBUG] No boxes detected by fire model this frame.")
                else:
                    for box in fire_results.boxes:
                        raw_cls = int(box.cls[0])
                        raw_name = fire_model.names[raw_cls]
                        raw_conf = float(box.conf[0])
                        print(f"[FIRE DEBUG] class={raw_name} confidence={raw_conf:.3f}")

            for box in fire_results.boxes:
                cls_id = int(box.cls[0])
                class_name = fire_model.names[cls_id]  # typically "fire" or "smoke"
                confidence = float(box.conf[0])

                if confidence < FIRE_CONFIDENCE_THRESHOLD:
                    continue

                if class_name.lower() == "fire":
                    fire_count += 1

                detections_list.append({
                    "class": class_name,
                    "confidence": round(confidence * 100, 1),
                    "timestamp": datetime.now().isoformat()
                })

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 100, 255), 2)  # orange-red box
                cv2.putText(frame, f"{class_name.upper()} {confidence*100:.0f}%", (x1, max(y1 - 8, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 100, 255), 2)

        # Update global detection data
        latest_detections = {
            "humans": human_count,
            "laptops": laptop_count,
            "fires": fire_count,
            "total": len(detections_list),
            "detections": detections_list,
            "timestamp": datetime.now().isoformat(),
            "fps": fps,
            "source": source
        }

        # Broadcast to connected clients
        socketio.emit('detection_update', latest_detections)

        # Draw simple border on frame (to show it's live)
        border_color = (0, 255, 0) if source == "drone" else (0, 200, 255)
        cv2.rectangle(frame, (5, 5), (frame.shape[1]-5, frame.shape[0]-5), border_color, 3)

        # Add text to frame
        label = "DRONE FEED LIVE" if source == "drone" else "WEBCAM (FALLBACK MODE)"
        cv2.putText(frame, f"{label} | FPS: {fps}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, border_color, 2)
        cv2.putText(frame, f"Targets: {len(detections_list)}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, border_color, 2)

        # Encode frame to JPEG for streaming
        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n'
               b'Content-Length: ' + str(len(frame_bytes)).encode() + b'\r\n\r\n'
               + frame_bytes + b'\r\n')

    cap.release()


@app.route('/')
def index():
    """Serve the dashboard HTML"""
    html = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Drone AI Reconnaissance Dashboard</title>
    <script src="/static/socket.io.min.js"></script>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            background: linear-gradient(135deg, #001a33 0%, #003d66 100%);
            color: #00ff00;
            font-family: 'Courier New', monospace;
            overflow: hidden;
            height: 100vh;
        }

        .container {
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 15px;
            padding: 15px;
            height: 100vh;
        }

        .main-video {
            background: #000;
            border: 3px solid #00ff00;
            border-radius: 8px;
            overflow: hidden;
            display: flex;
            flex-direction: column;
            position: relative;
        }

        .video-stream {
            width: 100%;
            height: 100%;
            object-fit: contain;
            background: #000;
        }

        .video-hud {
            position: absolute;
            top: 10px;
            left: 10px;
            background: rgba(0, 20, 40, 0.8);
            border: 2px solid #00ff00;
            padding: 10px 15px;
            border-radius: 4px;
            font-size: 12px;
        }

        .hud-line {
            margin: 3px 0;
            display: flex;
            justify-content: space-between;
            gap: 20px;
        }

        .hud-label {
            opacity: 0.7;
        }

        .hud-value {
            font-weight: bold;
            color: #00ff00;
        }

        .source-badge {
            position: absolute;
            top: 10px;
            right: 10px;
            background: rgba(0, 20, 40, 0.8);
            border: 2px solid #00ffcc;
            color: #00ffcc;
            padding: 6px 12px;
            border-radius: 4px;
            font-size: 12px;
            font-weight: bold;
        }

        .alert {
            color: #ff0000;
        }

        .sidebar {
            display: flex;
            flex-direction: column;
            gap: 15px;
            overflow-y: auto;
        }

        .card {
            background: rgba(0, 40, 80, 0.7);
            border: 2px solid #00ff00;
            border-radius: 6px;
            padding: 15px;
            display: flex;
            flex-direction: column;
            gap: 10px;
        }

        .card-title {
            font-size: 14px;
            font-weight: bold;
            text-transform: uppercase;
            color: #00ff00;
            border-bottom: 1px solid #00ff00;
            padding-bottom: 8px;
            opacity: 0.8;
        }

        .stat-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 8px 0;
        }

        .stat-label {
            opacity: 0.7;
            font-size: 11px;
        }

        .stat-value {
            font-size: 20px;
            font-weight: bold;
            color: #00ff00;
        }

        .stat-value.alert {
            color: #ff0000;
            animation: pulse 0.8s infinite;
        }

        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }

        .detection-log {
            flex: 1;
            overflow-y: auto;
            background: rgba(0, 0, 0, 0.5);
            border: 1px solid #00ff00;
            border-radius: 4px;
            padding: 10px;
            font-size: 10px;
            max-height: 250px;
        }

        .log-entry {
            padding: 5px 0;
            border-bottom: 1px solid rgba(0, 255, 0, 0.2);
            color: #00ff00;
        }

        .log-time {
            opacity: 0.6;
            margin-right: 8px;
        }

        .log-class {
            font-weight: bold;
        }

        .log-confidence {
            opacity: 0.7;
            margin-left: 8px;
        }

        .status-indicator {
            display: inline-block;
            width: 12px;
            height: 12px;
            border-radius: 50%;
            margin-right: 8px;
            animation: blink 1s infinite;
        }

        .status-online {
            background: #00ff00;
        }

        .status-offline {
            background: #ff0000;
            animation: none;
        }

        @keyframes blink {
            0%, 49%, 100% { opacity: 1; }
            50% { opacity: 0.3; }
        }

        .connection-status {
            padding: 8px;
            text-align: center;
            font-size: 12px;
            background: rgba(0, 0, 0, 0.5);
            border-top: 1px solid #00ff00;
        }

        .detection-log::-webkit-scrollbar {
            width: 6px;
        }

        .detection-log::-webkit-scrollbar-track {
            background: rgba(0, 255, 0, 0.1);
        }

        .detection-log::-webkit-scrollbar-thumb {
            background: #00ff00;
            border-radius: 3px;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="main-video">
            <img id="videoFeed" class="video-stream" src="/video_feed" alt="Loading drone feed...">

            <div class="video-hud">
                <div class="hud-line">
                    <span class="hud-label">SYSTEM:</span>
                    <span class="hud-value" id="systemStatus">STANDBY</span>
                </div>
                <div class="hud-line">
                    <span class="hud-label">FPS:</span>
                    <span class="hud-value" id="fpsValue">--</span>
                </div>
                <div class="hud-line">
                    <span class="hud-label">TARGETS:</span>
                    <span class="hud-value" id="targetCount">0</span>
                </div>
            </div>

            <div class="source-badge" id="sourceBadge">SOURCE: --</div>
        </div>

        <div class="sidebar">
            <div class="card">
                <div class="card-title">🎯 Detection Stats</div>
                <div class="stat-row">
                    <span class="stat-label">Humans Detected</span>
                    <span class="stat-value" id="humanCount">0</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Laptops Detected</span>
                    <span class="stat-value" id="laptopCount">0</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">🔥 Fire Detected</span>
                    <span class="stat-value" id="fireCount">0</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Total Targets</span>
                    <span class="stat-value" id="totalCount">0</span>
                </div>
            </div>

            <div class="card">
                <div class="card-title">⚙️ System Status</div>
                <div class="stat-row">
                    <span class="stat-label">Connection</span>
                    <span>
                        <span class="status-indicator status-online" id="connIndicator"></span>
                        <span id="connStatus">CONNECTED</span>
                    </span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Drone Stream</span>
                    <span>
                        <span class="status-indicator status-online" id="streamIndicator"></span>
                        <span id="streamStatus">ACTIVE</span>
                    </span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Last Update</span>
                    <span class="stat-value" id="lastUpdate" style="font-size: 12px;">--:--:--</span>
                </div>
            </div>

            <div class="card">
                <div class="card-title">📋 Detection Log</div>
                <div class="detection-log" id="detectionLog">
                    <div class="log-entry" style="opacity: 0.5;">Waiting for detections...</div>
                </div>
            </div>

            <div class="connection-status">
                <span id="socketStatus">⏳ Connecting...</span>
            </div>
        </div>
    </div>

    <script>
        const socket = io();
        let maxLogEntries = 20;

        const videoFeed = document.getElementById('videoFeed');

        socket.on('connect', () => {
            console.log('Connected to server');
            document.getElementById('socketStatus').textContent = '✓ Connected to Server';
            document.getElementById('connIndicator').className = 'status-indicator status-online';
            document.getElementById('connStatus').textContent = 'CONNECTED';
            document.getElementById('systemStatus').textContent = 'ACTIVE';
        });

        socket.on('disconnect', () => {
            console.log('Disconnected from server');
            document.getElementById('socketStatus').textContent = '✗ Disconnected';
            document.getElementById('connIndicator').className = 'status-indicator status-offline';
            document.getElementById('connStatus').textContent = 'OFFLINE';
            document.getElementById('systemStatus').textContent = 'OFFLINE';
        });

        socket.on('detection_update', (data) => {
            console.log('Detection update:', data);

            document.getElementById('humanCount').textContent = data.humans;
            document.getElementById('laptopCount').textContent = data.laptops;
            document.getElementById('fireCount').textContent = data.fires || 0;
            document.getElementById('totalCount').textContent = data.total;
            document.getElementById('targetCount').textContent = data.total;

            document.getElementById('fpsValue').textContent = data.fps;

            if (data.source) {
                document.getElementById('sourceBadge').textContent =
                    'SOURCE: ' + data.source.toUpperCase();
            }

            const timestamp = new Date(data.timestamp);
            const timeString = timestamp.toLocaleTimeString();
            document.getElementById('lastUpdate').textContent = timeString;

            updateDetectionLog(data.detections);

            if (data.humans > 0) {
                document.getElementById('humanCount').className = 'stat-value alert';
            } else {
                document.getElementById('humanCount').className = 'stat-value';
            }

            if (data.fires && data.fires > 0) {
                document.getElementById('fireCount').className = 'stat-value alert';
            } else {
                document.getElementById('fireCount').className = 'stat-value';
            }
        });

        function updateDetectionLog(detections) {
            const logContainer = document.getElementById('detectionLog');

            if (detections.length === 0) {
                logContainer.innerHTML = '<div class="log-entry" style="opacity: 0.5;">No detections</div>';
                return;
            }

            logContainer.innerHTML = '';
            detections.slice(-maxLogEntries).forEach(det => {
                const time = new Date(det.timestamp);
                const timeString = time.toLocaleTimeString();
                const entry = document.createElement('div');
                entry.className = 'log-entry';
                entry.innerHTML = `
                    <span class="log-time">${timeString}</span>
                    <span class="log-class">${det.class.toUpperCase()}</span>
                    <span class="log-confidence">${det.confidence}%</span>
                `;
                logContainer.appendChild(entry);
            });

            logContainer.scrollTop = logContainer.scrollHeight;
        }

        videoFeed.onerror = () => {
            document.getElementById('streamIndicator').className = 'status-indicator status-offline';
            document.getElementById('streamStatus').textContent = 'OFFLINE';
        };

        videoFeed.onload = () => {
            document.getElementById('streamIndicator').className = 'status-indicator status-online';
            document.getElementById('streamStatus').textContent = 'ACTIVE';
        };
    </script>
</body>
</html>"""
    return html


@app.route('/video_feed')
def video_feed():
    """Video streaming route (MJPEG stream)"""
    return Response(process_drone_stream(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/detections')
def get_detections():
    """REST endpoint to get latest detections"""
    return latest_detections


@socketio.on('connect')
def handle_connect():
    print("Dashboard connected")
    emit('detection_update', latest_detections)


@socketio.on('disconnect')
def handle_disconnect():
    print("Dashboard disconnected")


if __name__ == '__main__':
    print("=" * 50)
    print("🚁 DRONE AI RECONNAISSANCE SYSTEM")
    print("=" * 50)

    print("\n[*] Starting Flask server on http://localhost:8000")
    print("[*] Connect your browser to see the live dashboard")
    print("[*] Will try the drone feed first, then fall back to your webcam")
    print("[*] Press Ctrl+C to stop\n")

    socketio.run(app, host='0.0.0.0', port=8000, debug=False)
