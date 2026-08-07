import cv2
import time
from ultralytics import YOLO

# 1. Working RTSP URL verified on your drone
STREAM_URL = "rtsp://192.168.1.1:7070/webcam"

# 2. Load lightweight YOLO Nano model (downloads lightweight weights automatically on first run)
print("[*] Loading AI Model (YOLO Nano)...")
model = YOLO('yolov8n.pt')

# 3. Connect to Drone RTSP Stream
print(f"[*] Opening Drone Stream at {STREAM_URL}...")
cap = cv2.VideoCapture(STREAM_URL)

if not cap.isOpened():
    print("[-] Error: Could not connect to drone RTSP stream.")
    exit()

print("[+] Drone Reconnaissance System ACTIVE! Press 'q' to stop.")

fps_start_time = time.time()
fps_frame_count = 0
fps = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret or frame is None:
        print("[-] Dropped frame or stream interrupted...")
        time.sleep(0.01)
        continue

    # Calculate live FPS
    fps_frame_count += 1
    if time.time() - fps_start_time >= 1.0:
        fps = fps_frame_count
        fps_frame_count = 0
        fps_start_time = time.time()

    # Run YOLO detection (conf=0.4 filters out weak false positives)
    results = model(frame, stream=True, conf=0.4, verbose=False)

    detections_summary = []

    for r in results:
        # Draw default bounding boxes
        annotated_frame = r.plot()
        
        # Log detected objects
        for box in r.boxes:
            class_id = int(box.cls[0])
            label = model.names[class_id]
            detections_summary.append(label)

    # Add HUD Overlays
    cv2.rectangle(annotated_frame, (0, 0), (annotated_frame.shape[1], 40), (20, 20, 20), -1)
    
    # Status bar
    hud_text = f"DRONE FEED: LIVE | FPS: {fps} | TARGETS DETECTED: {len(detections_summary)}"
    cv2.putText(annotated_frame, hud_text, (10, 25), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    # Show warning flag if a person or targeted object is detected
    if "person" in detections_summary:
        cv2.putText(annotated_frame, "! ALARM: HUMAN TARGET DETECTED !", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

    # Display window
    cv2.imshow("Aerial Recon Command Center - Hackathon Demo", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
