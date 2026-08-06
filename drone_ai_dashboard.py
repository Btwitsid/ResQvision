"""
drone_ai_dashboard.py
----------------------
Real-time AI reconnaissance dashboard for a Wi-Fi toy drone camera.

What it does:
1. Connects to the drone's live video stream (found via drone_diagnostic.py).
2. Runs YOLOv8 Nano object detection on every frame.
3. Draws bounding boxes and a HUD overlay (FPS, target count, alerts).
4. Flags a live "HUMAN TARGET DETECTED" alert when a person is in frame.

Usage:
    1. Update STREAM_URL below with the working URL from drone_diagnostic.py.
    2. Connect your laptop's Wi-Fi to the drone's Wi-Fi network.
    3. Run: python3 drone_ai_dashboard.py
    4. Press 'q' with the video window focused to exit cleanly.

Requirements:
    pip3 install opencv-python ultralytics
"""

import time

import cv2
from ultralytics import YOLO

# Set this to the URL confirmed working by drone_diagnostic.py
STREAM_URL = "rtsp://192.168.1.1:7070/webcam"


def main():
    print("[*] Loading AI model (YOLOv8 Nano)...")
    model = YOLO("yolov8n.pt")  # downloads weights automatically on first run

    print(f"[*] Opening drone stream at {STREAM_URL}...")
    cap = cv2.VideoCapture(STREAM_URL)

    if not cap.isOpened():
        print("[-] Error: could not connect to drone stream.")
        print("    Run drone_diagnostic.py first to confirm the correct URL.")
        return

    print("[+] Drone reconnaissance system ACTIVE. Press 'q' to stop.\n")

    fps_start_time = time.time()
    fps_frame_count = 0
    fps = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            print("[-] Dropped frame or stream interrupted...")
            time.sleep(0.01)
            continue

        # Live FPS counter
        fps_frame_count += 1
        if time.time() - fps_start_time >= 1.0:
            fps = fps_frame_count
            fps_frame_count = 0
            fps_start_time = time.time()

        # Run detection (conf filters out weak/false positives)
        results = model(frame, stream=True, conf=0.4, verbose=False)

        detections_summary = []
        annotated_frame = frame
        for r in results:
            annotated_frame = r.plot()
            for box in r.boxes:
                class_id = int(box.cls[0])
                label = model.names[class_id]
                detections_summary.append(label)

        # HUD overlay
        cv2.rectangle(annotated_frame, (0, 0), (annotated_frame.shape[1], 40), (20, 20, 20), -1)
        hud_text = f"DRONE FEED: LIVE | FPS: {fps} | TARGETS: {len(detections_summary)}"
        cv2.putText(
            annotated_frame, hud_text, (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2,
        )

        if "person" in detections_summary:
            cv2.putText(
                annotated_frame, "! ALARM: HUMAN TARGET DETECTED !", (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2,
            )

        cv2.imshow("Aerial Recon Command Center", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
