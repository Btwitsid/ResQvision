"""
drone_diagnostic.py
--------------------
Diagnostic tool for a Wi-Fi toy drone camera.

What it does:
1. Auto-detects your machine's default gateway (this is almost always the
   drone's IP address once you're connected to its Wi-Fi hotspot).
2. Scans common video/control ports on that IP to see what's open.
3. Tries a list of common RTSP/HTTP stream URLs used by generic Wi-Fi toy
   drones and attempts to pull a live frame with OpenCV.
4. Prints the first working stream URL so you can plug it into
   drone_ai_dashboard.py.

Usage:
    1. Connect your laptop's Wi-Fi to the drone's Wi-Fi network.
    2. Run: python3 drone_diagnostic.py
    3. If a frame is captured, a preview window pops up for ~3 seconds and
       the working URL is printed to the terminal.

Requirements:
    pip3 install opencv-python
"""

import socket
import subprocess
import time

import cv2


def get_default_gateway(fallback: str = "192.168.1.1") -> str:
    """
    Best-effort auto-detect of the default gateway IP (usually the drone).
    Falls back to a common default if detection fails.
    """
    try:
        cmd = "netstat -rn | grep default | awk '{print $2}'"
        gateway = subprocess.check_output(cmd, shell=True).decode("utf-8").strip()
        gateway = gateway.split("\n")[0].strip()
        if gateway:
            return gateway
    except Exception:
        pass
    return fallback


def scan_drone_ports(host: str, ports=(80, 554, 7070, 8080, 8000, 8888)):
    """Scans a list of common streaming/control ports on the given host."""
    print(f"[*] Scanning {host} for common video/control ports...")
    open_ports = []
    for port in ports:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(1.0)
        result = s.connect_ex((host, port))
        if result == 0:
            print(f"    [+] Port {port} is OPEN")
            open_ports.append(port)
        s.close()

    if not open_ports:
        print("    [-] No standard TCP streaming ports responded.")
    return open_ports


def test_video_stream(stream_url: str, timeout_s: float = 3.0) -> bool:
    """Attempts to open a video stream and grab one frame."""
    print(f"\n[*] Attempting connection to: {stream_url}")
    cap = cv2.VideoCapture(stream_url)

    start_time = time.time()
    opened = False
    while time.time() - start_time < timeout_s:
        if cap.isOpened():
            opened = True
            break
        time.sleep(0.2)

    if not opened:
        print("    [-] Failed to open stream.")
        cap.release()
        return False

    print("    [+] Stream connected! Attempting frame capture...")
    ret, frame = cap.read()

    if ret and frame is not None:
        height, width, _ = frame.shape
        print(f"    [SUCCESS] Frame captured! Resolution: {width}x{height}")
        cv2.imshow("Drone Stream Diagnostic", frame)
        print("    [*] Displaying test frame for 3 seconds...")
        cv2.waitKey(3000)
        cv2.destroyAllWindows()
        cap.release()
        return True

    print("    [-] Stream opened but returned an empty frame.")
    cap.release()
    return False


def main():
    print("=== TOY DRONE VIDEO FEED DIAGNOSTIC TOOL ===\n")
    print("Make sure you're connected to the drone's Wi-Fi network first.\n")

    drone_ip = get_default_gateway()
    print(f"[*] Detected gateway IP: {drone_ip}\n")

    scan_drone_ports(drone_ip)

    candidate_urls = [
        f"rtsp://{drone_ip}:554/live/ch0",
        f"rtsp://{drone_ip}:7070/webcam",
        f"http://{drone_ip}:8080/video",
        f"http://{drone_ip}:8080/mjpg/video.mjpg",
        f"http://{drone_ip}:8000/stream.mjpg",
    ]

    for url in candidate_urls:
        if test_video_stream(url):
            print(f"\n🚀 WORKING STREAM URL: {url}")
            print("Use this in drone_ai_dashboard.py's STREAM_URL variable.")
            return

    print("\n[!] None of the default RTSP/HTTP URLs connected.")
    print("Tip: check your drone's companion app for its documented stream path,")
    print("or try common UDP ports (e.g. 8889/8890) if your drone uses raw UDP.")


if __name__ == "__main__":
    main()
