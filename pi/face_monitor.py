#!/usr/bin/env python3
"""Morning alarm: play alarm_time.wav on the XB100 until a face is seen (max 2 plays).

Runs daily at 09:00 from overseer-morning-alarm.timer (see deploy/). The service
stops overseer-bite-watch first (it holds the camera) and restarts it afterwards.
Frames stay in memory only; nothing is written to disk.
"""
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2 as cv

HERE = Path(__file__).resolve().parent
ALARM_WAV = HERE / "audio" / "alarm_time.wav"
CASCADE = HERE / "models" / "haarcascade_frontalface_default.xml"
SPEAKER_MAC = "88:92:CC:C4:AF:53"
DEVICE = f"bluealsa:DEV={SPEAKER_MAC},PROFILE=a2dp"
MAX_PLAYS = 2

face_detected = threading.Event()  # set when a face is seen (or we give up)
camera_ready = threading.Event()
camera_failed = threading.Event()


def alarm_loop():
    camera_ready.wait()
    plays = 0
    while not face_detected.is_set():
        proc = subprocess.Popen(["aplay", "-q", "-D", DEVICE, str(ALARM_WAV)],
                                stderr=subprocess.DEVNULL)
        plays += 1
        while not face_detected.is_set() and proc.poll() is None:
            time.sleep(0.1)
        if face_detected.is_set():
            proc.kill()
            break
        if plays >= MAX_PLAYS:
            face_detected.set()
            break
    print("alarm stopped", flush=True)


def camera_loop():
    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: could not open camera", flush=True)
        camera_failed.set()
        camera_ready.set()  # still sound the alarm, just without face detection
        return
    face_cascade = cv.CascadeClassifier(str(CASCADE))

    print("Warming up camera...", flush=True)
    for _ in range(5):
        cap.read()
    camera_ready.set()

    print("Camera watching for face...", flush=True)
    misses = 0
    while not face_detected.is_set():
        ret, frame = cap.read()
        if not ret or frame is None:
            misses += 1
            if misses >= 20:
                print("ERROR: camera stopped returning frames", flush=True)
                camera_failed.set()
                break
            time.sleep(0.5)
            continue
        misses = 0
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        if len(faces) > 0:
            print("Face confirmed! Stopping alarm...", flush=True)
            face_detected.set()
            break
        time.sleep(0.5)

    cap.release()


def ensure_speaker():
    def info():
        return subprocess.run(["bluetoothctl", "info", SPEAKER_MAC],
                              capture_output=True, text=True, timeout=10).stdout

    subprocess.run(["bluetoothctl", "power", "on"], capture_output=True, timeout=10)
    if "Connected: yes" not in info():
        subprocess.run(["bluetoothctl", "connect", SPEAKER_MAC], capture_output=True, timeout=15)
        time.sleep(3)  # give BlueALSA time to register the A2DP transport
    if "Connected: yes" not in info():
        print("WARNING: speaker not connected; alarm may be silent", flush=True)


if __name__ == "__main__":
    ensure_speaker()

    alarm_thread = threading.Thread(target=alarm_loop, daemon=True)
    camera_thread = threading.Thread(target=camera_loop, daemon=True)
    alarm_thread.start()
    camera_thread.start()
    alarm_thread.join()
    camera_thread.join()

    sys.exit(1 if camera_failed.is_set() else 0)
