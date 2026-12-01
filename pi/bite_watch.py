#!/usr/bin/env python3
"""
bite_watch.py - nail-biting prototype (v0.2).

What it does:
  webcam -> MediaPipe HandLandmarker + FaceLandmarker
  A BITE is counted only when BOTH are true for >= HOLD seconds:
    1. a fingertip is at the mouth   (distance / face size < --thresh)
    2. the mouth is moving           (lips or jaw open/close, "chewing", > --chew)
  Just resting a finger on your lips (thinking pose) does NOT count.

What you can see:
  Terminal: FPS, inference latency, finger ratio, chew activity, bite count.
  Browser:  http://localhost:8000  (debug view: camera + what the model sees)

Privacy:
  - Frames live only in RAM. Nothing is written to disk.
  - The debug server binds to 127.0.0.1, so nothing else on the LAN can reach it.
    View it from your PC through an SSH tunnel:
        ssh -L 8000:localhost:8000 george@overseer
  - JPEG encoding only happens while a browser is actually watching.

Run:
  .venv/bin/python pi/bite_watch.py               # defaults
  .venv/bin/python pi/bite_watch.py --chew 0.03   # count with smaller mouth movement
  .venv/bin/python pi/bite_watch.py --no-web      # terminal only
"""

import argparse
import asyncio
import math
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

MODELS = Path(__file__).resolve().parent / "models"
HAND_MODEL = MODELS / "hand_landmarker.task"
FACE_MODEL = MODELS / "face_landmarker.task"

# Hand landmark indices of the 5 fingertips (thumb, index, middle, ring, pinky).
FINGERTIPS = (4, 8, 12, 16, 20)
# Face mesh indices.
LEFT_EYE_OUTER, RIGHT_EYE_OUTER = 33, 263   # face size (doesn't change when you talk/chew)
UPPER_LIP_INNER, LOWER_LIP_INNER = 13, 14   # lip gap  -> lips moving
NOSE_TIP, CHIN = 1, 152                     # nose-chin -> jaw moving (often still visible when fingers cover the lips)
LIP_IDX = sorted({i for c in vision.FaceLandmarksConnections.FACE_LANDMARKS_LIPS for i in (c.start, c.end)})
HAND_CONNECTIONS = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]

class _NoHands:
    hand_landmarks = []


EMPTY_HANDS = _NoHands()   # stand-in result for frames where the hand model is skipped

STREAM_FPS = 10         # max frames/s sent to the browser
STREAM_SEND_TIMEOUT = 3  # seconds; a viewer that can't take a frame this long is dropped
MAX_VIEWERS = 2


# ---------------------------------------------------------------- shared state
class State:
    """Everything the web server reads. Guarded by one lock."""

    def __init__(self):
        self.lock = threading.Lock()
        self.jpeg = None          # latest annotated frame (bytes, RAM only)
        self.viewers = 0          # open /stream connections
        self.count = 0            # bites this run
        self.fps = 0.0
        self.infer_ms = 0.0
        self.hand_ms = 0.0
        self.face_ms = 0.0
        self.ratio = None         # fingertip-mouth distance / face size
        self.chew = None          # mouth movement over the last window / face size
        self.near = False
        self.in_bite = False
        self.running = True
        self.camera_ready = threading.Event()


S = State()


# ---------------------------------------------------------------- geometry
def px(lm, w, h):
    """MediaPipe gives coordinates in 0..1; convert to pixels so x and y use the same scale."""
    return (lm.x * w, lm.y * h)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def chew_activity(history, since):
    """
    How much the mouth moved recently: the range (max - min) of the lip gap and of
    the nose-chin distance over the samples in `history` newer than `since`.
    Values are already divided by face size. Returns the larger of the two, or None.
    Range is used (not average) because chewing/biting = repeated open-close.
    """
    lips = [l for t, l, j in history if t >= since]
    jaws = [j for t, l, j in history if t >= since]
    if len(lips) < 3:            # need a few frames to see movement
        return None
    return max(max(lips) - min(lips), max(jaws) - min(jaws))


# ---------------------------------------------------------------- vision loop
def vision_loop(args):
    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # USB cams deliver MJPG faster than raw YUYV
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always grab the newest frame, don't queue stale ones
    if not cap.isOpened() or not cap.read()[0]:
        print(f"ERROR: cannot open camera {args.camera}. Is another program using it? Check: fuser -v /dev/video{args.camera}")
        S.running = False
        cap.release()
        return
    S.camera_ready.set()

    # VIDEO mode: synchronous calls, and MediaPipe tracks landmarks between frames
    # (cheaper than re-detecting the hand/face from scratch every frame).
    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        # 1 hand = once found, MediaPipe only *tracks* it and skips the expensive
        # full-image palm search (~120 ms on a Pi 4). With 2, it keeps searching
        # for the 2nd hand every frame whenever only one is visible.
        num_hands=args.hands,
    ))
    face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(FACE_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    ))

    t0 = time.monotonic()
    last_ts = -1
    near_since = None        # when the current "finger near mouth" streak started
    last_near = 0.0          # last time a finger was near (for flicker tolerance)
    last_face = None         # (mouth_pt, scale, lip_pts, time) - a hand over the mouth often hides the face
    mouth_hist = deque()     # (time, lip_gap, jaw) samples, normalized by face size
    frames, fps_t = 0, time.monotonic()
    last_print = 0.0
    last_encode = 0.0
    last_hand_seen = 0.0
    idle_tick = 0
    hand_ms = face_ms = 0.0

    print(f"Watching. thresh={args.thresh} chew={args.chew} hold={args.hold}s  Ctrl+C to stop.")
    while S.running:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue
        h, w = frame.shape[:2]
        now = time.monotonic()

        # --- detect ------------------------------------------------------
        t_inf = time.perf_counter()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int((now - t0) * 1000)
        if ts <= last_ts:      # VIDEO mode requires strictly increasing timestamps
            ts = last_ts + 1
        last_ts = ts
        # No hand recently? Then the hand model is doing the slow palm search,
        # so only run it every --idle-skip frames. Hand visible: run every frame.
        idle = now - last_hand_seen > 1.0
        idle_tick += 1
        if not idle or idle_tick % args.idle_skip == 0:
            hand_res = hands.detect_for_video(image, ts)
            if hand_res.hand_landmarks:
                last_hand_seen = now
        else:
            hand_res = EMPTY_HANDS
        hand_ms = (time.perf_counter() - t_inf) * 1000
        t_face = time.perf_counter()
        face_res = face.detect_for_video(image, ts)
        face_ms = (time.perf_counter() - t_face) * 1000
        infer_ms = (time.perf_counter() - t_inf) * 1000

        # --- face: mouth point, face size, mouth opening -----------------
        if face_res.face_landmarks:
            fl = face_res.face_landmarks[0]
            lip_pts = [px(fl[i], w, h) for i in LIP_IDX]
            mouth = (sum(p[0] for p in lip_pts) / len(lip_pts), sum(p[1] for p in lip_pts) / len(lip_pts))
            scale = max(dist(px(fl[LEFT_EYE_OUTER], w, h), px(fl[RIGHT_EYE_OUTER], w, h)), 1.0)
            lip_gap = dist(px(fl[UPPER_LIP_INNER], w, h), px(fl[LOWER_LIP_INNER], w, h)) / scale
            jaw = dist(px(fl[NOSE_TIP], w, h), px(fl[CHIN], w, h)) / scale
            mouth_hist.append((now, lip_gap, jaw))
            last_face = (mouth, scale, lip_pts, now)
        elif last_face and now - last_face[3] > args.face_memory:
            last_face = None   # face gone too long - stop trusting the old position
        while mouth_hist and now - mouth_hist[0][0] > args.chew_window:
            mouth_hist.popleft()

        # --- finger: closest fingertip to the mouth, normalized ----------
        ratio, best_tip = None, None
        if last_face and hand_res.hand_landmarks:
            mouth, scale, _, _ = last_face
            for hand in hand_res.hand_landmarks:
                for i in FINGERTIPS:
                    p = px(hand[i], w, h)
                    r = dist(p, mouth) / scale  # dividing by face size makes it work at any distance from the camera
                    if ratio is None or r < ratio:
                        ratio, best_tip = r, p

        near = ratio is not None and ratio < args.thresh
        if near:
            last_near = now
            if near_since is None:
                near_since = now
        elif near_since is not None and now - last_near > args.gap:
            # streak over (allow brief detection dropouts of up to --gap seconds)
            if S.in_bite:
                print(f"  ...ended after {now - near_since:.1f}s")
            near_since = None
            with S.lock:
                S.in_bite = False

        # --- mouth movement, measured only while the finger is there -----
        # Only frames since the finger arrived count, so talking *before*
        # touching your mouth doesn't make a resting finger look like a bite.
        chew = chew_activity(mouth_hist, near_since) if near_since is not None else chew_activity(mouth_hist, 0)
        chewing = chew is not None and chew >= args.chew

        if (near_since is not None and not S.in_bite
                and now - near_since >= args.hold and chewing):
            with S.lock:
                S.in_bite = True
                S.count += 1
                n = S.count
            print(f"[{datetime.now():%H:%M:%S}] BITE #{n}  (finger at mouth {now - near_since:.1f}s, "
                  f"ratio={ratio if ratio is not None else float('nan'):.2f}, chew={chew:.3f})")

        # --- stats -------------------------------------------------------
        frames += 1
        if now - fps_t >= 1.0:
            fps = frames / (now - fps_t)
            frames, fps_t = 0, now
            with S.lock:
                S.fps = fps
        with S.lock:
            S.infer_ms = infer_ms
            S.hand_ms = hand_ms
            S.face_ms = face_ms
            S.ratio = ratio
            S.chew = chew
            S.near = near
            watching = S.viewers > 0
        if args.verbose and now - last_print >= 2.0:
            last_print = now
            r = f"{ratio:.2f}" if ratio is not None else "  - "
            c = f"{chew:.3f}" if chew is not None else "  -  "
            print(f"fps={S.fps:4.1f}  infer={infer_ms:5.1f}ms (hand {hand_ms:3.0f} face {face_ms:3.0f})  "
                  f"ratio={r}  chew={c}  count={S.count}")

        # --- draw + encode: only if someone is watching, at most STREAM_FPS --
        # JPEG encoding costs CPU; skipping it gives the detector more FPS.
        if watching and now - last_encode >= 1.0 / STREAM_FPS:
            last_encode = now
            draw(frame, hand_res, last_face, best_tip, ratio, near, chew, chewing, args)
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
            if ok:
                with S.lock:
                    S.jpeg = buf.tobytes()   # stays in RAM, overwritten every time
        del frame, rgb, image                # discard the frame

    cap.release()
    hands.close()
    face.close()


def draw(frame, hand_res, last_face, best_tip, ratio, near, chew, chewing, args):
    h, w = frame.shape[:2]
    green, red, yellow, white, orange = (0, 200, 0), (0, 0, 255), (0, 220, 255), (255, 255, 255), (0, 140, 255)

    for hand in hand_res.hand_landmarks:
        pts = [tuple(int(v) for v in px(lm, w, h)) for lm in hand]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (200, 200, 200), 1)
        for i in FINGERTIPS:
            cv2.circle(frame, pts[i], 5, yellow, -1)

    # green = nothing, orange = finger at mouth but not chewing, red = finger + chewing
    color = red if (near and chewing) else orange if near else green
    if last_face:
        mouth, scale, lip_pts, _ = last_face
        for p in lip_pts:
            cv2.circle(frame, (int(p[0]), int(p[1])), 1, white, -1)
        m = (int(mouth[0]), int(mouth[1]))
        # the "bite zone": a circle of radius thresh * face size around the mouth
        cv2.circle(frame, m, int(args.thresh * scale), color, 1)
        cv2.circle(frame, m, 4, color, -1)
        if best_tip:
            cv2.line(frame, m, (int(best_tip[0]), int(best_tip[1])), color, 2)

    with S.lock:
        txt = f"FPS {S.fps:4.1f}  infer {S.infer_ms:4.0f}ms (hand {S.hand_ms:3.0f} face {S.face_ms:3.0f})  bites {S.count}"
        state = "BITE" if S.in_bite else ("finger + chewing" if near and chewing else "finger, no chewing" if near else "")
    cv2.rectangle(frame, (0, 0), (w, 48), (0, 0, 0), -1)
    cv2.putText(frame, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, white, 1)
    r = f"{ratio:.2f}" if ratio is not None else "-"
    c = f"{chew:.3f}" if chew is not None else "-"
    cv2.putText(frame, f"finger {r} / {args.thresh}    chew {c} / {args.chew}", (8, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, white, 1)
    if state:
        cv2.putText(frame, state, (8, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)


# ---------------------------------------------------------------- web (debug only)
async def stream_app(scope, receive, send):
    """
    Raw ASGI MJPEG endpoint. Written by hand (not StreamingResponse) so every
    send has a timeout: if the browser/tunnel stalls (VPN, WiFi drop), the
    viewer is dropped instead of frames piling up forever.
    """
    if scope["type"] != "http":
        return
    with S.lock:
        if S.viewers >= MAX_VIEWERS:
            full = True
        else:
            full = False
            S.viewers += 1
    if full:
        await send({"type": "http.response.start", "status": 503, "headers": [(b"content-type", b"text/plain")]})
        await send({"type": "http.response.body", "body": b"too many viewers - close other tabs"})
        return

    # Watch for the browser closing the tab / the tunnel dropping.
    disconnected = asyncio.Event()

    async def watch_disconnect():
        while True:
            msg = await receive()
            if msg["type"] == "http.disconnect":
                disconnected.set()
                return

    watcher = asyncio.create_task(watch_disconnect())
    try:
        await send({"type": "http.response.start", "status": 200, "headers": [
            (b"content-type", b"multipart/x-mixed-replace; boundary=frame"),
            (b"cache-control", b"no-store"),
        ]})
        last = None
        while S.running and not disconnected.is_set():
            t = time.monotonic()
            with S.lock:
                jpg = S.jpeg
            if jpg is not None and jpg is not last:
                last = jpg
                chunk = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                await asyncio.wait_for(
                    send({"type": "http.response.body", "body": chunk, "more_body": True}),
                    timeout=STREAM_SEND_TIMEOUT,
                )
            await asyncio.sleep(max(0.0, 1.0 / STREAM_FPS - (time.monotonic() - t)))
    except (asyncio.TimeoutError, OSError, RuntimeError, Exception):
        pass   # stalled or disconnected viewer: just drop it
    finally:
        watcher.cancel()
        with S.lock:
            S.viewers -= 1
            if S.viewers == 0:
                S.jpeg = None   # drop the last frame from memory when nobody watches


def make_app():
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    page = """<!doctype html><meta charset=utf-8><title>Overseer debug</title>
<style>body{background:#111;color:#eee;font:16px system-ui;margin:16px}img{max-width:100%;border:1px solid #333}
#c{font-size:48px;font-weight:700}</style>
<h3>The Overseer &mdash; debug view (localhost only)</h3>
<div>Bites: <span id=c>0</span> &nbsp; <span id=s></span></div>
<img src="/stream/">
<script>
setInterval(async()=>{try{const r=await (await fetch('/stats')).json();
c.textContent=r.count; s.textContent=`fps ${r.fps} · infer ${r.infer_ms}ms · finger ${r.ratio ?? '-'} · chew ${r.chew ?? '-'}`;}catch(e){}},500);
</script>"""

    @app.get("/", response_class=HTMLResponse)
    def index():
        return page

    @app.get("/stats")
    def stats():
        with S.lock:
            return {
                "count": S.count, "fps": round(S.fps, 1), "infer_ms": round(S.infer_ms, 1),
                "hand_ms": round(S.hand_ms, 1), "face_ms": round(S.face_ms, 1),
                "ratio": None if S.ratio is None else round(S.ratio, 2),
                "chew": None if S.chew is None else round(S.chew, 3),
                "near": S.near, "in_bite": S.in_bite, "viewers": S.viewers,
            }

    app.mount("/stream", stream_app)
    return app


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Nail-biting detector prototype")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--thresh", type=float, default=0.35, help="fingertip-mouth distance / eye-corner distance")
    ap.add_argument("--chew", type=float, default=0.05, help="min mouth movement (lip gap or jaw range / face size)")
    ap.add_argument("--chew-window", type=float, default=1.5, help="seconds of mouth history to look at")
    ap.add_argument("--hold", type=float, default=1.0, help="seconds finger at mouth before it can count")
    ap.add_argument("--gap", type=float, default=0.4, help="seconds of dropout tolerated inside one bite")
    ap.add_argument("--face-memory", type=float, default=1.0, help="seconds to remember mouth position when the face is hidden")
    ap.add_argument("--hands", type=int, default=1, help="max hands to track (1 is much faster on a Pi 4)")
    ap.add_argument("--idle-skip", type=int, default=2, help="when no hand is visible, run the hand model every Nth frame")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-web", action="store_true", help="terminal only, no debug server")
    ap.add_argument("-q", "--quiet", dest="verbose", action="store_false", help="don't print the stats line every 2s")
    args = ap.parse_args()

    worker = threading.Thread(target=vision_loop, args=(args,), daemon=True)
    worker.start()

    # Don't start the web page until the camera works - fail loudly instead.
    while not S.camera_ready.wait(0.2):
        if not S.running or not worker.is_alive():
            return

    try:
        if args.no_web:
            while worker.is_alive():
                time.sleep(0.5)
        else:
            import uvicorn
            print(f"Debug view on http://127.0.0.1:{args.port}  (tunnel: ssh -L {args.port}:localhost:{args.port} george@overseer)")
            # 127.0.0.1, NOT 0.0.0.0: only processes on the Pi (or an SSH tunnel) can connect.
            # timeout_graceful_shutdown: on Ctrl+C, don't wait forever for open video streams.
            uvicorn.run(make_app(), host="127.0.0.1", port=args.port, log_level="warning",
                        timeout_graceful_shutdown=2)
    except KeyboardInterrupt:
        pass
    finally:
        S.running = False
        worker.join(timeout=3)
        print(f"Stopped. Total bites this run: {S.count}")


if __name__ == "__main__":
    main()
