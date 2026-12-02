#!/usr/bin/env python3
"""
bite_watch.py - nail-biting detector (v0.4).

What it does:
  webcam -> MediaPipe HandLandmarker + FaceLandmarker
  A BITE is counted only when ALL are true:
    1. a fingertip is at the mouth   (distance / face size < --thresh)
       in >= --near-frac of the frames of the last --hold seconds, and right now
    2. the streak has lasted >= --hold seconds
    3. the mouth is moving           (lips or jaw open/close, "chewing", > --chew)
  Just resting a finger on your lips (thinking pose) does NOT count.
  On a bite, the Bluetooth speaker beeps, and repeats every --repeat s while it lasts.

Modes:
  --mode active    (default) log + beep
  --mode baseline  log only, no beep, the speaker is not touched (for the baseline week)

Logging (SQLite, see eventlog.py): every bite -> `events`; every stretch at the
desk (face seen, ends after --away s with no face) -> `sessions`.
Dev runs write to data/overseer.db; the systemd service writes to
/var/lib/overseer/overseer.db. --eval doesn't log to the DB.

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
  .venv/bin/python pi/bite_watch.py --no-sound    # count only, no beeps
  .venv/bin/python pi/bite_watch.py --eval        # guided accuracy session (see EVAL_SCRIPT)
  .venv/bin/python pi/bite_watch.py --mode baseline --no-web -q   # what the service runs
"""

import argparse
import asyncio
import csv
import math
import os
import signal
import socket
import sys
import threading
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from eventlog import DEFAULT_DB, EventLog, wall
from speaker import ALERT_WAV, Speaker, make_beep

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


EMPTY_HANDS = _NoHands()


class LiteHands:
    """
    Hand tracker using MediaPipe's legacy solutions API with the *lite* models
    (model_complexity=0). The Tasks HandLandmarker only ships the full model:
    on a Pi 4 that's ~94 ms/frame vs ~47 ms for lite, with the same detections
    in a side-by-side test. Exposes the same .detect_for_video() / .hand_landmarks
    shape as the Tasks API so the rest of the code doesn't care which is used.
    """

    class _Result:
        __slots__ = ("hand_landmarks",)

        def __init__(self, hand_landmarks):
            self.hand_landmarks = hand_landmarks

    def __init__(self, num_hands):
        self._h = mp.solutions.hands.Hands(
            static_image_mode=False,   # track between frames (cheap) instead of re-detecting
            max_num_hands=num_hands,
            model_complexity=0,        # lite palm + landmark models
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def detect_for_video(self, image, ts):
        res = self._h.process(image.numpy_view())
        return self._Result([list(h.landmark) for h in (res.multi_hand_landmarks or [])])

    def close(self):
        self._h.close()   # stand-in result for frames where the hand model is skipped

EVAL_DIR = Path(__file__).resolve().parent.parent / "data" / "eval"   # numbers only, gitignored
# (label, seconds, what to do). "bite_*" labels are positives; everything else should NOT fire.
EVAL_SCRIPT = [
    ("idle",          20, "Sit normally, hands away from your face. Look at the screen."),
    ("talk",          20, "Talk / read out loud. Hands away from your face."),
    ("bite_right",    30, "BITE your nails, RIGHT hand. Switch fingers a few times."),
    ("finger_rest",   20, "Finger resting on your lips (thinking pose). Don't chew, don't talk."),
    ("chin_rest",     20, "Rest your chin / cheek on your hand. Shift around a bit."),
    ("drink",         20, "Drink from a cup or bottle a few times (mime it if you have none)."),
    ("scratch",       20, "Scratch your face, rub your eyes, touch your nose, adjust glasses."),
    ("pass_by",       20, "Move your hands around in front of your face, reach past it."),
    ("bite_left",     30, "BITE your nails, LEFT hand. Switch fingers a few times."),
    ("phone",         20, "Hold your phone up near your face, scroll, maybe pretend to call."),
    ("bite_subtle",   30, "Subtle biting: small, quick nibbles, the way you do it without thinking."),
]
EVAL_GAP_S = 5            # transition between scenarios (not recorded)
EVAL_FIELDS = ["t", "label", "hand", "face", "ratio", "best_finger", "tips_near", "in_lips",
               "palm_mouth", "palm_chin", "lip_gap", "jaw", "chew", "near", "in_bite", "fired", "fps"]
PALM_PTS = (0, 5, 9, 13, 17)   # wrist + the 4 knuckles

SESSION_TOUCH_S = 60    # refresh the open session's end_time this often (crash -> at most 1 min lost)
CAMERA_LOST_S = 10      # no frames for this long -> exit with an error so systemd restarts us
WATCHDOG_PING_S = 5     # tell systemd we're alive (from the camera loop, so a hung loop gets restarted)

SPEAKER_CHECK_S = 30    # while idle, check the speaker link this often (reconnect BEFORE a bite, not during)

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
        self.bite_t = 0.0         # monotonic time the current bite was detected
        self.event_key = None     # event-log key of the current bite (for alert_fired)
        self.alerts = 0           # beeps played this run
        self.speaker_ok = None    # None = sound disabled
        self.label = None         # current eval scenario (None = not recording)
        self.running = True
        self.exit_code = 0        # nonzero -> systemd sees a failure and restarts us
        self.camera_ready = threading.Event()


S = State()


def sd_notify(msg):
    """
    Talk to systemd (Type=notify): READY=1 once the camera + models work,
    WATCHDOG=1 regularly. Same protocol as libsystemd's sd_notify(), no
    dependency. Does nothing when not started by systemd.
    """
    addr = os.environ.get("NOTIFY_SOCKET")
    if not addr:
        return
    if addr.startswith("@"):
        addr = "\0" + addr[1:]   # abstract socket namespace
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            s.connect(addr)
            s.sendall(msg.encode())
    except OSError:
        pass


# ---------------------------------------------------------------- geometry
def px(lm, w, h):
    """MediaPipe gives coordinates in 0..1; convert to pixels so x and y use the same scale."""
    return (lm.x * w, lm.y * h)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def timed(fn, image, ts):
    """Run one detector call and return (result, milliseconds)."""
    t = time.perf_counter()
    res = fn(image, ts)
    return res, (time.perf_counter() - t) * 1000


def hand_face_features(hand_res, last_face, chin, w, h, thresh):
    """
    Extra per-frame numbers for the accuracy study (all divided by face size):
      tips_near   how many fingertips are within thresh of the mouth
      in_lips     signed distance of the best fingertip to the lip outline (+ = inside)
      palm_mouth  closest wrist/knuckle to the mouth  (chin resting: knuckles close)
      palm_chin   closest wrist/knuckle to the chin
      best_finger 0=thumb .. 4=pinky, the fingertip closest to the mouth
    """
    f = {"tips_near": 0, "in_lips": None, "palm_mouth": None, "palm_chin": None, "best_finger": None}
    if not last_face or not hand_res.hand_landmarks:
        return f
    mouth, scale, lip_pts, _ = last_face
    hull = cv2.convexHull(np.array(lip_pts, dtype=np.float32))
    best = None
    for hand in hand_res.hand_landmarks:
        for k, i in enumerate(FINGERTIPS):
            p = px(hand[i], w, h)
            r = dist(p, mouth) / scale
            if r < thresh:
                f["tips_near"] += 1
            if best is None or r < best:
                best = r
                f["best_finger"] = k
                f["in_lips"] = cv2.pointPolygonTest(hull, (float(p[0]), float(p[1])), True) / scale
        for i in PALM_PTS:
            p = px(hand[i], w, h)
            pm = dist(p, mouth) / scale
            f["palm_mouth"] = pm if f["palm_mouth"] is None else min(f["palm_mouth"], pm)
            if chin is not None:
                pc = dist(p, chin) / scale
                f["palm_chin"] = pc if f["palm_chin"] is None else min(f["palm_chin"], pc)
    return f


def eval_script():
    """Walk the user through EVAL_SCRIPT, setting S.label while each scenario runs."""
    total = sum(d for _, d, _ in EVAL_SCRIPT) + EVAL_GAP_S * len(EVAL_SCRIPT)
    print(f"\n=== ACCURACY SESSION: {len(EVAL_SCRIPT)} scenarios, about {total // 60} min {total % 60} s ===")
    for n, (label, secs, what) in enumerate(EVAL_SCRIPT, 1):
        print(f"\n[{n}/{len(EVAL_SCRIPT)}] NEXT ({EVAL_GAP_S}s): {what}")
        time.sleep(EVAL_GAP_S)
        if not S.running:
            return
        print(f"    >>> GO: {label.upper()} for {secs}s")
        with S.lock:
            S.label = label
        end = time.monotonic() + secs
        while S.running and time.monotonic() < end:
            time.sleep(0.1)
        with S.lock:
            S.label = None
        print("    stop.")
    print("\n=== SESSION DONE ===")
    S.running = False


def confidence(ev, args, near_frac=None):
    """
    0..1 heuristic score for one bite (NOT a calibrated probability), stored so
    later we can check whether low-score events are the false alarms:
      half: how steadily the finger stayed at the mouth during the bite
      half: how strong the mouth movement was, relative to --chew (2x threshold = full marks)
    """
    steady = ev["near"] / ev["frames"] if ev["frames"] else (near_frac if near_frac is not None else 1.0)
    chew = min(1.0, (ev["chew_peak"] or 0.0) / (2 * args.chew))
    return round(0.5 * steady + 0.5 * chew, 3)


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
def run_vision(args, rec, log):
    """Thread entry: any crash in the camera loop ends the process with an error (-> systemd restart)."""
    try:
        vision_loop(args, rec, log)
    except Exception:
        traceback.print_exc()
        S.exit_code = 1
        S.running = False


def vision_loop(args, rec=None, log=None):
    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # USB cams deliver MJPG faster than raw YUYV
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always grab the newest frame, don't queue stale ones
    if not cap.isOpened() or not cap.read()[0]:
        print(f"ERROR: cannot open camera {args.camera}. Is another program using it? Check: fuser -v /dev/video{args.camera}")
        S.exit_code = 1
        S.running = False
        cap.release()
        return

    # VIDEO mode: synchronous calls, and MediaPipe tracks landmarks between frames
    # (cheaper than re-detecting the hand/face from scratch every frame).
    # 1 hand = once found, MediaPipe only *tracks* it and skips the expensive
    # full-image palm search. With 2, it keeps searching for the 2nd hand
    # every frame whenever only one is visible.
    if args.hand_model == "lite":
        hands = LiteHands(args.hands)
    else:
        hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(HAND_MODEL)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=args.hands,
        ))
    face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(FACE_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    ))
    S.camera_ready.set()   # models loaded too: safe to start the web view / eval prompts
    sd_notify("READY=1")

    # The face model runs on its own thread, in parallel with the hand model.
    # MediaPipe releases the GIL during inference, so the two use separate CPU
    # cores and a frame costs max(hand, face) instead of hand + face.
    face_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="face")

    t0 = time.monotonic()
    last_ts = -1
    near_since = None        # when the current "finger near mouth" streak started
    last_near = 0.0          # last time a finger was near (for flicker tolerance)
    last_face = None         # (mouth_pt, scale, lip_pts, time) - a hand over the mouth often hides the face
    mouth_hist = deque()     # (time, lip_gap, jaw) samples, normalized by face size
    near_hist = deque()      # (time, near) over the last --hold seconds
    frames, fps_t = 0, time.monotonic()
    last_print = 0.0
    last_encode = 0.0
    last_hand_seen = 0.0
    idle_tick = 0
    hand_ms = face_ms = 0.0
    chin = None              # chin point (px), for the chin-rest feature
    last_frame = time.monotonic()
    last_ping = 0.0
    # event log state
    session = None           # event-log key of the open desk session
    last_face_seen = 0.0
    last_touch = 0.0
    event = None             # event-log key of the open bite
    ev = None                # stats of the open bite, for its confidence score

    print(f"Watching. mode={args.mode} hand={args.hand_model} thresh={args.thresh} chew={args.chew} "
          f"hold={args.hold}s near-frac={args.near_frac}  Ctrl+C to stop.")
    while S.running:
        ok, frame = cap.read()
        if not ok:
            if time.monotonic() - last_frame > CAMERA_LOST_S:
                print(f"ERROR: no frames from camera {args.camera} for {CAMERA_LOST_S}s (unplugged?). Exiting.")
                S.exit_code = 1
                S.running = False
                break
            time.sleep(0.05)
            continue
        h, w = frame.shape[:2]
        now = time.monotonic()
        last_frame = now
        if now - last_ping >= WATCHDOG_PING_S:
            last_ping = now
            sd_notify("WATCHDOG=1")

        # --- detect ------------------------------------------------------
        t_inf = time.perf_counter()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int((now - t0) * 1000)
        if ts <= last_ts:      # VIDEO mode requires strictly increasing timestamps
            ts = last_ts + 1
        last_ts = ts
        # Hand visible (or seen in the last second): run both models every frame.
        # No hand: the hand model is doing its slow palm search (~120 ms), so run
        # it every --idle-skip frames. The face model only rides along on those
        # frames: with no hand near the mouth we just need to know where the
        # mouth is, and in parallel it costs nothing extra.
        idle = now - last_hand_seen > 1.0
        idle_tick += 1
        run_hand = not idle or idle_tick % args.idle_skip == 0
        run_face = run_hand or last_face is None
        face_fut = face_pool.submit(timed, face.detect_for_video, image, ts) if run_face else None
        if run_hand:
            hand_res, hand_ms = timed(hands.detect_for_video, image, ts)
            if hand_res.hand_landmarks:
                last_hand_seen = now
        else:
            hand_res, hand_ms = EMPTY_HANDS, 0.0
        face_res, face_ms = face_fut.result() if face_fut else (None, 0.0)
        infer_ms = (time.perf_counter() - t_inf) * 1000   # wall time: max(hand, face), not the sum

        # --- face: mouth point, face size, mouth opening -----------------
        lip_gap = jaw = None
        face_now = face_res is not None and bool(face_res.face_landmarks)
        if face_now:
            fl = face_res.face_landmarks[0]
            lip_pts = [px(fl[i], w, h) for i in LIP_IDX]
            mouth = (sum(p[0] for p in lip_pts) / len(lip_pts), sum(p[1] for p in lip_pts) / len(lip_pts))
            scale = max(dist(px(fl[LEFT_EYE_OUTER], w, h), px(fl[RIGHT_EYE_OUTER], w, h)), 1.0)
            lip_gap = dist(px(fl[UPPER_LIP_INNER], w, h), px(fl[LOWER_LIP_INNER], w, h)) / scale
            jaw = dist(px(fl[NOSE_TIP], w, h), px(fl[CHIN], w, h)) / scale
            mouth_hist.append((now, lip_gap, jaw))
            last_face = (mouth, scale, lip_pts, now)
            chin = px(fl[CHIN], w, h)
        elif face_res is not None and last_face and now - last_face[3] > args.face_memory:
            last_face = None   # face gone too long - stop trusting the old position
        while mouth_hist and now - mouth_hist[0][0] > args.chew_window:
            mouth_hist.popleft()

        # --- desk session: starts when a face shows up, ends after --away s without one
        if log is not None:
            if face_now:
                last_face_seen = now
                if session is None:
                    session = log.start_session(args.mode, wall(now))
                    last_touch = now
                    print(f"[{datetime.now():%H:%M:%S}] session started ({args.mode})")
                elif now - last_touch >= SESSION_TOUCH_S:
                    log.touch_session(session, wall(now))
                    last_touch = now
            elif session is not None and now - last_face_seen > args.away and event is None:
                log.touch_session(session, wall(last_face_seen))
                session = None
                print(f"[{datetime.now():%H:%M:%S}] session ended (no face for {args.away:.0f}s)")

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
        # How steadily the finger has been at the mouth. A hand passing by or a
        # scratch only flickers "near" for a few frames; a bite stays there.
        near_hist.append((now, near))
        while now - near_hist[0][0] > args.hold:
            near_hist.popleft()
        near_frac = sum(n for _, n in near_hist) / len(near_hist)
        if near:
            last_near = now
            if near_since is None:
                near_since = now
        elif near_since is not None and now - last_near > args.gap:
            # streak over (allow brief detection dropouts of up to --gap seconds)
            if S.in_bite:
                print(f"  ...ended after {last_near - near_since:.1f}s")
            if event is not None:
                log.end_event(event, wall(near_since), wall(last_near), confidence(ev, args))
                event = ev = None
            near_since = None
            with S.lock:
                S.in_bite = False

        # --- mouth movement, measured only while the finger is there -----
        # Only frames since the finger arrived count, so talking *before*
        # touching your mouth doesn't make a resting finger look like a bite.
        chew = chew_activity(mouth_hist, near_since) if near_since is not None else chew_activity(mouth_hist, 0)
        chewing = chew is not None and chew >= args.chew

        fired = False
        if (near_since is not None and not S.in_bite
                and now - near_since >= args.hold and chewing
                and near and near_frac >= args.near_frac):
            fired = True
            if log is not None:
                # Logged when it FIRES (not when it ends), so a crash mid-bite still keeps it.
                # start_time = when the finger arrived, not when the rule fired.
                ev = {"frames": 0, "near": 0, "chew_peak": chew}
                event = log.start_event("bite", wall(near_since), session, confidence(ev, args, near_frac))
            with S.lock:
                S.in_bite = True
                S.bite_t = now
                S.event_key = event
                S.count += 1
                n = S.count
            print(f"[{datetime.now():%H:%M:%S}] BITE #{n}  (finger at mouth {now - near_since:.1f}s, "
                  f"ratio={ratio if ratio is not None else float('nan'):.2f}, chew={chew:.3f})")

        if ev is not None:
            ev["frames"] += 1
            ev["near"] += near
            if chew is not None:
                ev["chew_peak"] = max(ev["chew_peak"], chew)

        # --- eval recording: numbers only, never pixels ---------------------
        if rec is not None:
            with S.lock:
                label, in_bite, fps_now = S.label, S.in_bite, S.fps
            if label:
                f = hand_face_features(hand_res, last_face, chin, w, h, args.thresh)
                rec.writerow({
                    "t": round(now - t0, 3), "label": label,
                    "hand": int(bool(hand_res.hand_landmarks)), "face": int(face_now),
                    "ratio": None if ratio is None else round(ratio, 4),
                    "best_finger": f["best_finger"], "tips_near": f["tips_near"],
                    "in_lips": None if f["in_lips"] is None else round(f["in_lips"], 4),
                    "palm_mouth": None if f["palm_mouth"] is None else round(f["palm_mouth"], 4),
                    "palm_chin": None if f["palm_chin"] is None else round(f["palm_chin"], 4),
                    "lip_gap": None if lip_gap is None else round(lip_gap, 4),
                    "jaw": None if jaw is None else round(jaw, 4),
                    "chew": None if chew is None else round(chew, 4),
                    "near": int(near), "in_bite": int(in_bite), "fired": int(fired),
                    "fps": round(fps_now, 1),
                })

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

    # Shutting down: close whatever is open so durations/end times are right.
    if log is not None:
        if event is not None:
            log.end_event(event, wall(near_since), wall(last_near), confidence(ev, args))
        if session is not None:
            log.touch_session(session, wall(last_face_seen))
    cap.release()
    face_pool.shutdown(wait=True)
    hands.close()
    face.close()


# ---------------------------------------------------------------- alert loop
def alert_loop(args, spk, log=None):
    """
    Own thread, so Bluetooth (connects can block for seconds) never stalls the camera.
    Polls S.in_bite every 20 ms: beep at bite start, then every --repeat s while it lasts.
    """
    ok = spk.ensure_connected()
    with S.lock:
        S.speaker_ok = ok
    print("Speaker connected." if ok else "WARNING: speaker not connected - will keep retrying.")

    last_beep = 0.0
    last_check = time.monotonic()
    beeped_for = None            # bite_t of the bite we already beeped for
    while S.running:
        now = time.monotonic()
        with S.lock:
            in_bite, bite_t, event_key = S.in_bite, S.bite_t, S.event_key

        if in_bite:
            first = beeped_for != bite_t
            if (first or now - last_beep >= args.repeat) and spk.play():
                last_beep = now
                with S.lock:
                    S.alerts += 1
                if first:
                    beeped_for = bite_t
                    if log is not None and event_key is not None:
                        log.mark_alert(event_key)
                    # queued into the live stream; it reaches the speaker within ~0.1 s (ALSA buffer)
                    print(f"  ALERT  (detect->queued {1000 * (now - bite_t):.0f} ms)")
        elif now - last_check >= SPEAKER_CHECK_S and not spk.is_playing():
            # Idle: verify the link so a reconnect never delays a real alert.
            last_check = now
            ok = spk.ensure_connected(attempts=1)   # also restarts the silent stream if it died
            with S.lock:
                was, S.speaker_ok = S.speaker_ok, ok
            if ok != was:
                print("Speaker reconnected." if ok else "WARNING: speaker disconnected.")
        time.sleep(0.02)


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
        spk = {None: "off", True: "ok", False: "DOWN"}[S.speaker_ok]
        txt = f"FPS {S.fps:4.1f}  infer {S.infer_ms:4.0f}ms  bites {S.count}  spk {spk}"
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
                "alerts": S.alerts, "speaker_ok": S.speaker_ok,
            }

    app.mount("/stream", stream_app)
    return app


# ---------------------------------------------------------------- eval summary
def print_eval_summary(path):
    """Per scenario: did the CURRENT rules fire? Bites should, everything else shouldn't."""
    rows = list(csv.DictReader(open(path)))
    if not rows:
        print(f"No rows recorded in {path}")
        return
    print(f"\nRecorded {len(rows)} frames -> {path}")
    print(f"{'scenario':<14}{'frames':>7}{'fps':>6}{'hand%':>7}{'face%':>7}{'near%':>7}{'fired':>7}   verdict")
    tp = fp = missed = 0
    for label, *_ in EVAL_SCRIPT:
        r = [x for x in rows if x["label"] == label]
        if not r:
            continue
        n = len(r)
        fired = sum(int(x["fired"]) for x in r)
        pct = lambda k: 100 * sum(int(x[k]) for x in r) / n
        fps = sum(float(x["fps"]) for x in r) / n
        if label.startswith("bite"):
            verdict = "OK (caught)" if fired else "MISSED"
            tp += fired
            missed += not fired
        else:
            verdict = "OK" if not fired else f"FALSE ALARM x{fired}"
            fp += fired
        print(f"{label:<14}{n:>7}{fps:>6.1f}{pct('hand'):>7.0f}{pct('face'):>7.0f}{pct('near'):>7.0f}{fired:>7}   {verdict}")
    prec = f"{100 * tp / (tp + fp):.0f}%" if tp + fp else "-"
    print(f"\nAlerts during bites: {tp}   false alarms: {fp}   bite scenarios missed: {missed}   precision: {prec}")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Nail-biting detector prototype")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--thresh", type=float, default=0.30, help="fingertip-mouth distance / eye-corner distance")
    ap.add_argument("--chew", type=float, default=0.06, help="min mouth movement (lip gap or jaw range / face size)")
    ap.add_argument("--chew-window", type=float, default=1.5, help="seconds of mouth history to look at")
    ap.add_argument("--hold", type=float, default=0.7, help="seconds finger at mouth before it can count")
    ap.add_argument("--near-frac", type=float, default=0.8,
                    help="fraction of frames in the last --hold seconds the finger must be near (kills flicker)")
    ap.add_argument("--gap", type=float, default=0.4, help="seconds of dropout tolerated inside one bite")
    ap.add_argument("--face-memory", type=float, default=1.0, help="seconds to remember mouth position when the face is hidden")
    ap.add_argument("--hand-model", choices=("lite", "full"), default="lite",
                    help="lite: ~2x faster hand landmarks (default); full: the Tasks model")
    ap.add_argument("--hands", type=int, default=1, help="max hands to track (1 is much faster on a Pi 4)")
    ap.add_argument("--idle-skip", type=int, default=2, help="when no hand is visible, run the hand model every Nth frame")
    ap.add_argument("--mode", choices=("active", "baseline"), default="active",
                    help="active: log + beep. baseline: log only, no beep, speaker untouched")
    ap.add_argument("--db", default=str(DEFAULT_DB), help="SQLite event log")
    ap.add_argument("--no-db", action="store_true", help="don't log events (implied by --eval)")
    ap.add_argument("--away", type=float, default=300,
                    help="seconds without a face before the desk session ends")
    ap.add_argument("--repeat", type=float, default=2.0, help="seconds between beeps while a bite continues")
    ap.add_argument("--no-sound", action="store_true", help="don't beep (count only)")
    ap.add_argument("--eval", action="store_true", help="guided accuracy session; logs numbers to data/eval/")
    ap.add_argument("--native-logs", action="store_true", help="show MediaPipe/TFLite C++ log output")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-web", action="store_true", help="terminal only, no debug server")
    ap.add_argument("-q", "--quiet", dest="verbose", action="store_false", help="don't print the stats line every 2s")
    args = ap.parse_args()

    # MediaPipe/TFLite C++ code spams warnings straight to file descriptor 2,
    # ignoring env vars. Point fd 2 at /dev/null, but give Python its own copy
    # of the real stderr first, so Python errors and tracebacks still show.
    if not args.native_logs:
        py_err = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        os.close(devnull)
        sys.stderr = os.fdopen(py_err, "w", buffering=1)

    # systemd stops us with SIGTERM: turn it into the same clean shutdown as Ctrl+C,
    # so the open bite/session get their end times.
    def on_sigterm(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_sigterm)

    if args.mode == "baseline":
        args.no_sound = True     # baseline = observe only; don't even hold the speaker stream open

    log = None
    if not (args.no_db or args.eval):
        log = EventLog(args.db)
        print(f"Logging events to {args.db}")

    rec = rec_file = rec_path = None
    if args.eval:
        args.verbose = False     # keep the terminal readable for the prompts
        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        rec_path = EVAL_DIR / f"session_{datetime.now():%Y%m%d_%H%M%S}.csv"
        rec_file = open(rec_path, "w", newline="")
        rec = csv.DictWriter(rec_file, fieldnames=EVAL_FIELDS)
        rec.writeheader()

    worker = threading.Thread(target=run_vision, args=(args, rec, log), daemon=True)
    worker.start()

    if not args.no_sound:
        if not ALERT_WAV.exists():
            make_beep()
        spk = Speaker()
        threading.Thread(target=alert_loop, args=(args, spk, log), daemon=True).start()

    # Don't start the web page until the camera works - fail loudly instead.
    while not S.camera_ready.wait(0.2):
        if not S.running or not worker.is_alive():
            if log is not None:
                log.close()
            sys.exit(S.exit_code or 1)

    try:
        if args.eval:
            threading.Thread(target=eval_script, daemon=True).start()
        if args.no_web or args.eval:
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
        worker.join(timeout=5)   # the camera loop closes the open bite/session on its way out
        if log is not None:
            log.close()          # flush queued writes
        if not args.no_sound:
            spk.close()
        if rec_file is not None:
            rec_file.close()
            print_eval_summary(rec_path)
        print(f"Stopped. Total bites this run: {S.count}, beeps: {S.alerts}")
    sys.exit(S.exit_code)


if __name__ == "__main__":
    main()
