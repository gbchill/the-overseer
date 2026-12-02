# The Overseer

A Raspberry Pi that watches my desk and beeps at me when I bite my nails.

<p align="center">
  <img src="docs/demo.gif" alt="Debug view: a hand near the face is tracked, the bite-zone ring fills while a fingertip stays at the mouth, then the view turns red and the bite counter goes to 1" width="760">
  <br>
  <sub>Staged demo, recorded from the local debug view. A hand near the face is tracked but ignored; a fingertip held at the mouth while chewing fills the hold ring and fires an alert.</sub>
</p>

I bite my nails when I'm locked into deep work, usually without noticing. Habit-reversal research says the first step to breaking a habit like this is *awareness*: noticing every time it happens. So I built a device that notices for me. A webcam feeds a computer-vision pipeline running entirely on a Raspberry Pi 4; when a fingertip stays at my mouth while my jaw is moving, a Bluetooth speaker beeps within about a second, and the event is logged so I can see patterns over weeks.

It runs 24/7 as a hardened systemd service. No frame ever touches the disk or the network.

## How it works

```mermaid
flowchart LR
    cam[USB webcam<br/>640×480] --> hands[MediaPipe Hands<br/>21 landmarks]
    cam --> face[MediaPipe Face Mesh<br/>lip outline]
    hands --> rule{Bite rule}
    face --> rule
    rule -->|bite| spk[Bluetooth speaker<br/>BlueALSA]
    rule -->|event| db[(SQLite)]
```

**Detection.** Two MediaPipe models run in parallel threads on every frame: a lite hand-landmark model (~47 ms) and a face-mesh model for the mouth. That gives ~12 FPS on the Pi's CPU with no accelerator.

**The bite rule.** "Hand near face" alone would fire constantly, so a bite requires all three:

1. A fingertip is within 0.30 face-widths of the mouth. Normalising by face size makes the threshold work whether I'm leaning in or sitting back.
2. That's true in ≥ 80% of frames over the last 0.7 s, which rejects hands passing in front of the face.
3. The mouth is moving (lip/jaw motion ≥ a threshold), which rejects resting a finger on my lips while thinking, chin-on-hand, and adjusting glasses.

All three thresholds are command-line flags, tuned against recorded sessions (see [Evaluation](#evaluation)).

**Alerting.** The speaker keeps one always-open audio stream of silence and mixes the beep into it. Opening a new Bluetooth stream per beep meant a process start and an A2DP wake-up on every alert, and between alerts the speaker would auto-sleep and drop the link. A persistent stream removes both problems. The beep repeats every 2 s while the bite continues.

**Logging.** Each bite is stored with start/end time, duration, a 0–1 confidence score, and whether an alert fired. Desk *sessions* (face present, ending after 5 min away) are logged too, so bites can be reported per hour at the desk rather than per day.

## Results so far

| Metric | Target | Current |
|---|---|---|
| Mouth-to-beep latency | < 1.5 s | ~1.2–1.3 s |
| Frame rate (Pi 4 CPU) | real-time | ~12 FPS with a hand in view |
| Held-out eval session | | 3/3 bites caught, 0 false alarms across 11 scenarios |
| Precision / recall on real use | ≥ 90% / ≥ 85% | being measured (tagging started Dec 2026) |
| Bite reduction after 6 weeks | ≥ 50% | started Dec 2026 |

The eval session is small. Real-world precision and recall are being measured now: two terminal commands, `wrong` (a beep that wasn't a bite) and `missed` (a bite that didn't beep), label events as they happen, and the daily summary reports precision and recall from those tags.

## Evaluation

Tuning a detector by watching it live is guesswork, so I built an offline loop:

- `bite_watch.py --eval` walks through 11 scripted scenarios (real bites, chin resting, drinking, scratching, glasses, hands passing the face) and records per-frame *numbers*: landmark distances, mouth motion, timestamps. No images are recorded.
- `eval_replay.py` re-scores those recordings under different thresholds, with `--grid` to search the parameter space. Parameters were tuned on one session and checked on a second, unseen one.

Requiring the finger to be near in 80% of the window cut false alarms on the first session from 16 to 6 without missing any real bites. On the held-out session, the final rule had none.

## Privacy and security

A camera pointed at my face all day had to be designed carefully:

- **Frames never leave RAM.** No images or video are written to disk, including debug dumps. Only event data is stored.
- **No network exposure.** The service runs with `IPAddressDeny=any`, so it cannot open IP sockets at all, even by mistake. The development debug view binds to `127.0.0.1` only and is reached through an SSH tunnel.
- **Least privilege.** It runs as a dedicated `overseer` system user (camera and audio groups only) from a read-only copy of the code, with `ProtectSystem=strict`, `ProtectHome`, an empty capability set, and the rest of systemd's sandboxing options.
- **Reliability.** `Type=notify` with a 60 s watchdog: if the camera loop hangs, systemd kills and restarts it.

## Morning alarm

The project started as a wake-up enforcer, and that still runs. A systemd timer fires at 08:00, stops the detector to free the camera, and plays an alarm until a face is detected at the desk. Then the detector restarts automatically (`Conflicts=` + `OnSuccess=`/`OnFailure=`).

## Tech stack

Python 3.12 · MediaPipe 0.10 · OpenCV · SQLite · systemd · BlueALSA · Raspberry Pi OS on a Pi 4 (8 GB)

One hardware lesson: MediaPipe 1.x crashes on the Pi 4 because its CPU (BCM2711) lacks the ARMv8 crypto extensions the wheels are compiled for. The fix was pinning Python 3.12 (via `uv`) and MediaPipe 0.10.18.

## Repository layout

```
pi/
  bite_watch.py      detector: capture, landmarks, bite rule, alerts, logging
  speaker.py         always-on Bluetooth audio stream with mixed-in alerts
  eventlog.py        SQLite event/session log + summary report
  eval_replay.py     offline re-scoring and grid search over recorded sessions
  face_monitor.py    morning alarm
deploy/
  install.sh                      install/update everything under /opt/overseer
  overseer-bite-watch.service     hardened detector service
  overseer-morning-alarm.{service,timer}
docs/
  problem-statement.md, ideas.md
```

## Running it

On a Raspberry Pi 4 with a USB webcam and a Bluetooth speaker paired through BlueALSA:

```bash
uv venv -p 3.12 .venv && uv pip install -r requirements.txt
# put hand_landmarker.task and face_landmarker.task (MediaPipe model files) in pi/models/

.venv/bin/python pi/bite_watch.py --mode baseline   # try it: log only, no beeps
deploy/install.sh                                   # install as a service
.venv/bin/python pi/eventlog.py --db /var/lib/overseer/overseer.db   # daily summary
wrong     # right after a beep that wasn't a bite: tag it as a false alarm
missed    # right after a bite that didn't beep: record the miss
```

## Roadmap

- **Dashboard**: a small FastAPI app on the LAN, password-protected, showing bites per desk-hour over time
- **Phone detection**: a lightweight object detector logging phone pickups as a separate event type
- **Desk Sentinel**: a physical interruption using an SO-ARM101 robot arm ([ideas](docs/ideas.md))
