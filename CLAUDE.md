# The Overseer — Desk Habit Breaker

Personal accountability system on a Raspberry Pi. The current focus (v1, started Nov 30 2026) is a **desk habit breaker**: catch nail biting (and, secondarily, phone pickups) at my desk in real time, play an alert, and log events so I can see patterns. Full spec: `docs/problem-statement.md`.

Earlier Overseer features (morning alarm, WiFi monitor) already exist on this Pi. Don't break them.

## Hardware
- Raspberry Pi 4 Model B (8GB), Raspberry Pi OS (Bookworm/Trixie), boots to CLI (no desktop)
- USB webcam in a fixed position facing me at the desk
- Sony XB100 Bluetooth speaker
- Hostname `overseer`, user `george`. I connect over SSH / VS Code Remote SSH from a Windows PC

## Pipeline (all on the Pi)
1. **Capture** webcam frames at ~640×480
2. **Detect**: MediaPipe Hands (21 landmarks, fingertips) + Face Mesh (lip outline)
3. **Decide**: a bite = any fingertip within a face-size-normalized distance of the mouth for ≥ ~1 s
4. **Alert**: sound through the Bluetooth speaker, repeated while the bite continues
5. **Log**: SQLite (`events`, `sessions` tables, see below)
6. **Dashboard**: small FastAPI web app, LAN only, password protected
7. Runs as a systemd service: starts on boot, restarts on crash, runs as a non-admin user

False positives to handle: chin/cheek resting on hand, drinking/eating, scratching face or adjusting glasses, hands passing briefly in front of the face.

Secondary: lightweight object detector for "cell phone", logged as a separate event type.

## Targets
Precision ≥ 90%, recall ≥ 85%, bite-to-alert < 1.5 s, uptime ≥ 99% during desk hours, ≥ 50% fewer daily bites vs. baseline week after 6 weeks.

## Data model
- `events`: id, event_type (`bite` | `phone`), start_time, end_time, duration_sec, confidence, alert_fired
- `sessions`: id, start_time, end_time, mode (`baseline` | `active`), optional_tag (e.g. "math homework")

## Hard rules (privacy and security)
- **Never write frames or video to disk.** Process in memory and discard. No image debugging dumps, either.
- **No video stream endpoint.** Nothing on the network can view the camera.
- Store only event data (timestamps, durations, types, confidence).
- Dashboard binds to the LAN only, behind a password. No port forwarding; remote access only via Tailscale if ever needed.
- ufw: deny incoming except SSH and the dashboard from the local subnet.
- SSH key-only, no root login.

## Settled decisions (don't re-litigate)
- Stay on Raspberry Pi OS.
- Bluetooth audio uses **BlueALSA**, not PipeWire/WirePlumber (that was unreliable). Play with `aplay -D bluealsa file.wav`. MP3s must be converted first: `mpg123 -w out.wav in.mp3`.
- WiFi is managed by NetworkManager (`nmcli` / `nmtui`). WiFi power saving is disabled in `/etc/NetworkManager/conf.d/wifi-powersave-off.conf`.
- Backend framework: FastAPI.
- Changing network config over SSH can drop the connection. Warn me before doing it.

## Current phase: running unattended in active mode (logging + systemd service done)
Done so far (prototype in `pi/bite_watch.py`):
- **Detection:** lite hand model (legacy `mp.solutions.hands`, `model_complexity=0`, ~47 ms) + face model, run in parallel threads: ~12 FPS with a hand up. Bite rule: fingertip within `--thresh 0.30` face-widths of the mouth in ≥ 80% of the last `--hold 0.7` s (and on the firing frame) **and** mouth movement ≥ `--chew 0.06`. Mouth-to-beep ≈ 1.2–1.3 s.
- **Alerts:** `pi/speaker.py` keeps one always-on `aplay` stream of silence to the XB100 and mixes the beep in (no per-beep wake-up; the speaker doesn't auto-sleep). Beep repeats every `--repeat 2` s while a bite lasts. PipeWire/WirePlumber are masked for my user so BlueALSA owns Bluetooth; the morning alarm also plays via `aplay -D bluealsa`.
- **Accuracy tooling:** `bite_watch.py --eval` runs a guided 11-scenario session and logs per-frame numbers (no images) to `data/eval/` (gitignored). `pi/eval_replay.py` re-scores session CSVs with other parameters (`--grid` to search). Second session (unseen data): 3/3 bite scenarios caught, 0 false alarms.

- **Logging:** `pi/eventlog.py` (SQLite, one writer thread). Events carry a `session_id`; a session = a stretch at the desk (face seen, ends after `--away 300` s without one), `end_time` refreshed every minute. Times are UTC ISO 8601. `confidence` is a 0..1 heuristic (finger steadiness + chew strength), not a probability. Summary: `eventlog.py --db <path>`.
- **Labeling (ground truth):** `wrong` tags the most recent untagged bite as a false alarm (`events.label`; refuses bites > 15 min old without `--force`), `missed` records a bite that didn't beep (`misses` table); both take `--undo`. Wrappers in `deploy/bin/`, installed to `/usr/local/bin`, run `eventlog.py` as `overseer` via sudo (it owns the DB). Schema v2, migrated automatically by the service or the CLI. Summary shows wrong/missed/prec/recall per day: prec = (bites − wrong)/bites, recall = (bites − wrong)/(bites − wrong + missed). Untagged = assumed correct, so prec reads slightly high.
- **Modes:** `--mode active` (default, beeps) / `--mode baseline` (log only, speaker untouched).
- **Service:** `overseer-bite-watch.service`, installed/updated by `deploy/install.sh` (re-run after every code change). Runs as system user `overseer` (groups video, audio) from `/opt/overseer` (copied Python 3.12 + venv from `requirements.lock` + copy of `pi/`), DB at `/var/lib/overseer/overseer.db`. Type=notify + watchdog, Restart=always, no IP sockets (IPAddressDeny=any), `--no-web`. Currently `--mode active` (baseline week skipped by choice on Dec 1 2026, so there's no pre-alert baseline; compare the first active week against later weeks instead). Stop it before dev/eval runs (it holds the camera).
- **Morning alarm:** `overseer-morning-alarm.timer` fires daily at 08:00 and starts `overseer-morning-alarm.service` (`pi/face_monitor.py`: plays `alarm_time.wav` until a face is seen, max 2 plays). That unit has `Conflicts=` the bite watcher (stops it to free the camera) and `OnSuccess=`/`OnFailure=` restarts it. Same user and hardening. Note: if you've stopped the watcher for dev, the 08:00 alarm will start it again afterwards. Test: `sudo systemctl start overseer-morning-alarm.service`.

Next step:
1. Collect a week of real data, then the dashboard. Phone detection and the Desk Sentinel arm (`docs/ideas.md`) come after.

Open question: in eval session 2, the chin-rest and hands-around scenarios showed a hand in only ~1% of frames. Check whether the hand model misses a hand resting on the chin, because baseline counts could miss bites if it does.

- One allowed exception to "no video stream": a **debug view bound to 127.0.0.1 only**, viewed from the PC via `ssh -L 8000:localhost:8000 george@overseer`. Frames are JPEG-encoded in RAM only while a browser is watching, never written to disk. Remove or disable it before the systemd service.

## Environment notes
- Use a Python venv for the project. Check that MediaPipe has an aarch64 wheel for the Pi's Python version before building around it, and say so if it doesn't.
- **MediaPipe 1.x crashes on the Pi 4** ("compiled with aes enabled"): the BCM2711 has no ARMv8 crypto extensions. The system Python is 3.13, which only gets 1.x wheels, so `.venv` uses **Python 3.12 (installed via `uv`) + MediaPipe 0.10.18**. That combination is verified working (~7 FPS, ~135 ms inference for hands + face at 640×480). Rebuild with `uv venv -p 3.12 .venv && uv pip install -r requirements.txt`.
- Keep the Pi fast: low resolution, skip frames if needed, measure FPS and latency.

## How I like to work
- Concise, direct guidance. Explain the *why* behind choices (security, performance, tradeoffs).
- Iterative: one step at a time, I test it live, report back, then we refine.
- When you return code, return the full file, not a diff snippet.
