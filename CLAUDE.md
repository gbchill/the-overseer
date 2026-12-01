# The Overseer — Desk Habit Breaker

Personal accountability system on a Raspberry Pi. The current focus (v1, started Nov 30 2026) is a **desk habit breaker**: catch nail biting (and, secondarily, phone pickups) at my desk in real time, play an alert, and log events so I can see patterns. Full spec: `docs/problem-statement.md`.

Earlier Overseer features (6:30 AM alarm cron, WiFi monitor) already exist on this Pi. Don't break them.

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

## Current phase: prototype (`pi/bite_watch.py`)
- **No audio yet.** Count bites and print them; no alerts, no SQLite.
- One allowed exception to "no video stream": a **debug view bound to 127.0.0.1 only**, viewed from the PC via `ssh -L 8000:localhost:8000 george@overseer`. Frames are JPEG-encoded in RAM only while a browser is watching, never written to disk. Remove or disable it before the systemd service.

## Environment notes
- Use a Python venv for the project. Check that MediaPipe has an aarch64 wheel for the Pi's Python version before building around it, and say so if it doesn't.
- **MediaPipe 1.x crashes on the Pi 4** ("compiled with aes enabled"): the BCM2711 has no ARMv8 crypto extensions. The system Python is 3.13, which only gets 1.x wheels, so `.venv` uses **Python 3.12 (installed via `uv`) + MediaPipe 0.10.18**. That combination is verified working (~7 FPS, ~135 ms inference for hands + face at 640×480). Rebuild with `uv venv -p 3.12 .venv && uv pip install -r requirements.txt`.
- Keep the Pi fast: low resolution, skip frames if needed, measure FPS and latency.

## How I like to work
- Concise, direct guidance. Explain the *why* behind choices (security, performance, tradeoffs).
- Iterative: one step at a time, I test it live, report back, then we refine.
- When you return code, return the full file, not a diff snippet.
