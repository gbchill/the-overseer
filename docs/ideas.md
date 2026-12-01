# Ideas (future, not planned yet)

## Consequences / accountability

### Photo email to Dad at 5 bites
If I hit 5 bites (per day? per session? decide later), email photos of me biting my nails to my father. Embarrassment as the deterrent.

**Conflicts with a hard rule:** "Never write frames or video to disk." This would need a deliberate, narrow exception, e.g.:
- Capture a frame only at the moment of a bite, only once the count is at 4+ (so most days nothing is ever captured).
- Keep the frames in RAM, attach them to the email, send, then discard. Never save them to the SD card.
- Use a dedicated sending account / app password stored outside git (`.env`, already gitignored). Not my main Gmail password.
- Opt-in switch (`--consequence`) plus a daily cap, so a bug can't send 50 emails.
- Think about false positives first: precision has to be high before an innocent sip of water gets mailed to Dad.

## Desk Sentinel: physical interruption with the SO-ARM101 arm
A closed loop: the Pi detects a bite (or phone in hand during focus mode), logs it to SQLite, plays the Bluetooth cue, **and** commands the SO-ARM101 follower arm to do a safe, **non-contact** interruption:
- a crisp desk tap (tap-tap-tap) on a small block, or
- swinging a foam/cardboard "FOCUS" paddle into the lane between my hands and my phone.

Why: it hits the habit where it happens, and it's a strong resume/interview story. It combines on-device CV, event logging, privacy/security hardening, and real-time actuation, with real numbers to talk about (latency, false positives, % habit reduction).

Build order:
1. Pi vision + SQLite logging + Bluetooth cue (in progress: detection + audio done, SQLite next).
2. Arm safety first: hard joint limits and a workspace box in code, so the arm only ever moves within its own desk zone.
3. Trigger → motion: a JSON/HTTP or serial event from Pi to arm controller (desk tap / phone-lane block), then tune against look-alikes (chin rests, sips of water).

Safety / design notes:
- Workspace must physically exclude my face and arms: limits enforced in the arm controller, not just on the Pi side, so a bad message can't move it out of its zone.
- Low speed/torque limits plus a physical e-stop (power switch within reach). Fails safe to "do nothing" on lost connection.
- Rate-limit actions (e.g. one motion per bite event, cooldown), so a detection glitch can't make it flail.
- Precision matters even more here: a false positive with a moving arm is far more annoying than a beep. Ship the arm only after the detector clears ~90% precision.
- The arm endpoint must be LAN-only/authenticated like the dashboard (or a direct USB serial link, which avoids the network entirely).

## Speed
- Overclock the Pi 4 to 1.8–2.0 GHz (≈15–20% faster). Needs a heatsink/fan, a reboot, and a stability check.
- Run two hand-model instances on alternate frames (~14–16 FPS while my hand is up, but ~3 cores and more heat).
- Hardware: Pi 5 (2–3× CPU), or an AI accelerator (Hailo / Coral) with different models.

## Accuracy
- Small learned classifier (logistic regression / tiny tree) on windowed features from `--eval` sessions, instead of hand-tuned thresholds.
