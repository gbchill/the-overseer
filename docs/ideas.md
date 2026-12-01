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

## Speed
- Overclock the Pi 4 to 1.8–2.0 GHz (≈15–20% faster). Needs a heatsink/fan, a reboot, and a stability check.
- Run two hand-model instances on alternate frames (~14–16 FPS while my hand is up, but ~3 cores and more heat).
- Hardware: Pi 5 (2–3× CPU), or an AI accelerator (Hailo / Coral) with different models.

## Accuracy
- Small learned classifier (logistic regression / tiny tree) on windowed features from `--eval` sessions, instead of hand-tuned thresholds.
