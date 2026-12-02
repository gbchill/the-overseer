# Problem Statement

## The problem

I bite my nails at my desk, and almost always when I'm deep in focused work. It's bad for hygiene and health (it's an easy way to get sick), and because it happens on autopilot, willpower alone hasn't worked: I usually don't notice I'm doing it.

## The approach

Habit-reversal training, the standard behavioural treatment for nail biting, starts with **awareness**: catching the habit every time it happens, in the moment. That's the part a computer can do reliably and a person can't. So the goal is a device that:

1. **Notices** a bite in real time and tells me immediately, with a short sound, so I become aware of it while it's happening.
2. **Measures** it, logging every event so I can see when and how often it happens and whether it's improving.

## Requirements

- **Detection:** a webcam at my desk; a bite is a fingertip at the mouth for about a second while the mouth is moving.
- **Avoid false alarms** for the common look-alikes: chin or cheek resting on a hand, drinking or eating, scratching my face or adjusting glasses, and hands briefly passing in front of my face.
- **Alert:** a sound through a Bluetooth speaker, repeated while the bite continues.
- **Logging:** events (type, start/end, duration, confidence, whether an alert fired) and desk sessions, so the rate can be measured per hour at the desk.
- **Runs unattended:** on a Raspberry Pi 4, starts on boot, recovers from crashes.
- **Secondary:** detect picking up my phone, logged as a separate event type.

## Privacy constraints

The camera faces me all day, so privacy is a hard requirement, not a feature:

- Frames are processed in memory and discarded. No images or video are ever written to disk.
- Nothing on the network can view the camera. Only event data (timestamps, durations, types) is stored.
- Any dashboard is LAN-only and password-protected.

## Success criteria

| Metric | Target |
|---|---|
| Precision (alerts that were real bites) | ≥ 90% |
| Recall (bites that were caught) | ≥ 85% |
| Bite-to-alert latency | < 1.5 s |
| Uptime during desk hours | ≥ 99% |
| Daily bites after 6 weeks, vs. the first week | ≥ 50% fewer |
