"""Bluetooth speaker helper (Sony XB100 via BlueALSA).

Usage:
    python pi/speaker.py              # connect + play the bite alert
    python pi/speaker.py --make-beep  # (re)generate pi/audio/bite_alert.wav
    python pi/speaker.py path.wav     # connect + play a specific file

Import from other scripts:
    from speaker import Speaker
    spk = Speaker()
    spk.ensure_connected()
    spk.play()            # non-blocking; ignored if already playing
"""

import math
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path

SPEAKER_MAC = "88:92:CC:C4:AF:53"
AUDIO_DIR = Path(__file__).resolve().parent / "audio"
ALERT_WAV = AUDIO_DIR / "bite_alert.wav"

# 100 ms ALSA buffer instead of the ~500 ms default: lower bite-to-sound latency.
APLAY_BUFFER_US = 100_000


def _run(cmd, timeout=10):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except subprocess.TimeoutExpired:
        return ""


class Speaker:
    def __init__(self, mac=SPEAKER_MAC):
        self.mac = mac
        self.device = f"bluealsa:DEV={mac},PROFILE=a2dp"
        self._proc = None

    def is_connected(self):
        return "Connected: yes" in _run(["bluetoothctl", "info", self.mac])

    def ensure_connected(self, attempts=4):
        """Connect if needed. Returns True when connected. Backoff: 1, 2, 4 s."""
        if self.is_connected():
            return True
        for i in range(attempts):
            _run(["bluetoothctl", "connect", self.mac], timeout=15)
            time.sleep(1.5)  # let BlueALSA register the A2DP transport
            if self.is_connected():
                return True
            if i < attempts - 1:
                time.sleep(2 ** i)
        return False

    def is_playing(self):
        return self._proc is not None and self._proc.poll() is None

    def play(self, path=ALERT_WAV):
        """Start playback without blocking. Skips if a sound is already playing."""
        if self.is_playing():
            return False
        self._proc = subprocess.Popen(
            ["aplay", "-q", "-D", self.device, "-B", str(APLAY_BUFFER_US), str(path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,  # BlueALSA plugin is very chatty on stderr
        )
        return True

    def wait(self):
        if self._proc is not None:
            return self._proc.wait()


def make_beep(path=ALERT_WAV, rate=48000):
    """Two quick 1.2 kHz beeps (~0.4 s total): sharp, hard to ignore, not painful."""
    tone_s, gap_s, freq, amp = 0.15, 0.08, 1200, 0.6
    frames = bytearray()

    def tone(seconds):
        n = int(rate * seconds)
        fade = int(rate * 0.005)  # 5 ms fade in/out avoids clicks
        for i in range(n):
            env = min(1.0, i / fade, (n - i) / fade)
            v = int(32767 * amp * env * math.sin(2 * math.pi * freq * i / rate))
            frames.extend(struct.pack("<hh", v, v))

    def silence(seconds):
        frames.extend(b"\x00\x00\x00\x00" * int(rate * seconds))

    tone(tone_s); silence(gap_s); tone(tone_s); silence(0.02)

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))
    return path


def main():
    args = sys.argv[1:]
    if args and args[0] == "--make-beep":
        print(f"Wrote {make_beep()}")
        return

    path = Path(args[0]) if args else ALERT_WAV
    if not path.exists():
        if path == ALERT_WAV:
            make_beep()
        else:
            sys.exit(f"No such file: {path}")

    spk = Speaker()
    t0 = time.monotonic()
    if not spk.ensure_connected():
        sys.exit("Could not connect to speaker. Is it on and in range?")
    print(f"Connected ({time.monotonic() - t0:.2f}s). Playing {path.name}...")
    spk.play(path)
    rc = spk.wait()
    print("Done." if rc == 0 else f"aplay exited with {rc}")


if __name__ == "__main__":
    main()
