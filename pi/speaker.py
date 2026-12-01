"""Bluetooth speaker helper (Sony XB100 via BlueALSA).

Keeps ONE aplay process streaming silence to the speaker all the time and
mixes the beep in when asked. Why:
  - no process start / A2DP transport wake-up per beep -> lower alert latency
  - the speaker never sees "no audio", so it doesn't auto-sleep or drop the link
Cost: the speaker's battery drains a bit faster (it's always receiving audio).

Usage:
    python pi/speaker.py              # connect + play the bite alert
    python pi/speaker.py --make-beep  # (re)generate pi/audio/bite_alert.wav
    python pi/speaker.py path.wav     # connect + play a specific file (48 kHz stereo 16-bit)

Import from other scripts:
    from speaker import Speaker
    spk = Speaker()
    spk.ensure_connected()   # also (re)starts the silent stream
    spk.play()               # non-blocking; ignored if a beep is already playing
"""

import math
import struct
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

SPEAKER_MAC = "88:92:CC:C4:AF:53"
AUDIO_DIR = Path(__file__).resolve().parent / "audio"
ALERT_WAV = AUDIO_DIR / "bite_alert.wav"

RATE, CHANNELS, SAMPLE_BYTES = 48000, 2, 2           # the XB100's native A2DP format
FRAME_BYTES = CHANNELS * SAMPLE_BYTES
CHUNK = (RATE // 100) * FRAME_BYTES                  # 10 ms of audio per write
SILENCE = b"\x00" * CHUNK
# ALSA buffer: how far ahead of the speaker we write. Smaller = a beep starts
# sooner after play(); too small = audible dropouts. 100 ms is a safe middle.
APLAY_BUFFER_US = 100_000
RESTART_MIN_S = 2.0                                  # don't respawn aplay more often than this


def _run(cmd, timeout=10):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except subprocess.TimeoutExpired:
        return ""


def load_pcm(path):
    """Read a WAV into raw PCM bytes. Must match the stream format (48 kHz, stereo, 16-bit)."""
    with wave.open(str(path), "rb") as w:
        fmt = (w.getframerate(), w.getnchannels(), w.getsampwidth())
        if fmt != (RATE, CHANNELS, SAMPLE_BYTES):
            raise ValueError(f"{path.name} is {fmt}, need {(RATE, CHANNELS, SAMPLE_BYTES)}. "
                             f"Convert: ffmpeg -i in -ar 48000 -ac 2 -sample_fmt s16 out.wav")
        return w.readframes(w.getnframes())


class Speaker:
    def __init__(self, mac=SPEAKER_MAC, sound=ALERT_WAV):
        self.mac = mac
        self.device = f"bluealsa:DEV={mac},PROFILE=a2dp"
        self._beep = load_pcm(sound)
        self._lock = threading.Lock()
        self._pending = b""        # audio still to be written; silence when empty
        self._proc = None
        self._writer = None
        self._last_start = 0.0

    # ------------------------------------------------------------ connection
    def is_connected(self):
        return "Connected: yes" in _run(["bluetoothctl", "info", self.mac])

    def ensure_connected(self, attempts=4):
        """Connect if needed (backoff 1, 2, 4 s) and make sure the stream runs. True when ready."""
        for i in range(attempts):
            if self.is_connected():
                break
            _run(["bluetoothctl", "connect", self.mac], timeout=15)
            time.sleep(1.5)  # let BlueALSA register the A2DP transport
            if self.is_connected():
                break
            if i < attempts - 1:
                time.sleep(2 ** i)
        else:
            return False
        return self._ensure_stream()

    # ------------------------------------------------------------ stream
    def stream_alive(self):
        return self._proc is not None and self._proc.poll() is None

    def _ensure_stream(self):
        if self.stream_alive():
            return True
        now = time.monotonic()
        if now - self._last_start < RESTART_MIN_S:
            return False
        self._last_start = now
        self._proc = subprocess.Popen(
            ["aplay", "-q", "-D", self.device, "-t", "raw", "-f", "S16_LE",
             "-c", str(CHANNELS), "-r", str(RATE), "-B", str(APLAY_BUFFER_US), "-"],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,  # BlueALSA plugin is very chatty on stderr
        )
        self._writer = threading.Thread(target=self._write_loop, args=(self._proc,), daemon=True)
        self._writer.start()
        time.sleep(0.2)
        return self.stream_alive()

    def _write_loop(self, proc):
        """Feed aplay 10 ms at a time. aplay blocks once its buffer is full, which paces us at real time."""
        try:
            while proc.poll() is None:
                with self._lock:
                    if self._pending:
                        chunk, self._pending = self._pending[:CHUNK], self._pending[CHUNK:]
                    else:
                        chunk = SILENCE
                if len(chunk) < CHUNK:
                    chunk += SILENCE[len(chunk):]
                proc.stdin.write(chunk)
        except (BrokenPipeError, OSError, ValueError):
            pass   # speaker went away; ensure_connected() will start a new stream
        finally:
            with self._lock:
                self._pending = b""

    # ------------------------------------------------------------ playback
    def is_playing(self):
        with self._lock:
            return bool(self._pending)

    def play(self, pcm=None):
        """Queue the beep (or given PCM) into the running stream. Non-blocking.
        Returns False if a sound is still playing or the stream is down."""
        if not self.stream_alive() and not self._ensure_stream():
            return False
        with self._lock:
            if self._pending:
                return False
            self._pending = pcm if pcm is not None else self._beep
        return True

    def wait(self):
        """Block until the queued sound has been written out (plus the buffer)."""
        while self.is_playing() and self.stream_alive():
            time.sleep(0.01)
        time.sleep(APLAY_BUFFER_US / 1e6)

    def close(self):
        if self._proc is not None:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
            self._proc.terminate()
            self._proc.wait(timeout=2)
            self._proc = None


def make_beep(path=ALERT_WAV, rate=RATE):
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
        w.setnchannels(CHANNELS)
        w.setsampwidth(SAMPLE_BYTES)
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

    spk = Speaker(sound=path)
    t0 = time.monotonic()
    if not spk.ensure_connected():
        sys.exit("Could not connect to speaker. Is it on and in range?")
    print(f"Connected + stream up ({time.monotonic() - t0:.2f}s). Playing {path.name}...")
    t = time.perf_counter()
    spk.play()
    print(f"play() returned in {(time.perf_counter() - t) * 1000:.1f} ms")
    spk.wait()
    spk.close()
    print("Done.")


if __name__ == "__main__":
    main()
