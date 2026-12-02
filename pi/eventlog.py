#!/usr/bin/env python3
"""
eventlog.py - SQLite event log for the Overseer (events + sessions + labels).

Only event data is stored: timestamps, durations, types, confidence. Never pixels.

Writes go through ONE background thread with a queue, so a slow SD-card fsync
(10-50 ms) never stalls the camera loop. Callers get a small local key back
right away and use it for later updates; the writer maps it to the row id.

Times are stored as ISO 8601 UTC text with offset, e.g. 2026-12-01T16:08:00.123+00:00.
SQLite's date functions read that directly: date(start_time, 'localtime').

Tables:
  sessions  one stretch of time at the desk (face seen, ends after --away s without a face)
  events    one bite (or later: phone pickup); session_id links it to its session.
            label = 'wrong' when I tagged it as a false alarm (NULL = counted as correct)
  misses    a bite that did NOT trigger, reported by me

Show a summary (default), or label from the terminal:
  .venv/bin/python pi/eventlog.py                                # dev DB (data/overseer.db)
  .venv/bin/python pi/eventlog.py --db /var/lib/overseer/overseer.db
  ... wrong            tag the most recent untagged bite as a false alarm (again: the one before)
  ... wrong --undo     remove the most recent 'wrong' tag
  ... missed           record a bite that didn't beep, now
  ... missed --undo    remove the most recent miss
On the Pi these are installed as the `wrong` and `missed` commands (deploy/bin/).

Precision = (bites - wrong) / bites.  Recall = (bites - wrong) / (bites - wrong + missed).
"""

import argparse
import itertools
import queue
import sqlite3
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "overseer.db"   # gitignored
SCHEMA_VERSION = 2
WRONG_MAX_AGE_S = 15 * 60   # `wrong` on an older bite needs --force (avoid tagging the wrong one by accident)

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id           INTEGER PRIMARY KEY,
    start_time   TEXT NOT NULL,
    end_time     TEXT,              -- refreshed every minute while running, so a crash leaves a sane value
    mode         TEXT NOT NULL CHECK (mode IN ('baseline', 'active')),
    optional_tag TEXT
);
CREATE TABLE IF NOT EXISTS events (
    id           INTEGER PRIMARY KEY,
    session_id   INTEGER REFERENCES sessions(id),
    event_type   TEXT NOT NULL CHECK (event_type IN ('bite', 'phone')),
    start_time   TEXT NOT NULL,     -- finger arrived at the mouth
    end_time     TEXT,              -- finger last at the mouth (NULL while ongoing / if the process died mid-bite)
    duration_sec REAL,
    confidence   REAL,              -- 0..1 heuristic score, not a calibrated probability
    alert_fired  INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS misses (
    id           INTEGER PRIMARY KEY,
    time         TEXT NOT NULL,     -- when I reported it (the bite was just before)
    session_id   INTEGER REFERENCES sessions(id)
);
CREATE INDEX IF NOT EXISTS events_start ON events(start_time);
CREATE INDEX IF NOT EXISTS sessions_start ON sessions(start_time);
CREATE INDEX IF NOT EXISTS misses_time ON misses(time);
"""


def iso(ts):
    """Unix time -> ISO 8601 UTC string with milliseconds."""
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="milliseconds")


def wall(mono):
    """time.monotonic() value -> Unix time. The detector works in monotonic time (immune to clock jumps)."""
    return time.time() - (time.monotonic() - mono)


def connect(path):
    con = sqlite3.connect(str(path), timeout=10)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def migrate(con):
    """Create/upgrade the schema. Idempotent; safe to run from the service and the CLI."""
    with con:
        con.executescript(SCHEMA)
        cols = {row[1] for row in con.execute("PRAGMA table_info(events)")}
        # v2: labels. ADD COLUMN works in place for a nullable column, even with a CHECK.
        if "label" not in cols:
            con.execute("ALTER TABLE events ADD COLUMN label TEXT CHECK (label IN ('wrong'))")
        if "label_time" not in cols:
            con.execute("ALTER TABLE events ADD COLUMN label_time TEXT")   # when it was tagged (for --undo)
        con.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


class EventLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Create the schema here, in the caller's thread: a bad path or
        # permission problem fails at startup instead of silently later.
        con = connect(self.path)
        migrate(con)
        con.close()

        self._q = queue.Queue()
        self._keys = itertools.count(1)
        self._thread = threading.Thread(target=self._run, name="eventlog", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ public API (non-blocking)
    def start_session(self, mode, start_ts, tag=None):
        key = next(self._keys)
        self._q.put(("start_session", key, mode, iso(start_ts), tag))
        return key

    def touch_session(self, key, end_ts):
        """Set the session's end_time (called every minute while present, and when it ends)."""
        self._q.put(("touch_session", key, iso(end_ts)))

    def start_event(self, event_type, start_ts, session_key=None, confidence=None):
        key = next(self._keys)
        self._q.put(("start_event", key, event_type, iso(start_ts), session_key, confidence))
        return key

    def end_event(self, key, start_ts, end_ts, confidence=None):
        self._q.put(("end_event", key, iso(end_ts), round(max(0.0, end_ts - start_ts), 2), confidence))

    def mark_alert(self, key):
        self._q.put(("mark_alert", key))

    def close(self, timeout=5):
        """Flush everything queued, then stop the writer."""
        self._q.put(None)
        self._thread.join(timeout)

    # ------------------------------------------------------------ writer thread
    def _run(self):
        con = connect(self.path)
        rowid = {}    # local key -> row id
        while True:
            op = self._q.get()
            if op is None:
                break
            try:
                with con:   # one transaction per operation
                    self._apply(con, rowid, op)
            except sqlite3.Error as e:
                # Never take the detector down because of the log; report and go on.
                print(f"WARNING: event log write failed ({op[0]}): {e}", file=sys.stderr)
        con.close()

    @staticmethod
    def _apply(con, rowid, op):
        kind, key, *a = op
        if kind == "start_session":
            mode, start, tag = a
            rowid[key] = con.execute(
                "INSERT INTO sessions (start_time, end_time, mode, optional_tag) VALUES (?, ?, ?, ?)",
                (start, start, mode, tag)).lastrowid
        elif kind == "touch_session":
            con.execute("UPDATE sessions SET end_time = ? WHERE id = ?", (a[0], rowid.get(key)))
        elif kind == "start_event":
            event_type, start, session_key, confidence = a
            rowid[key] = con.execute(
                "INSERT INTO events (session_id, event_type, start_time, confidence) VALUES (?, ?, ?, ?)",
                (rowid.get(session_key), event_type, start, confidence)).lastrowid
        elif kind == "end_event":
            end, duration, confidence = a
            con.execute("UPDATE events SET end_time = ?, duration_sec = ?, confidence = COALESCE(?, confidence) "
                        "WHERE id = ?", (end, duration, confidence, rowid.get(key)))
        elif kind == "mark_alert":
            con.execute("UPDATE events SET alert_fired = 1 WHERE id = ?", (rowid.get(key),))


# ---------------------------------------------------------------- labeling CLI
def _open_rw(path):
    if not Path(path).exists():
        sys.exit(f"No database at {path}")
    con = connect(path)
    migrate(con)
    return con


def _local(iso_text):
    return datetime.fromisoformat(iso_text).astimezone().strftime("%H:%M:%S")


def tag_wrong(path, undo=False, force=False):
    con = _open_rw(path)
    with con:
        if undo:
            row = con.execute("SELECT id, start_time FROM events WHERE label = 'wrong' "
                              "ORDER BY label_time DESC LIMIT 1").fetchone()
            if not row:
                sys.exit("Nothing to undo: no bite is tagged as wrong.")
            con.execute("UPDATE events SET label = NULL, label_time = NULL WHERE id = ?", (row[0],))
            print(f"Removed the false-alarm tag from the bite at {_local(row[1])}.")
            return
        row = con.execute("SELECT id, start_time, duration_sec, confidence FROM events "
                          "WHERE event_type = 'bite' AND label IS NULL "
                          "ORDER BY start_time DESC LIMIT 1").fetchone()
        if not row:
            sys.exit("No untagged bite to mark.")
        eid, start, dur, conf = row
        age = time.time() - datetime.fromisoformat(start).timestamp()
        if age > WRONG_MAX_AGE_S and not force:
            sys.exit(f"The most recent untagged bite was {age / 60:.0f} min ago ({_local(start)}). "
                     f"Use --force if you really mean that one.")
        con.execute("UPDATE events SET label = 'wrong', label_time = ? WHERE id = ?", (iso(time.time()), eid))
    d = f"{dur:.1f} s" if dur is not None else "still open"
    c = f"conf {conf:.2f}" if conf is not None else "no conf"
    print(f"Marked bite at {_local(start)} ({d}, {c}) as a false alarm. Undo: wrong --undo")


def log_miss(path, undo=False):
    con = _open_rw(path)
    with con:
        if undo:
            row = con.execute("SELECT id, time FROM misses ORDER BY time DESC LIMIT 1").fetchone()
            if not row:
                sys.exit("Nothing to undo: no misses recorded.")
            con.execute("DELETE FROM misses WHERE id = ?", (row[0],))
            print(f"Removed the miss recorded at {_local(row[1])}.")
            return
        # Link to the latest desk session (you're at the desk when you type this),
        # so the miss is counted under that session's day and mode.
        session = con.execute("SELECT id FROM sessions ORDER BY start_time DESC LIMIT 1").fetchone()
        now = iso(time.time())
        con.execute("INSERT INTO misses (time, session_id) VALUES (?, ?)", (now, session[0] if session else None))
    print(f"Recorded a missed bite at {_local(now)}. Undo: missed --undo")


# ---------------------------------------------------------------- summary CLI
def summary(path, days):
    if not Path(path).exists():
        sys.exit(f"No database at {path}")
    # Read-only: this never writes, and works for a user who can only read the file.
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)
    cols = {row[1] for row in con.execute("PRAGMA table_info(events)")}
    has_tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if "label" not in cols or "misses" not in has_tables:
        # Not migrated yet (the service migrates on its next start); show labels as zero.
        wrong_sql, miss_sql = "0", "0"
    else:
        wrong_sql = """(SELECT COUNT(*) FROM events e JOIN sessions x ON e.session_id = x.id
                         WHERE e.event_type = 'bite' AND e.label = 'wrong'
                           AND date(x.start_time, 'localtime') = s.day AND x.mode = s.mode)"""
        miss_sql = """(SELECT COUNT(*) FROM misses m JOIN sessions x ON m.session_id = x.id
                        WHERE date(x.start_time, 'localtime') = s.day AND x.mode = s.mode)"""

    print(f"{path}\n")
    print(f"{'day':<12}{'mode':<10}{'desk h':>7}{'bites':>7}{'per h':>7}{'alerts':>7}{'avg s':>7}"
          f"{'wrong':>7}{'missed':>7}{'prec':>7}{'recall':>7}")
    rows = con.execute(f"""
        WITH s AS (
            SELECT id, mode, date(start_time, 'localtime') AS day,
                   (julianday(end_time) - julianday(start_time)) * 24 AS hours
            FROM sessions)
        SELECT s.day, s.mode, SUM(s.hours),
               (SELECT COUNT(*) FROM events e JOIN sessions x ON e.session_id = x.id
                 WHERE e.event_type = 'bite' AND date(x.start_time, 'localtime') = s.day AND x.mode = s.mode),
               (SELECT SUM(alert_fired) FROM events e JOIN sessions x ON e.session_id = x.id
                 WHERE e.event_type = 'bite' AND date(x.start_time, 'localtime') = s.day AND x.mode = s.mode),
               (SELECT AVG(duration_sec) FROM events e JOIN sessions x ON e.session_id = x.id
                 WHERE e.event_type = 'bite' AND date(x.start_time, 'localtime') = s.day AND x.mode = s.mode),
               {wrong_sql},
               {miss_sql}
        FROM s
        WHERE s.day >= date('now', 'localtime', ?)
        GROUP BY s.day, s.mode ORDER BY s.day, s.mode
    """, (f"-{days} days",)).fetchall()
    for day, mode, hours, bites, alerts, avg, wrong, missed in rows:
        per_h = f"{bites / hours:.1f}" if hours and hours > 0.05 else "-"
        avg_s = f"{avg:.1f}" if avg is not None else "-"
        right = bites - wrong
        prec = f"{100 * right / bites:.0f}%" if bites else "-"
        recall = f"{100 * right / (right + missed):.0f}%" if right + missed else "-"
        print(f"{day:<12}{mode:<10}{hours or 0:>7.2f}{bites:>7}{per_h:>7}{alerts or 0:>7}{avg_s:>7}"
              f"{wrong:>7}{missed:>7}{prec:>7}{recall:>7}")
    if not rows:
        print("(no sessions yet)")
    print("\nprec = share of bites not tagged `wrong`; recall = caught / (caught + `missed`). "
          "Only meaningful on days you were tagging.")

    print("\nLast 10 events:")
    label_col = "label" if "label" in cols else "NULL"
    for start, etype, dur, conf, alert, label in con.execute(
            "SELECT datetime(start_time, 'localtime'), event_type, duration_sec, confidence, alert_fired, "
            f"{label_col} FROM events ORDER BY start_time DESC LIMIT 10"):
        d = f"{dur:.1f}s" if dur is not None else "open"
        c = f"{conf:.2f}" if conf is not None else "-"
        tags = " ".join(t for t in ("beeped" if alert else "", "WRONG" if label == "wrong" else "") if t)
        print(f"  {start}  {etype:<6}{d:>8}  conf {c}  {tags}")
    con.close()


def main():
    ap = argparse.ArgumentParser(description="Overseer event log: summary (default) and labeling")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--days", type=int, default=14, help="summary: how many days back to show")
    sub = ap.add_subparsers(dest="cmd")
    w = sub.add_parser("wrong", help="tag the most recent untagged bite as a false alarm")
    w.add_argument("--undo", action="store_true", help="remove the most recent 'wrong' tag")
    w.add_argument("--force", action="store_true", help=f"allow tagging a bite older than {WRONG_MAX_AGE_S // 60} min")
    m = sub.add_parser("missed", help="record a bite that didn't trigger an alert, now")
    m.add_argument("--undo", action="store_true", help="remove the most recent miss")
    args = ap.parse_args()

    if args.cmd == "wrong":
        tag_wrong(args.db, undo=args.undo, force=args.force)
    elif args.cmd == "missed":
        log_miss(args.db, undo=args.undo)
    else:
        summary(args.db, args.days)


if __name__ == "__main__":
    main()
