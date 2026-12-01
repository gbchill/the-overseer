#!/usr/bin/env python3
"""
eval_replay.py - re-score a recorded --eval session with different bite rules.

bite_watch.py --eval logs one row of numbers per frame (no images). This replays
the same decision rule over those rows, so thresholds can be tuned offline
instead of re-recording a session for every tweak.

Run:
  python pi/eval_replay.py data/eval/session_X.csv                  # current defaults
  python pi/eval_replay.py data/eval/session_X.csv --hold 0.5        # try a value
  python pi/eval_replay.py data/eval/session_X.csv --grid            # search, best first

Keep DEFAULTS and replay() in sync with the decision block in bite_watch.py.
Small differences vs. the live run are expected: each scenario is replayed from
a clean state, and transition frames (between scenarios) aren't recorded.
"""

import argparse
import csv
import itertools
from collections import deque

# Same defaults as bite_watch.py
DEFAULTS = dict(thresh=0.30, hold=0.7, gap=0.4, chew=0.06, chew_window=1.5, near_frac=0.8)


def load(path):
    def num(x):
        return None if x in ("", None) else float(x)

    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ("t", "ratio", "lip_gap", "jaw"):
            r[k] = num(r[k])
    return rows


def replay(rows, thresh, hold, gap, chew, chew_window, near_frac):
    """Returns {label: number of alerts fired}."""
    fires = {}
    mouth_hist, near_hist = deque(), deque()
    near_since, last_near, in_bite, label = None, 0.0, False, None
    for r in rows:
        if r["label"] != label:   # new scenario: start clean
            label = r["label"]
            fires.setdefault(label, 0)
            mouth_hist.clear(); near_hist.clear()
            near_since, in_bite = None, False
        t = r["t"]

        if r["lip_gap"] is not None:
            mouth_hist.append((t, r["lip_gap"], r["jaw"]))
        while mouth_hist and t - mouth_hist[0][0] > chew_window:
            mouth_hist.popleft()

        near = r["ratio"] is not None and r["ratio"] < thresh
        near_hist.append((t, near))
        while t - near_hist[0][0] > hold:
            near_hist.popleft()
        frac = sum(n for _, n in near_hist) / len(near_hist)

        if near:
            last_near = t
            if near_since is None:
                near_since = t
        elif near_since is not None and t - last_near > gap:
            near_since, in_bite = None, False

        if near_since is None or in_bite:
            continue
        s = [m for m in mouth_hist if m[0] >= near_since]
        if len(s) < 3:
            continue
        mv = max(max(m[1] for m in s) - min(m[1] for m in s), max(m[2] for m in s) - min(m[2] for m in s))
        if t - near_since >= hold and mv >= chew and near and frac >= near_frac:
            in_bite = True
            fires[label] += 1
    return fires


def score(fires):
    bites = {k: v for k, v in fires.items() if k.startswith("bite")}
    other = {k: v for k, v in fires.items() if not k.startswith("bite")}
    tp, fp = sum(bites.values()), sum(other.values())
    caught = sum(1 for v in bites.values() if v)
    return tp, fp, caught, len(bites)


def report(fires, params):
    tp, fp, caught, nb = score(fires)
    print("params: " + "  ".join(f"{k}={v}" for k, v in params.items()))
    for k, v in fires.items():
        tag = ("caught" if v else "MISSED") if k.startswith("bite") else ("ok" if not v else "FALSE ALARM")
        print(f"  {k:<14}{v:>4}   {tag}")
    prec = f"{100 * tp / (tp + fp):.0f}%" if tp + fp else "-"
    print(f"bite scenarios caught {caught}/{nb}   alerts in bites {tp}   false alarms {fp}   precision {prec}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", help="session CSV(s) from bite_watch.py --eval")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=float, default=v)
    ap.add_argument("--grid", action="store_true", help="search a parameter grid, print the best 15")
    args = ap.parse_args()

    rows_by_file = [load(p) for p in args.csv]

    def run(params):
        total = {}
        for rows in rows_by_file:
            for k, v in replay(rows, **params).items():
                total[k] = total.get(k, 0) + v
        return total

    if not args.grid:
        params = {k: getattr(args, k) for k in DEFAULTS}
        report(run(params), params)
        return

    grid = dict(thresh=(0.25, 0.30, 0.35), hold=(0.5, 0.7, 0.9), chew=(0.05, 0.06, 0.07),
                near_frac=(0.0, 0.6, 0.8, 0.9))
    results = []
    for combo in itertools.product(*grid.values()):
        params = {**DEFAULTS, **dict(zip(grid, combo))}
        tp, fp, caught, nb = score(run(params))
        results.append((-caught, fp, -tp, params))
    results.sort(key=lambda x: x[:3])
    print(f"{'thresh':>7}{'hold':>6}{'chew':>6}{'nfrac':>7}   caught  bites  FP")
    for c, fp, tp, p in results[:15]:
        print(f"{p['thresh']:>7}{p['hold']:>6}{p['chew']:>6}{p['near_frac']:>7}   {-c:>6}  {-tp:>5}  {fp:>2}")


if __name__ == "__main__":
    main()
