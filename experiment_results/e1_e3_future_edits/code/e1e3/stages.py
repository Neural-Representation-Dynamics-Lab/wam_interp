"""What the full run consists of: every stage's units and where their results go. The scheduler, the workers and the
progress report all read this list.

    python -m e1e3.stages                 how far every stage is
"""
import json
import os
import time

from .common import WORK, failures, protocol

NAMES = {"fastwam": "Fast-WAM", "lingbot_va": "LingBot-VA", "openwam": "OpenWAM"}
TITLES = {"baseline": "normal episodes", "calibration": "edit strengths", "competence": "A  competence",
          "cells": "B-D one-chunk tests", "grasp": "E  grasps", "success": "F  success rates"}
# Seconds of one worker per unit and workers per GPU, for the first estimate; measured times replace them.
GUESS = {"baseline": {"lingbot_va": 200}, "calibration": {"fastwam": 20, "lingbot_va": 20, "openwam": 20},
         "competence": {"fastwam": 40, "lingbot_va": 200, "openwam": 120},
         "cells": {"fastwam": 180, "lingbot_va": 1200, "openwam": 260},
         "grasp": {"fastwam": 40, "lingbot_va": 200, "openwam": 50},
         "success": {"fastwam": 130, "lingbot_va": 700}}
WORKERS = {"fastwam": 3, "lingbot_va": 2, "openwam": 2}


def models():
    """The models that take part: OpenWAM only if it passed its gate in the smoke test."""
    chosen = os.environ.get("MODELS", "").split()
    if set(chosen) - set(NAMES):
        raise SystemExit(f"Unknown models {sorted(set(chosen) - set(NAMES))}; there are {', '.join(NAMES)}")
    if chosen:
        return [m for m in NAMES if m in chosen]
    path = WORK / "results" / "smoke_report.json"
    checks = json.loads(path.read_text())["checks"] if path.exists() else {}
    return [m for m in NAMES if not (m == "openwam" and checks.get("openwam_follow") is False)]


def stages():
    """The stages to run: all of them, or those named in STAGES."""
    chosen = os.environ.get("STAGES", "").split()
    wrong = set(chosen) - set(TITLES)
    if wrong:
        raise SystemExit(f"Unknown stages {sorted(wrong)}; there are {', '.join(TITLES)}")
    return [s for s in TITLES if not chosen or s in chosen or s in ("baseline", "calibration")]


def units(proto, stage, model):
    """Result files of a stage for a model."""
    from .competence import conditions
    from .episodes import baseline
    from .success import episodes_of

    folder, full = WORK / "results" / stage / model, proto["full"]
    if stage == "baseline":
        names = [f"t{t}_s{s}" for t, s in baseline(model, "rest")] if model == "lingbot_va" else []
    elif stage == "calibration":
        names = full["calibration"]
    elif stage == "competence":
        names = [f"{c}/{n}" for n in full["competence"][model] for c in conditions(proto, n)]
    elif stage in ("cells", "grasp"):
        names = full[stage][model]
    elif stage == "success":
        names = [n for n, _, _ in episodes_of(proto, model)] if model in full["success"] else []
    return [folder / f"{n}.json" for n in names]


def progress(proto):
    """[(stage, model, total, done, failed, seconds per unit)]"""
    out = []
    for stage in stages():
        for model in models():
            files = units(proto, stage, model)
            if not files:
                continue
            done = [f for f in files if f.exists()]
            bad = [f for f in files if not f.exists() and failures(f)]
            times = []
            for path in sorted(done, key=lambda f: f.stat().st_mtime)[-40:]:
                row = json.loads(path.read_text())
                value = row.get("total_seconds") or row.get("seconds")
                if value:
                    times.append(value)
            guess = GUESS[stage].get(model, 60)
            out.append((stage, model, len(files), len(done), len(bad), sum(times) / len(times) if len(times) > 2 else guess))
    return out


def gpu_hours(rows):
    """GPU-hours that are left, from the time a unit takes and the workers that share a GPU."""
    return sum((total - done) * seconds / WORKERS[model] / 3600 for _, model, total, done, _, seconds in rows)


def main():
    rows = progress(protocol())
    for stage, model, total, done, bad, seconds in rows:
        print(f"{TITLES[stage]:22s} {NAMES[model]:11s} {done:5d} of {total:<5d}" + (f" {bad} failed" if bad else ""))
    gpus = max(len(os.environ.get("GPUS", "0").split()), 1)
    left = gpu_hours(rows)
    print(f"about {left:.0f} GPU-hours left, {left / gpus:.1f} hours on {gpus} GPUs, ready around "
          f"{time.strftime('%a %d %b %H:%M %Z', time.localtime(time.time() + 3600 * left / gpus))}")
    raise SystemExit(0 if all(done == total for _, _, total, done, _, _ in rows) else 1)


if __name__ == "__main__":
    main()
