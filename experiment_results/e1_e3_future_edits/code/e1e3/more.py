"""Parts 3 to 6: what they consist of, how far they are, and their report.

    python -m e1e3.more                     how far everything is, and the results so far (part7_report.txt)
    python -m e1e3.more scenes --jobs 16    look over the scenes of the "views" stage, on the CPU
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

from .common import WORK, failures, protocol, work_through, write_json
from .stages import NAMES, WORKERS, models
from .views import NORMAL, note_path, open_pair, rows_of

TITLES = {"late": "1  target, closer to the grasp", "views": "2  normal view for one side",
          "partchunk": "3a arm or objects, one chunk", "parts": "3b arm or objects, episodes",
          "scripted": "4  same motion, both looks", "rest": "4  same motion, both looks",
          "bright": "5  only the brightness"}
# Seconds of one worker per unit, for the first estimate; measured times replace them.
GUESS = {"late": {"fastwam": 60, "lingbot_va": 320, "openwam": 80}, "views": {"fastwam": 75, "lingbot_va": 330, "openwam": 90},
         "partchunk": {"fastwam": 40, "lingbot_va": 230, "openwam": 50}, "parts": {"fastwam": 180, "lingbot_va": 620, "openwam": 170},
         "scripted": {"fastwam": 200, "openwam": 190},
         "rest": {"lingbot_va": 500, "fastwam": 160, "openwam": 185}, "bright": {"fastwam": 160}}
# How many GPUs may work on a stage at once when there are eight. Every share loads the model once.
SHARES = {"late": {"lingbot_va": 4, "openwam": 2, "fastwam": 2}, "views": {"fastwam": 8, "openwam": 8, "lingbot_va": 8},
          "partchunk": {"lingbot_va": 4, "openwam": 2, "fastwam": 2}, "parts": {"fastwam": 8, "openwam": 8, "lingbot_va": 8},
          "scripted": {"fastwam": 8, "openwam": 8}, "rest": {"lingbot_va": 8, "fastwam": 8, "openwam": 8}, "bright": {"fastwam": 8}}
ORDER = {"late": ("lingbot_va", "openwam", "fastwam"), "views": ("fastwam", "openwam", "lingbot_va"),
         "partchunk": ("lingbot_va", "openwam", "fastwam"), "parts": ("fastwam", "openwam", "lingbot_va"), "scripted": ("fastwam", "openwam"),
         "rest": ("lingbot_va", "fastwam", "openwam"), "bright": ("fastwam",)}


PAIRS = ("views", "scripted", "rest", "bright")  # these open every scene together with its normal twin


def stages():
    """The stages to run: all of them, or those named in STAGES."""
    chosen = os.environ.get("STAGES", "").split()
    if set(chosen) - set(TITLES):
        raise SystemExit(f"Unknown stages {sorted(set(chosen) - set(TITLES))}; there are {', '.join(TITLES)}")
    return [s for s in TITLES if not chosen or s in chosen]


def units(proto, stage, model):
    """Result files of a stage for a model."""
    from . import bright, late, partchunk, parts, rest, scripted, views

    module = {"late": late, "views": views, "partchunk": partchunk, "parts": parts, "scripted": scripted, "rest": rest, "bright": bright}[stage]
    names = module.names_of(proto, model) if stage in ("late", "partchunk") else [n for n, _, _ in module.episodes_of(proto, model)]
    return [WORK / "results" / stage / model / f"{n}.json" for n in names]


def progress(proto):
    """[(stage, model, total, done, failed, seconds per unit)]"""
    out = []
    for stage in stages():
        for model in [m for m in models() if m in ORDER[stage]]:
            files = units(proto, stage, model)
            done = [f for f in files if f.exists()]
            times = [row.get("total_seconds") or row.get("seconds") for f in sorted(
                done, key=lambda f: f.stat().st_mtime)[-60:] for row in [json.loads(f.read_text())]]
            times = [t for t in times if t]
            out.append((stage, model, len(files), len(done), sum(not f.exists() and failures(f) > 0 for f in files),
                        float(np.mean(times)) if len(times) > 2 else GUESS[stage][model]))
    return out


def gpu_hours(rows):
    return sum((total - done) * seconds / WORKERS[model] / 3600 for _, model, total, done, _, seconds in rows)


def jobs(gpus):
    """The plan "more" of e1e3.schedule: what is left, most important first."""
    from .morecheck import report_path
    from .schedule import Job

    proto, chosen, out = protocol(), models(), []
    python = lambda model: "openwam" if model == "openwam" else "main"
    left = {(s, m): any(not f.exists() for f in units(proto, s, m)) for s in stages() for m in chosen}
    if any(left[s, m] for s, m in left if s in PAIRS):
        out.append(Job("scenes-views", "main", ["e1e3.more", "scenes", "--jobs", os.environ.get("JOBS", "16")], hours=4,
                       gpu=False, tries=2))
    for stage in stages():  # one start or some short episodes of everything, before the long stages
        for model in [m for m in ORDER[stage] if m in chosen and left[stage, m]]:
            path = report_path(stage, model)
            if not (path.exists() and json.loads(path.read_text())["passed"]):
                out.append(Job(f"check-{stage}-{model}", python(model), ["e1e3.morecheck", "--stage", stage, "--model", model],
                               tries=2, hours=3, after=("scenes-views?",) if stage in PAIRS else ()))
    for stage in stages():
        for model in [m for m in ORDER[stage] if m in chosen and left[stage, m]]:
            for k in range(min(SHARES[stage][model], max(len(gpus), 1))):
                out.append(Job(f"{stage}-{model}#{k + 1}", python(model), [f"e1e3.{stage}", "--model", model],
                               workers=WORKERS[model], hours=60, after=(f"check-{stage}-{model}",)))
    return out


# --- a look at every pair of scenes, on the CPU, before any model runs -------------------------------------------------
def look_over(proto, tasks, plus, row, path):
    """Open the changed scene and its normal twin, compare them, and keep a picture of both."""
    import cv2

    scene, _ = open_pair(proto, tasks, plus, row, "fastwam")
    try:
        got, _ = scene.observe(scene.warm, {"changed": ({}, 256), "normal": (NORMAL, 256)})
        got["changed"] = scene.spoil(got["changed"], 0)
        out = {"variant": row["variant"], "category": row["category"], "task": row["task"], "twin": scene.twin.apart,
               "instruction": scene.instruction, "normal_instruction": tasks[row["task"]][0].language,
               "pixels_that_differ": {c: float((got["changed"][c] != got["normal"][c]).any(-1).mean()) for c in got["normal"]},
               "brightness": {k: {c: float(v[c].mean()) for c in v} for k, v in got.items()}}
        picture = np.concatenate([np.concatenate([got[k][c][::-1, ::-1] for c in ("agentview", "wrist")], 1)
                                  for k in ("changed", "normal")], 1)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path.with_suffix(".jpg")), picture[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        write_json(path, out)
    finally:
        scene.close()


def one_per_variant(proto):
    return list({row["variant"]: row for model in NAMES for row in rows_of(proto, model)}.values())


def scene_worker(names):
    from .scenes import tasks_of
    from .success import variants

    proto = protocol()
    tasks, plus, rows = tasks_of(proto), variants(proto), {f"v{r['variant']}": r for r in one_per_variant(proto)}

    def run(name, row):
        target = note_path(row["variant"])
        try:
            look_over(proto, tasks, plus, row, target)
        except Exception as error:
            if not failures(target):
                raise  # once more
            write_json(target, {"variant": row["variant"], "category": row["category"], "task": row["task"],
                                "error": f"{type(error).__name__}: {str(error)[:300]}"})

    work_through([(n, rows[n]) for n in names], lambda n: note_path(rows[n]["variant"]), run)


def scenes(jobs_wanted):
    proto = protocol()
    rows = one_per_variant(proto)
    left = [f"v{r['variant']}" for r in rows if not note_path(r["variant"]).exists()]
    print(f"{len(rows) - len(left)} of {len(rows)} pairs of scenes looked over", flush=True)
    context = mp.get_context("spawn")
    workers = [context.Process(target=scene_worker, args=(left,)) for _ in range(min(jobs_wanted, len(left)))]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    notes = [json.loads(p.read_text()) for r in rows if (p := note_path(r["variant"])).exists()]
    broken = [n["variant"] for n in notes if "error" in n]
    print(f"all {len(notes)} of {len(rows)} looked over, cannot be used: {broken or 'none'}", flush=True)
    raise SystemExit(0 if len(notes) == len(rows) and len(broken) < len(rows) / 4 else 1)


# --- report ---------------------------------------------------------------------------------------------------------------
def report():
    from .fullreport import last_words
    from .morecheck import report_path
    from .brightresults import bright, text_of

    proto, lines = protocol(), [f"E1/E3 part 7, {time.strftime('%F %T %Z')}"]
    rows = progress(proto)
    for stage, model, total, done, bad, _ in rows:
        lines.append(f"{'DONE' if done == total else '    '}  {TITLES[stage]:32s} {NAMES[model]:11s} {done:5d} of {total}"
                     + (f", {bad} failed" if bad else ""))
    gpus = max(len(os.environ.get("GPUS", "0").split()), 1)
    left, complete = gpu_hours(rows), all(total and done == total for _, _, total, done, _, _ in rows)
    if not complete:
        lines.append(f"      about {left:.0f} GPU-hours left: {left / gpus:.1f} hours on {gpus} GPUs, ready around "
                     f"{time.strftime('%a %d %b, %H:%M %Z', time.localtime(time.time() + 3600 * left / gpus))}")
    for stage in stages():
        for model in [m for m in models() if m in ORDER[stage]]:
            path = report_path(stage, model)
            if not path.exists():
                lines.append(f"      check of {NAMES[model]}, {stage}: not done yet")
                continue
            wrong = [text for text, state in json.loads(path.read_text())["checks"].items() if not state]
            lines.append(f"      check of {NAMES[model]}, {stage}: {'passed' if not wrong else 'FAILED: ' + '; '.join(wrong)}")
    notes = [json.loads(p.read_text()) for p in sorted((WORK / "scenes" / "views").glob("*.json"))]
    broken = [n for n in notes if "error" in n]
    if notes:
        most = {key: max([n["twin"][key] or 0.0 for n in notes if "twin" in n], default=0.0) for key in ("metres", "pixels", "still")}
        odd = [n["variant"] for n in notes if "twin" in n and n["twin"]["still"] is None]
        lines.append(f"      pairs of scenes: {len(notes) - len(broken)} of {len(notes)} can be used. At the start at most "
                     f"{1000 * most['metres']:.2g} mm and {100 * most['pixels']:.2g}% of the pixels apart, tables and walls at most "
                     f"{1000 * most['still']:.2g} mm" + (f", built differently: {odd}" if odd else ""))
        lines += [f"      scene v{n['variant']}: {n['error']}" for n in broken[:5]]
    states = WORK / "results" / "part7_jobs.json"
    if states.exists():
        for name, job in json.loads(states.read_text()).items():
            if job["state"] != "ok":
                lines.append(f"      job {name}: {job['state']}{last_words(name)}")
    failed = sorted(p for s in stages() for p in (WORK / "results" / s).glob("**/*.failed") if not p.with_suffix(".json").exists())
    for path in failed[:10]:
        lines.append(f"      failed: {path.relative_to(WORK)}: {path.read_text().strip().splitlines()[-1][:200]}")
    if len(failed) > 10:
        lines.append(f"      and {len(failed) - 10} more")
    try:
        out = {m: t for m in models() if m in ORDER["bright"] and (t := bright(WORK / "results", m))}
        write_json(WORK / "results" / "part7_summary.json", out)
        lines += [""] + [line for m, t in out.items() for line in (f"=== {NAMES[m]}", *text_of(t))] + [""]
    except Exception as error:  # the numbers can be made later from the zip
        lines.append(f"      the tables could not be made here: {type(error).__name__}: {error}")
    lines.append("PART 7: COMPLETE" if complete else "PART 7: NOT FINISHED")
    text = "\n".join(lines)
    (WORK / "part7_report.txt").write_text(text + "\n")
    print(text)
    raise SystemExit(0 if complete else 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("what", nargs="?", choices=("report", "scenes"), default="report")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if args.what == "scenes":
        scenes(args.jobs)
    report()


if __name__ == "__main__":
    sys.exit(main())
