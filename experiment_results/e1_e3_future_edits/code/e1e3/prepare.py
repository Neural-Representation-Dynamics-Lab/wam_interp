"""Builds the clip packs on the CPU, several starts at a time. Safe to stop and run again.

    python -m e1e3.prepare follow smoke --jobs 16                 for the smoke test
    python -m e1e3.prepare calibration grasp cells/fastwam        for the full run
    python -m e1e3.prepare grasp:t4_s5                            only this start
"""
import argparse
import json
import multiprocessing as mp
import sys

import numpy as np

from .common import WORK, failures, protocol, work_through, write_json


def units(what, proto):
    if what == "follow":
        return proto["follow"]["starts"]
    if what == "smoke":
        return proto["edits"]["smoke"]
    if what.startswith("cells/"):
        return proto["full"]["cells"][what.split("/")[1]]
    if what == "success":
        from .success import scenes_of

        return sorted(scenes_of(proto))
    if what == "grasp":
        return sorted({name for names in proto["full"]["grasp"].values() for name in names}, key=order)
    return proto["full"][what]


def order(name):
    """Starts of all tasks take turns, so that an early stop leaves every task with some."""
    task, state = name[1:].split("_s")
    return int(state), int(task)


def result(what, name):
    """A pack of pictures, or for the success stage only a note of what can be edited in the scene."""
    return WORK / "scenes" / what / f"{name}.{'json' if what == 'success' else 'npz'}"


def worker(what, names):
    from .clips import calibration_pack, cells_pack, grasp_pack, picture
    from .scenes import edits_pack, follow_pack, sheet, tasks_of

    proto = protocol()
    tasks, seen = tasks_of(proto), set(names[:8])  # pictures of these
    if what == "success":
        from .success import look_over, scenes_of, variants

        plus, rows = variants(proto), scenes_of(proto)

    def run(name, _):
        target = result(what, name)
        if what == "success":
            try:
                look_over(proto, tasks, plus, rows[name], target)
            except Exception as error:
                if not failures(target):
                    raise  # once more
                write_json(target, {"name": name, "task": rows[name]["task"],
                                    "error": f"{type(error).__name__}: {str(error)[:300]}"})
            return
        if what == "follow":
            follow_pack(proto, tasks, name, target)
        elif what == "smoke":
            edits_pack(proto, tasks, name, target, proto["strengths"][str(int(name[1:].split("_")[0]))])
            sheet(target, target.with_suffix(".jpg"))
        elif what == "calibration":
            calibration_pack(proto, tasks, name, target)
        elif what == "grasp":
            grasp_pack(proto, tasks, name, target)
        else:
            cells_pack(proto, tasks, name, target, what.split("/")[1])
        if name in seen and what not in ("follow", "smoke"):
            picture(target, target.with_suffix(".jpg"))

    failed = work_through([(n, n) for n in names], lambda n: result(what, n), run)
    sys.exit(1 if failed else 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("what", nargs="+")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    proto, bad = protocol(), False
    for what in args.what:
        what, _, only = what.partition(":")
        names = [only] if only else units(what, proto)
        left = [n for n in names if not result(what, n).exists()]
        if left and what.startswith("cells/") and not (WORK / "results/strengths" / f"{what[6:]}.json").exists():
            print(f"{what}: NOT built, this model's edit strengths are not set yet", flush=True)
            bad = True
            continue
        print(f"{what}: {len(names) - len(left)} of {len(names)} starts ready, {len(left)} to build", flush=True)
        context = mp.get_context("spawn")
        jobs = [context.Process(target=worker, args=(what, names)) for _ in range(min(args.jobs, len(left)))]
        for job in jobs:
            job.start()
        for job in jobs:
            job.join()
        missing = [n for n in names if not result(what, n).exists()]
        if missing:
            print(f"{what}: NOT built: {missing}", flush=True)
            bad = True
        elif what == "success":
            broken = [n for n in names if "error" in json.loads(result(what, n).read_text())]
            print(f"{what}: all {len(names)} scenes looked over, cannot be opened: {broken or 'none'}", flush=True)
        else:
            valid = 0
            for name in names:
                with np.load(result(what, name), allow_pickle=False) as data:
                    valid += bool(json.loads(str(data["meta"]))["valid"])
            print(f"{what}: all {len(names)} built, {valid} usable", flush=True)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
