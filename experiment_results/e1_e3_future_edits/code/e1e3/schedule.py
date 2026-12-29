"""Runs a list of jobs over the GPUs it is given, one job per GPU at a time. A job that fails or hangs is reported and
the others go on; running the same command again does only what is missing.

A big stage is listed several times ("cells-fastwam#1", "cells-fastwam#2", ...). These shares work on one list of units,
so it does not matter how many of them run, or when. A share that finds nothing left to do ends at once.

    python -m e1e3.schedule full --gpus 0 1 2 3 4 5 6 7
"""
import argparse
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass

from .common import ROOT, WORK, memory, protocol, write_json


@dataclass
class Job:
    name: str
    python: str  # "main" or "openwam": which environment
    module: list  # python -m <module> <arguments>
    workers: int = 1  # processes that share the job's work on the same GPU
    hours: float = 4.0  # stopped after this
    after: tuple = ()  # groups that must have ended well before this one starts ("name?": ended in any way)
    gpu: bool = True  # False: runs on the CPU, next to the GPU jobs
    tries: int = 1  # started again if it fails, so often in all: for jobs that others wait for

    @property
    def group(self):
        return self.name.split("#")[0]


def smoke(gpus):
    return [
        Job("gate-fastwam", "main", ["e1e3.gate", "--model", "fastwam"]),
        Job("gate-openwam", "openwam", ["e1e3.gate", "--model", "openwam"]),
        Job("gate-lingbot_va", "main", ["e1e3.gate", "--model", "lingbot_va"]),
        Job("cells-fastwam", "main", ["e1e3.cells", "--model", "fastwam", "--set", "smoke_cells"]),
        Job("cells-openwam", "openwam", ["e1e3.cells", "--model", "openwam", "--set", "smoke_cells"]),
        Job("cells-lingbot_va", "main", ["e1e3.cells", "--model", "lingbot_va", "--set", "smoke_cells"]),
        Job("baseline-fastwam", "main", ["e1e3.episodes", "--model", "fastwam"], workers=3),
        Job("baseline-lingbot_va", "main", ["e1e3.episodes", "--model", "lingbot_va"], workers=2),
        Job("baseline-openwam", "openwam", ["e1e3.episodes", "--model", "openwam"], workers=2),
    ]


# How many GPUs may work on a stage at once when there are eight. Every share loads the model once.
SHARES = {"competence": {"lingbot_va": 5, "openwam": 4, "fastwam": 3},
          "cells": {"lingbot_va": 8, "openwam": 4, "fastwam": 3},
          "grasp": {"lingbot_va": 3, "openwam": 2, "fastwam": 2},
          "success": {"fastwam": 8, "lingbot_va": 8}}
MODULES = {"competence": "e1e3.competence", "cells": "e1e3.onechunk", "grasp": "e1e3.grasp", "success": "e1e3.success"}


def full(gpus):
    """The full run: what is left of it, most important first."""
    from .stages import WORKERS, models, stages, units

    proto, chosen, jobs = protocol(), models(), []
    count = os.environ.get("JOBS", "16")
    python = lambda model: "openwam" if model == "openwam" else "main"
    left = lambda stage, model: any(not f.exists() for f in units(proto, stage, model))
    clips = lambda name, what, after=(): jobs.append(
        Job(name, "main", ["e1e3.prepare", *what, "--jobs", count], hours=8, after=after, gpu=False))
    share = lambda number: min(number, max(len(gpus), 1))

    if "lingbot_va" in chosen and left("baseline", "lingbot_va"):
        for k in range(share(4)):
            jobs.append(Job(f"baseline-lingbot_va#{k + 1}", "main", ["e1e3.episodes", "--model", "lingbot_va", "--set",
                                                                    "rest"], workers=WORKERS["lingbot_va"], hours=8))
    # Every model sets its own strengths, once, so that trouble with one model does not hold up the others.
    new = [m for m in chosen if not (WORK / "results" / "strengths" / f"{m}.json").exists()]
    if new:
        clips("clips-calibration", ["calibration"])
    for model in new:
        jobs.append(Job(f"calibrate-{model}", python(model), ["e1e3.calibrate", "--model", model],
                        after=("clips-calibration?",), tries=2))
    tests = proto["full"]
    if any(model in tests["success"] for model in chosen):
        clips("scenes-success", ["success"], after=("clips-calibration?",))
    unchecked = bool(os.environ.get("NO_CHECK"))  # only if we tell you to
    first = sorted({f"grasp:{tests['grasp'][model][0]}" for model in chosen})
    clips("clips-first-grasp", first)  # one start of everything, for the check before the long stages
    for model in chosen:
        clips(f"clips-first-{model}", [f"cells/{model}:{tests['cells'][model][0]}"], after=(f"calibrate-{model}",))
        if not unchecked:
            known = ("baseline-lingbot_va?",) if model == "lingbot_va" else ()
            jobs.append(Job(f"check-{model}", python(model), ["e1e3.selfcheck", "--model", model], tries=2, after=(
                f"calibrate-{model}", "clips-first-grasp?", f"clips-first-{model}?", "scenes-success?", *known)))
    clips("clips-tests", ["grasp", *[f"cells/{model}" for model in chosen]],
          after=("scenes-success?", "clips-first-grasp?", *[f"clips-first-{m}?" for m in chosen]))
    gate = lambda model: f"calibrate-{model}" if unchecked else f"check-{model}"
    for stage in [s for s in ("competence", "cells", "grasp", "success") if s in stages()]:
        order = ("fastwam", "lingbot_va") if stage == "success" else ("lingbot_va", "openwam", "fastwam")
        for model in [m for m in order if m in chosen and left(stage, m)]:
            for k in range(share(SHARES[stage][model])):
                jobs.append(Job(f"{stage}-{model}#{k + 1}", python(model), [MODULES[stage], "--model", model],
                                workers=WORKERS[model], hours=60,
                                after=(gate(model), *(("clips-tests?",) if stage in ("cells", "grasp") else ()))))
    return jobs


def more(gpus):
    """Parts 3 to 6, one at a time."""
    from .more import jobs

    return jobs(gpus)


PLANS = {"smoke": smoke, "full": full, "more": more}


def workers_that_fit(wanted, gpus, each=14.0):
    """Processes per GPU, fewer if the memory is short: a worker keeps about 14 GB for the model's process and its
    simulator."""
    return max(1, min(wanted, int(0.75 * memory()[0] / (each * max(gpus, 1)))))


class Running:
    def __init__(self, job, gpu):
        self.job, self.gpu, self.began = job, gpu, time.time()
        self.log = WORK / "logs" / f"{job.name.replace('#', '_')}.log"
        self.log.parent.mkdir(parents=True, exist_ok=True)
        python = WORK / f"env_{job.python}" / "bin" / "python"
        environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "" if gpu is None else str(gpu)}
        self.processes = []
        with open(self.log, "a") as log:
            log.write(f"\n=== {time.strftime('%F %T')} {'CPU' if gpu is None else f'GPU {gpu}'}: "
                      f"{' '.join(job.module)}\n")
            log.flush()
            for _ in range(job.workers):
                self.processes.append(subprocess.Popen(
                    [str(python), "-m", *job.module], cwd=ROOT, env=environment, stdin=subprocess.DEVNULL, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True))

    def stop(self):
        for process in self.processes:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait()

    def state(self):
        """None while running, then "ok" or what went wrong."""
        if time.time() - self.began > 3600 * self.job.hours:
            self.stop()
            return f"stopped after {self.job.hours:g} h"
        codes = [p.poll() for p in self.processes]
        if None in codes:
            return None
        return "ok" if not any(codes) else f"exit codes {codes}"


def say(text):
    print(f"[{time.strftime('%F %T')}] {text}", flush=True)


def ready(job, groups, results):
    """True: can start. False: must wait. A text: can never start, because of this."""
    for wanted in job.after:
        name = wanted.rstrip("?")
        if name not in groups:  # nothing to wait for: it was finished in an earlier run
            continue
        states = [results.get(member) for member in groups[name]]
        if any(s is None for s in states):
            if not wanted.endswith("?") and any(s not in (None, "ok") for s in states):
                return f"{name} did not end well"
            return False
        if not wanted.endswith("?") and any(s != "ok" for s in states):
            return f"{name} did not end well"
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", choices=tuple(PLANS))
    parser.add_argument("--gpus", nargs="+", required=True)
    args = parser.parse_args()
    waiting, running, results, details = PLANS[args.plan](args.gpus), [], {}, {}
    groups, fewer = {}, False
    for job in waiting:
        groups.setdefault(job.group, []).append(job.name)
        if job.workers > 1:
            fits = int(os.environ.get("WORKERS", workers_that_fit(job.workers, len(args.gpus))))
            fewer, job.workers = fewer or fits < job.workers, fits
    if fewer and "WORKERS" not in os.environ:
        say(f"only {memory()[0]:.0f} GB of memory, so fewer workers share a GPU")
    free, total = list(args.gpus), len(waiting)
    most = int(os.environ.get("MAX_JOBS", 1000))  # jobs at once, GPU and CPU together (for machines with little memory)

    def leave(*_):
        for item in running:
            item.stop()
        sys.exit(130)

    for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):  # also when the connection is lost
        signal.signal(number, leave)

    def finish(job, state, minutes=0.0, gpu=None):
        results[job.name] = state
        details[job.name] = {"state": state, "minutes": minutes, "gpu": gpu, "load": os.getloadavg()[1]}
        write_json(WORK / "results" / f"{'part7' if args.plan == 'more' else args.plan}_jobs.json", details)

    while waiting or running:
        for job in list(waiting):
            can = ready(job, groups, results)
            if isinstance(can, str):
                waiting.remove(job)
                finish(job, f"not started: {can}")
                say(f"SKIP   {job.name}: {can}   [{len(results)} of {total}]")
            elif can and (free or not job.gpu) and len(running) < most:
                waiting.remove(job)
                running.append(Running(job, free.pop(0) if job.gpu else None))
                where = f"GPU {running[-1].gpu}" if job.gpu else "the CPU"
                say(f"start  {job.name} on {where}   (log: {running[-1].log})")
        for item in list(running):
            state = item.state()
            if state is None:
                continue
            running.remove(item)
            if item.gpu is not None:
                free.append(item.gpu)
            if state != "ok" and item.job.tries > 1:
                item.job.tries -= 1
                waiting.insert(0, item.job)
                say(f"AGAIN  {item.job.name}: {state}")
                continue
            minutes = (time.time() - item.began) / 60
            finish(item.job, state, minutes, item.gpu)
            say(f"{'done  ' if state == 'ok' else 'FAILED'} {item.job.name} after {minutes:.0f} "
                f"min{'' if state == 'ok' else ': ' + state}   [{len(results)} of {total}]")
        time.sleep(2)
    raise SystemExit(0 if all(s == "ok" for s in results.values()) else 1)


if __name__ == "__main__":
    main()
