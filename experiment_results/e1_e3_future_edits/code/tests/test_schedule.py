"""The scheduler and the shared work list, with small shell jobs instead of models: dependencies, shares, crashes, hung
workers and restarts."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def run_plan(tmp_path, jobs, gpus=("0", "1"), timeout=120):
    """Run schedule.main with a plan made of (name, seconds, exit code, after, gpu)."""
    for env in ("main", "openwam"):
        folder = tmp_path / f"env_{env}" / "bin"
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "python").exists():
            (folder / "python").symlink_to(sys.executable)
    (tmp_path / "jobmod.py").write_text(textwrap.dedent('''
        import os, sys, time
        name, seconds, code = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
        with open(os.environ["TRACE"], "a") as f: f.write(f"start {name} {os.environ['CUDA_VISIBLE_DEVICES'] or '-'} {time.time()}\\n")
        time.sleep(seconds)
        once = os.environ["TRACE"] + name
        if name == "twice_ok" and os.path.exists(once): code = 0
        open(once, "w").close()
        with open(os.environ["TRACE"], "a") as f: f.write(f"end {name} {os.environ['CUDA_VISIBLE_DEVICES'] or '-'} {time.time()}\\n")
        sys.exit(code)
    '''))
    driver = tmp_path / "driver.py"
    driver.write_text(textwrap.dedent(f'''
        import sys
        from e1e3 import schedule
        jobs = {jobs!r}
        schedule.PLANS["smoke"] = lambda gpus: [schedule.Job(n, "main", ["jobmod", n, str(s), str(c)], after=tuple(a), gpu=g,
                                                             tries=2 if n.startswith("twice") else 1)
                                                for n, s, c, a, g in jobs]
        sys.argv = ["schedule", "smoke", "--gpus", *{list(gpus)!r}]
        schedule.main()
    '''))
    trace = tmp_path / "trace.txt"
    settings = {k: v for k, v in os.environ.items() if k not in ("MAX_JOBS", "WORKERS")}
    env = {**settings, "E1E3_WORK": str(tmp_path), "TRACE": str(trace),
           "PYTHONPATH": f"{tmp_path}:{ROOT}:{ROOT}/repo:{ROOT}/tests"}
    out = subprocess.run([sys.executable, str(driver)], env=env, capture_output=True, text=True, timeout=timeout)
    states = {k: v["state"] for k, v in json.loads((tmp_path / "results" / "smoke_jobs.json").read_text()).items()}
    events = [line.split() for line in trace.read_text().splitlines()]
    when = {(what, name): float(t) for what, name, _, t in events}
    return out, states, when, events


def test_order_and_failures(tmp_path):
    jobs = [("clips", 1, 0, [], False), ("a#1", 1, 0, ["clips"], True), ("a#2", 1, 0, ["clips"], True),
            ("bad", 1, 3, ["clips"], True), ("needs_bad", 1, 0, ["bad"], True), ("after_bad", 1, 0, ["bad?"], True),
            ("needs_a", 1, 0, ["a"], True), ("chain", 1, 0, ["needs_bad"], True), ("free", 1, 0, ["not_in_plan"], True),
            ("twice_ok", 0.1, 5, [], True), ("twice_bad", 0.1, 5, [], True), ("needs_twice", 0.1, 0, ["twice_ok"], True)]
    out, states, when, events = run_plan(tmp_path, jobs)
    assert out.returncode == 1
    assert states["bad"] == "exit codes [3]" and states["needs_bad"].startswith("not started")
    assert states["chain"].startswith("not started")
    assert all(states[k] == "ok" for k in ("clips", "a#1", "a#2", "after_bad", "needs_a", "free", "needs_twice"))
    assert states["twice_ok"] == "ok" and states["twice_bad"] == "exit codes [5]"
    assert sum(e[1] == "twice_bad" and e[0] == "start" for e in events) == 2
    assert when["start", "a#1"] >= when["end", "clips"] and when["start", "after_bad"] >= when["end", "bad"]
    assert when["start", "needs_a"] >= max(when["end", "a#1"], when["end", "a#2"])
    assert when["start", "free"] < when["start", "needs_a"]  # it did not wait for a group that is not in the plan
    busy = {}
    for what, name, gpu, _ in events:  # never two jobs on one GPU; the CPU job sees none
        if gpu == "-":
            assert name == "clips"
            continue
        assert busy.get(gpu) in ((None,) if what == "start" else (name,))
        busy[gpu] = name if what == "start" else None


WORKER = '''
import os, sys, time
from pathlib import Path
from e1e3.common import work_through, write_json
folder = Path(os.environ["OUT"])
def run(name, how):
    with open(folder / "trace", "a") as f: f.write(name + "\\n")
    if how == "crash" and not (folder / "crashed").exists():
        (folder / "crashed").touch(); os.kill(os.getpid(), 9)
    if how == "hang" and not (folder / "hung").exists():
        (folder / "hung").touch(); time.sleep(600)
    if how == "error": raise ValueError("no luck")
    time.sleep(0.05); write_json(folder / f"{name}.json", {"name": name})
units = [("u%d" % i, "fine") for i in range(12)] + [("c", "crash"), ("h", "hang"), ("e", "error")]
failed = work_through(units, lambda n: folder / f"{n}.json", run, hours=10 / 3600)
sys.exit(1 if failed else 0)
'''


def test_workers_share_a_list(tmp_path):
    """A killed worker and a hung one do not stop the others; every unit is done once, the broken one is tried twice."""
    env = {**os.environ, "OUT": str(tmp_path), "PYTHONPATH": f"{ROOT}:{ROOT}/repo", "E1E3_WORK": str(tmp_path)}
    start = lambda: subprocess.Popen([sys.executable, "-c", WORKER], env=env, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
    for _ in range(3):  # as a second round of run.sh would
        workers = [start() for _ in range(3)]
        for worker in workers:
            worker.wait(timeout=60)
    done = {p.stem for p in tmp_path.glob("*.json")}
    assert done == {f"u{i}" for i in range(12)} | {"c", "h"}
    tried = (tmp_path / "trace").read_text().split()
    assert all(tried.count(f"u{i}") == 1 for i in range(12)) and tried.count("c") == 2 and tried.count("h") == 2
    assert tried.count("e") == 2 and "no luck" in (tmp_path / "e.failed").read_text()


def test_a_worker_in_trouble_stops(tmp_path):
    """A worker on a broken GPU must not use up the attempts of the whole list."""
    from e1e3.common import failures, work_through, write_json

    units, output = [(f"u{i:02d}", i) for i in range(20)], lambda n: tmp_path / f"{n}.json"

    def broken(name, _):
        raise RuntimeError("CUDA error")

    class OutOfMemoryError(RuntimeError):
        pass

    def full(name, _):
        raise OutOfMemoryError("CUDA out of memory")

    with pytest.raises(SystemExit, match="in a row"):
        work_through(units, output, broken)
    assert [failures(output(n)) for n, _ in units] == [1] * 3 + [0] * 17
    with pytest.raises(SystemExit, match="full"):
        work_through(units, output, full)
    assert [failures(output(n)) for n, _ in units] == [1] * 3 + [0] * 17
    # a healthy worker then does them all; single failures in between do not stop it
    tried = []

    def healthy(name, i):
        tried.append(name)
        if i % 3 == 0 and tried.count(name) == 1 and i > 2:
            raise ValueError("bad luck")
        write_json(output(name), {})

    assert work_through(units, output, healthy) == [] and all(output(n).exists() for n, _ in units)


def test_memory_is_shared(tmp_path, monkeypatch):
    """Models are loaded in turns when memory is short, and fewer workers then share a GPU."""
    import threading
    import time

    from e1e3 import common, schedule

    everything, free = common.memory()
    assert 0 < free <= everything
    monkeypatch.setattr(common, "lock_folder", lambda: tmp_path)
    monkeypatch.setattr(common, "memory", lambda: (120.0, 100.0))  # room for one model at a time
    inside, most = [], []

    def load(i):
        with common.turn_to_load():
            inside.append(i)
            most.append(len(inside))
            time.sleep(0.3)
            inside.remove(i)

    threads = [threading.Thread(target=load, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert most == [1, 1, 1]
    for gb, workers in ((2000, 3), (512, 3), (384, 2), (256, 1), (64, 1)):
        monkeypatch.setattr(schedule, "memory", lambda: (float(gb), float(gb)))
        assert schedule.workers_that_fit(3, 8) == workers, gb


# --- the plan of the full run ------------------------------------------------------------------------------------------
@pytest.fixture
def planned(tmp_path, monkeypatch):
    """plan(**environment) -> the full run's jobs, for a work folder in tmp_path."""
    from e1e3 import schedule, stages

    for name in ("E1E3_TINY", "MODELS", "STAGES", "NO_CHECK", "EXTRA", "JOBS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(schedule, "WORK", tmp_path)
    monkeypatch.setattr(stages, "WORK", tmp_path)

    def plan(gpus=8, **environment):
        for name, value in environment.items():
            monkeypatch.setenv(name, value)
        return schedule.full([str(i) for i in range(gpus)])

    return plan


def play(jobs, failing=()):
    """Go through the plan as the scheduler does -> {job: "ok", "failed" or why it never started}."""
    from e1e3.schedule import ready

    groups, results, waiting = {}, {}, list(jobs)
    for job in jobs:
        groups.setdefault(job.group, []).append(job.name)
    while waiting:
        before = len(waiting)
        for job in list(waiting):
            can = ready(job, groups, results)
            if can is not False:
                results[job.name] = can if isinstance(can, str) else "failed" if job.group in failing else "ok"
                waiting.remove(job)
        assert len(waiting) < before, f"these wait for ever: {[j.name for j in waiting]}"
    return results


def not_started(results):
    return {name.split("#")[0] for name, state in results.items() if state not in ("ok", "failed")}


def test_full_plan(planned, tmp_path):
    from e1e3.common import write_json

    jobs = planned()
    names = [job.name for job in jobs]
    assert len(set(names)) == len(names)
    assert set(play(jobs).values()) == {"ok"}
    stages_of = lambda model: {f"{s}-{model}" for s in ("competence", "cells", "grasp", "success")
                               if (s, model) != ("success", "openwam")}
    assert {j.group for j in jobs} >= stages_of("fastwam") | stages_of("lingbot_va") | stages_of("openwam")
    # trouble with one model leaves the others alone
    for model in ("fastwam", "lingbot_va", "openwam"):
        assert not_started(play(jobs, {f"check-{model}"})) == stages_of(model)
        assert not_started(play(jobs, {f"calibrate-{model}"})) == stages_of(model) | {f"clips-first-{model}", f"check-{model}"}
    # clips that cannot be built, a normal episode or a scene that fails: everything else still runs
    for name in ("clips-calibration", "scenes-success", "clips-first-grasp", "clips-first-fastwam", "clips-tests",
                 "baseline-lingbot_va"):
        assert not_started(play(jobs, {name})) == set()
    assert not_started(play(planned(1))) == set()
    # what is finished is not planned again, and a model that comes later still gets its own strengths
    write_json(tmp_path / "results/strengths/fastwam.json", {})
    later = {j.name for j in planned()}
    assert "calibrate-fastwam" not in later and {"calibrate-lingbot_va", "calibrate-openwam"} <= later
    only = planned(MODELS="fastwam", STAGES="cells")
    assert {j.group for j in only} == {"clips-first-grasp", "scenes-success", "clips-first-fastwam", "check-fastwam",
                                       "clips-tests", "cells-fastwam"}
    assert set(play(only).values()) == {"ok"}


def test_full_plan_options(planned, tmp_path):
    from e1e3.common import write_json

    write_json(tmp_path / "results/smoke_report.json", {"checks": {"openwam_follow": False}})
    assert not any("openwam" in j.name for j in planned())  # OpenWAM failed its gate
    unchecked = planned(NO_CHECK="1")
    assert not any(j.name.startswith("check") for j in unchecked) and set(play(unchecked).values()) == {"ok"}
    with pytest.raises(SystemExit):
        planned(MODELS="fast-wam")
    with pytest.raises(SystemExit):
        planned(MODELS="fastwam", STAGES="cell")


def test_extra_starts(planned):
    from e1e3.common import protocol
    from e1e3.stages import units

    count = lambda stage, model: len(units(protocol(), stage, model))
    planned()
    before = count("cells", "lingbot_va"), count("competence", "openwam"), count("success", "lingbot_va")
    planned(EXTRA="1")
    after = count("cells", "lingbot_va"), count("competence", "openwam"), count("success", "lingbot_va")
    assert before == (80, 336, 300) and after == (157, 624, 600)
    assert count("cells", "fastwam") == 157 and count("success", "fastwam") == 2648
