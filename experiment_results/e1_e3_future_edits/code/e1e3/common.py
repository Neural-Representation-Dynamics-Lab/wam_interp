"""Small shared pieces: paths, atomic writes, resumable units of work, and the bootstrap used everywhere."""
import faulthandler
import fcntl
import hashlib
import json
import os
import tempfile
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "repo"
WORK = Path(os.environ.get("E1E3_WORK", Path.home() / "e1e3_h200"))


def protocol():
    """The frozen settings (protocol.json) and lists of starts and episodes (starts.json)."""
    proto = json.loads((ROOT / "protocol.json").read_text())
    proto["full"].update(json.loads((ROOT / "starts.json").read_text()))
    if os.environ.get("EXTRA"):  # if there is time: LingBot-VA and OpenWAM on as many starts as Fast-WAM
        for stage, lists in proto["full"]["extra"].items():
            for model, names in lists.items():
                proto["full"][stage][model] = proto["full"][stage][model] + names
    proto["more"] = json.loads((ROOT / "more.json").read_text())  # parts 3 and 4
    few = int(os.environ.get("E1E3_TINY", 0))
    return shortened(proto, few) if few > 1 else proto


def shortened(proto, few):
    """For a rehearsal on tiny random models: only a few starts and episodes of everything."""
    proto["follow"]["starts"] = proto["follow"]["starts"][::32 // few][:few]
    proto["edits"]["smoke"] = proto["edits"]["smoke"][:few]
    for model in ("fastwam", "lingbot_va", "openwam"):
        proto["gates"][f"{model}_episodes"] = few
    full = proto["full"]
    full["calibration"], full["calibration_strengths"] = ["t0_s0", "t2_s0", "t3_s1"], [0.3, 0.8]
    for stage in ("cells", "competence", "grasp"):
        full[stage] = {model: names[:2 if (stage, model) == ("cells", "fastwam") else 1]
                       for model, names in full[stage].items()}
    full["competence"]["fastwam"] = [n for n in full["starts"] if n == "t4_s5"]  # has every condition
    easy = lambda r: full["variants"][str(r["variant"])]["category"] == "Camera Viewpoints"  # needs no extra scene files
    full["success_episodes"] = {
        model: [r for r in rows if "variant" not in r][:1] + [r for r in rows if "variant" in r and easy(r)][:1]
        for model, rows in full["success_episodes"].items()}
    more = proto["more"]
    more["late"]["starts"] = {model: names[:2] for model, names in more["late"]["starts"].items()}
    more["partchunk"]["starts"] = {model: names[:1] for model, names in more["partchunk"]["starts"].items()}
    more["views"].update(seeds={model: [42] for model in more["views"]["seeds"]}, only=[9, 689, 1493, 2248])
    return proto


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.{os.getpid()}")
    part.write_text(json.dumps(value, indent=1, default=plain))
    os.replace(part, path)


def write_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.{os.getpid()}.npz")
    np.savez_compressed(part, **arrays)
    os.replace(part, path)


def plain(value):
    """numpy values for json."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value))


def memory():
    """(all, still free) in GB: the machine's memory, or the limit of the container this runs in if that is lower."""
    rows = {line.split(":")[0]: 1024 * int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
            if line.endswith("kB")}
    most, free = rows["MemTotal"], rows.get("MemAvailable", rows["MemFree"])
    for limit, used, detail, prefix in (
            ("memory.max", "memory.current", "memory.stat", ""),
            ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes", "memory/memory.stat", "total_")):
        try:
            read = lambda name: (Path("/sys/fs/cgroup") / name).read_text()
            cap = int(read(limit))  # "max" if there is none
            files = sum(int(line.split()[1]) for line in read(detail).splitlines()
                        if line.split()[0] in (f"{prefix}active_file", f"{prefix}inactive_file"))  # given back when needed
            if cap < most:
                most, free = cap, min(free, cap - int(read(used)) + files)
        except (OSError, ValueError):
            pass
    return most / 1e9, free / 1e9


def lock_folder():
    """Locks live in /tmp because network disks do not always support them."""
    folder = Path(tempfile.gettempdir()) / f"e1e3_locks_{os.getuid()}"
    folder.mkdir(exist_ok=True)
    return folder


@contextmanager
def turn_to_load(need=50.0, log=print):
    """Loading a model takes up to about 50 GB of CPU memory for a minute. Workers take turns, so that all loads at one
    time stay within 40% of the memory there is."""
    slots, began = max(1, min(8, int(0.4 * memory()[0] / need))), time.time()
    handles = [open(lock_folder() / f"load_{i}", "w") for i in range(slots)]
    try:
        while True:
            for handle in handles:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if time.time() - began > 5:
                    log(f"waited {time.time() - began:.0f} s for a turn to load the model", flush=True)
                yield
                return
            time.sleep(1)
    finally:
        for handle in handles:
            handle.close()  # also gives the lock back


@contextmanager
def claimed(path):
    """True while this process holds the unit at ``path``. The lock goes away with the process, so a crashed worker
    never blocks a unit. All workers of a unit's stage run on one machine."""
    path = Path(path).absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_folder() / hashlib.sha1(str(path).encode()).hexdigest(), "w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


def failures(target):
    """How often a unit has failed in this run. run.sh clears the counts when it is started again."""
    path = Path(target).with_suffix(".failed")
    return path.read_text().count("=== attempt") if path.exists() else 0


@contextmanager
def watchdog(hours):
    """Ends the process if a unit takes far too long (a hung GPU call cannot be interrupted any other way). Its lock
    goes with it, so another worker takes the unit over."""
    faulthandler.dump_traceback_later(3600 * hours, exit=True)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


def work_through(units, output, run, *, attempts=2, hours=3.0, log=print, patience=3):
    """Run every unit whose output file is missing; several processes can share one list.

    units: [(name, argument)]; output(name) is the unit's result file; run(name, argument) writes it. A unit that
    fails is recorded in <output>.failed and tried again, ``attempts`` times in all over every worker; the others go
    on. Returns the names that failed.

    A worker in trouble of its own (its GPU is full, or ``patience`` units in a row fail) stops. Otherwise it would
    fail its way through the whole list much faster than the healthy workers can work."""
    row = 0
    for _ in range(attempts):
        tried = False
        for name, argument in units:
            target = Path(output(name))
            if target.exists() or failures(target) >= attempts:
                continue
            with claimed(target) as mine:
                if not mine or target.exists() or failures(target) >= attempts:
                    continue
                began, tried, failed = time.time(), True, target.with_suffix(".failed")
                try:
                    with watchdog(hours):
                        run(name, argument)
                    if not target.exists():
                        raise RuntimeError(f"{name} finished without writing {target}")
                    failed.unlink(missing_ok=True)
                    row = 0
                    log(f"done {name} in {time.time() - began:.0f} s", flush=True)
                except Exception as error:
                    text, row = traceback.format_exc(), row + 1
                    if type(error).__name__ == "OutOfMemoryError":  # PyTorch's: not the unit's fault
                        log(text)
                        raise SystemExit(f"This GPU is full. Its worker stops, {name} is left to the others")
                    with open(failed, "a") as notes:
                        notes.write(f"=== attempt {failures(target) + 1}, {time.strftime('%F %T')}\n{text}\n")
                    log(f"FAILED {name} (attempt {failures(target)}): {text.strip().splitlines()[-1]}", flush=True)
                    if row >= patience:
                        raise SystemExit(f"{row} units in a row failed here. This worker stops, the others go on")
        if not tried:
            break
    return [name for name, _ in units if not Path(output(name)).exists() and failures(output(name))]


def bootstrap(values, groups, draws=10_000, seed=0):
    """Mean over starts and its 95% interval, resampling tasks together with their starts (as sem1_read.boot)."""
    by = {}
    for value, group in zip(values, groups):
        by.setdefault(group, []).append(value)
    cells = [np.asarray(v, float) for v in by.values()]
    rng = np.random.default_rng(seed)
    means = [np.mean(np.concatenate([cells[i] for i in rng.integers(len(cells), size=len(cells))]))
             for _ in range(draws)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(np.mean(np.concatenate(cells))), float(low), float(high)
