"""Reads the smoke test's results, decides pass or fail for every check, and writes a short text to send back.

    python -m e1e3.report
"""
import json
import os
import time

import numpy as np

from .common import WORK, bootstrap, protocol, write_json

NAMES = {"fastwam": "Fast-WAM", "lingbot_va": "LingBot-VA", "openwam": "OpenWAM"}


def results(*parts):
    folder = WORK.joinpath("results", *parts)
    return [json.loads(p.read_text()) for p in sorted(folder.glob("t*.json"))] if folder.is_dir() else []


class Report:
    def __init__(self):
        self.lines, self.checks = [], {}

    def add(self, key, state, text):
        """state: True (pass), False (fail), None (not finished)."""
        self.checks[key] = state
        self.lines.append(f"{'PASS' if state else 'FAIL' if state is False else 'WAIT'}  {text}")

    def note(self, text):
        self.lines.append(f"      {text}")


def edits(report, proto):
    names, folder = proto["edits"]["smoke"], WORK / "scenes" / "smoke"
    metas = []
    for name in names:
        path = folder / f"{name}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                metas.append(json.loads(str(data["meta"])))
    if len(metas) < len(names):
        report.add("edits", None, f"edits: {len(metas)} of {len(names)} starts built")
        return
    good = [m for m in metas if m["valid"]]
    problems = [f"{m['unit']}: {p}" for m in good for p in m["report"]["problems"]]
    tasks = {m["task"] for m in good}
    missing = sorted(set(map(int, proto["targets"])) - tasks)
    report.add("edits", not problems and not missing,
               f"edits change only what they should: {len(good)} of {len(names)} starts usable, tasks without a usable "
               f"start: {missing or 'none'}, problems: {problems or 'none'}")
    ends = [100 * m["report"]["end_point_shift_m"]["both"] for m in good]
    if ends:
        report.note(f"the scripted arm ends {min(ends):.1f}-{max(ends):.1f} cm further when the target is moved 3 cm")


def exactness(report, model, rows):
    repeat = [x for r in rows for x in r["checks"]["repeat"]]
    back = [x for r in rows for x in r["checks"]["put_back"]]
    back += [r["two_chunks"]["put_back_second"] for r in rows if "two_chunks" in r]
    report.add(f"{model}_exact", all(repeat) and all(back),
               f"{NAMES[model]}: the same call twice gives the same actions ({sum(repeat)}/{len(repeat)}), putting its "
               f"own video back changes nothing ({sum(back)}/{len(back)})")


def follow(report, proto, model):
    names, gates = proto["follow"]["starts"], proto["gates"]
    rows = [r for r in results("gate", model) if "skipped" not in r]
    done = len(results("gate", model))
    if done < len(names):
        report.add(f"{model}_follow", None, f"{NAMES[model]}: {done} of {len(names)} gate starts done")
        if rows:
            report.note(f"so far it follows {np.mean([r['follow'] for r in rows]):.2f} of the scripted reach")
        return
    exactness(report, model, rows)
    mean, low, high = bootstrap([r["follow"] for r in rows], [r["task"] for r in rows])
    if model == "openwam":
        ok = mean >= gates["openwam_follow_min"] and low > gates["openwam_ci_low"]
        rule = f"needs at least {gates['openwam_follow_min']:.2f} and an interval above {gates['openwam_ci_low']:.2f}"
    else:
        known = gates[f"{model}_follow"]
        ok, rule = abs(mean - known) <= gates["follow_tolerance"], f"known {known} +- {gates['follow_tolerance']}"
    ok = bool(ok and len(rows) == len(names))
    report.add(f"{model}_follow", ok, f"{NAMES[model]} follows a scripted reach: {mean:.3f} [{low:.3f}, {high:.3f}] on "
                                      f"{len(rows)} starts ({rule})")
    if model == "fastwam":
        known = proto["follow"]["reference_fastwam_executed_separation_m"]
        gaps = [100 * abs(sep - known[r["unit"]][str(seed)]) for r in rows
                for seed, sep in zip(proto["seeds"], r["separation_m"])]
        report.note(f"start by start against the E7 run: {np.mean(gaps):.2f} cm apart on average, at most "
                    f"{max(gaps):.2f} cm")
    two = [r["two_chunks"]["follow"] for r in rows if "two_chunks" in r]
    if two:
        report.note(f"over two chunks in a row (28 steps): {np.mean(two):.2f} on {len(two)} starts")
    anchors = [x for r in rows for x in r["checks"]["anchor_error"]]
    report.note(f"clip start against the observation: at most {max(anchors):.3g}; seconds per call: "
                f"{np.median([s for r in rows for s in r['seconds'][1:]]):.2f}; GPU memory: "
                f"{max(r.get('gpu_memory_gb', 0) for r in rows):.0f} GB")


def wiring(report, proto, model):
    names = proto["edits"]["smoke_cells"]
    rows = results("smoke_cells", model)
    if len(rows) < len(names):
        report.add(f"{model}_cells", None, f"{NAMES[model]}: {len(rows)} of {len(names)} cell starts done")
        return
    rows = [r for r in rows if "skipped" not in r]
    ok, match, differ = bool(rows), [], []
    for r in rows:
        a = [c["error"] for c in r["clip_start"].values() if c["match"]]
        b = [c["error"] for c in r["clip_start"].values() if not c["match"]]
        ok = ok and max(a) < 0.5 * min(b)
        match += a
        differ += b
    report.add(f"{model}_cells", ok, f"{NAMES[model]}: all cells wired correctly (clip start against the live view: at "
                                     f"most {max(match, default=0):.3g} where the scenes match, at least "
                                     f"{min(differ, default=0):.3g} where they differ)")
    for r in rows:
        x = r["response"]
        report.note(f"{r['unit']}: shown {x['shown_cm']:.1f} cm sideways, did {x['coherent_cm']:.1f} (target alone "
                    f"{x['target_cm']:.1f}, arm alone {x['arm_cm']:.1f}); mean path change: " + ", ".join(
                        f"{k} {x[f'{k}_mean_path_cm']:.2f}" for k in ("distractor", "table", "wall", "light")
                        if f"{k}_mean_path_cm" in x))
        report.note(f"{r['unit']}: change in its video latents: " + ", ".join(
            f"{k} {v:.3f}" for k, v in r["latent_change"].items()))


def success(report, proto, model, times):
    rows, gates = results("baseline", model), proto["gates"]
    want = gates[f"{model}_episodes"]
    if len(rows) < want:
        report.add(f"{model}_success", None, f"{NAMES[model]}: {len(rows)} of {want} normal episodes done, "
                                             f"{sum(r['success'] for r in rows)} solved")
        return
    solved, need = sum(r["success"] for r in rows), gates.get(f"{model}_success_min")
    text = f"{NAMES[model]} solves {solved} of {want} normal episodes"
    if need is None:
        report.note(f"{text} (for information)")
    else:
        report.add(f"{model}_success", solved >= need, f"{text} (needs {need})")
    if solved < want:
        report.note("not solved: " + ", ".join(f"t{r['task']}_s{r['trial']}" for r in rows if not r["success"]))
    times[model] = {"seconds": float(np.mean([r["seconds"] for r in rows])),
                    "model_seconds": float(np.mean([r["model_seconds"] for r in rows])),
                    "steps": float(np.mean([r["steps"] for r in rows]))}
    report.note(f"{times[model]['seconds']:.0f} s per episode on average ({times[model]['model_seconds']:.0f} s of it "
                f"the model), {times[model]['steps']:.0f} steps")


def main():
    proto, report, times = protocol(), Report(), {}
    machine = WORK / "results" / "machine.json"
    if machine.exists():
        info = json.loads(machine.read_text())
        report.note(f"{len(info['gpus'])} x {info['gpus'][0]}, {info['cpus']} CPUs, PyTorch {info['torch']}")
    edits(report, proto)
    for model in ("fastwam", "lingbot_va", "openwam"):
        follow(report, proto, model)
        wiring(report, proto, model)
        success(report, proto, model, times)
    jobs = WORK / "results" / "smoke_jobs.json"
    if jobs.exists():
        jobs = json.loads(jobs.read_text())
        report.note("job minutes: " + ", ".join(f"{k} {v['minutes']:.0f}{'' if v['state'] == 'ok' else ' (' + v['state'] + ')'}"
                                               for k, v in jobs.items()))
        report.note(f"CPU load during the jobs: {max(v.get('load', 0) for v in jobs.values()):.0f} at most (this machine "
                    f"has {os.cpu_count()} CPUs)")
    failed_files = sorted(p.relative_to(WORK) for p in WORK.glob("results/**/*.failed"))
    failed_files += sorted(p.relative_to(WORK) for p in WORK.glob("scenes/**/*.failed"))
    for path in failed_files[:12]:
        report.note(f"failed: {path}: {(WORK / path).read_text().strip().splitlines()[-1][:200]}")
    states = report.checks
    only_openwam = [k for k, v in states.items() if v is False and k == "openwam_follow"]
    failed = [k for k, v in states.items() if v is False and k != "openwam_follow"]
    waiting = [k for k, v in states.items() if v is None]
    if failed:
        verdict = f"SMOKE TEST: FAIL ({', '.join(failed)})"
    elif waiting:
        verdict = f"SMOKE TEST: NOT FINISHED ({', '.join(waiting)})"
    elif only_openwam:
        verdict = "SMOKE TEST: PASS, without OpenWAM (it does not follow the scripted reach well enough)"
    else:
        verdict = "SMOKE TEST: PASS"
    text = "\n".join([f"E1/E3 smoke test, {time.strftime('%F %T %Z')}", *report.lines, verdict])
    (WORK / "smoke_report.txt").write_text(text + "\n")
    write_json(WORK / "results" / "smoke_report.json", {"verdict": verdict, "checks": states, "times": times})
    print(text)
    raise SystemExit(0 if verdict.startswith("SMOKE TEST: PASS") else 2 if waiting and not failed else 1)


if __name__ == "__main__":
    main()
