"""Progress of the full run and a first look at its results, as a short text to send back. The analysis itself is done
on our side from the files that 'pack' collects.

    python -m e1e3.fullreport
"""
import json
import os
import time

import numpy as np

from .common import WORK, protocol, write_json
from .stages import NAMES, TITLES, gpu_hours, models, progress


def rows_of(stage, model):
    folder = WORK / "results" / stage / model
    return [json.loads(p.read_text()) for p in sorted(folder.glob("**/t*.json")) + sorted(folder.glob("**/v*.json"))]


def average(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else float("nan")


def by_condition(rows):
    out = {}
    for row in [r for r in rows if "skipped" not in r]:
        out.setdefault(row["condition"], []).append(bool(row["success"]))
    return ", ".join(f"{key} {sum(v)}/{len(v)}" for key, v in out.items())


def first_look(model, lines):
    rows = rows_of("baseline", model)
    if rows:
        lines.append(f"  normal episodes solved: {sum(r['success'] for r in rows)}/{len(rows)}")
    rows = rows_of("competence", model)
    if rows:
        lines.append(f"  solved with the real scene changed: {by_condition(rows)}")
    rows = [r for r in rows_of("cells", model) if "skipped" not in r]
    if rows:
        keys = {k: None for r in rows for k in r["response"]}
        lines.append(f"  one-chunk tests, {len(rows)} starts, mean in cm: " + ", ".join(
            f"{k[:-3]} {average([r['response'].get(k) for r in rows]):.2f}" for k in keys))
        problems = [f"{r['unit']}: {p}" for r in rows for p in r["problems"]]
        if problems:
            lines.append(f"  edits with a remark: {len(problems)}, for example {problems[0]}")
    skipped = [r["unit"] for stage in ("cells", "grasp") for r in rows_of(stage, model) if "skipped" in r]
    if skipped:
        lines.append(f"  starts left out: {', '.join(skipped)}")
    rows = [r for r in rows_of("grasp", model) if "skipped" not in r]
    if rows:
        lines.append(f"  grasps, {len(rows)} starts, degrees from the handle: " + ", ".join(
            f"{cell} {np.median([abs(r['side'][f'{s}/{cell}']['degrees']) for r in rows for s in r['seeds'] if f'{s}/{cell}' in r['side']]):.0f}"
            for cell in ("beside_deep", "opposite_deep", "own", "own:turned")))
    rows = rows_of("success", model)
    if rows:
        lines.append(f"  solved with the future replaced: {by_condition(rows)}")


def last_words(name):
    log = WORK / "logs" / f"{name.replace('#', '_')}.log"
    if not log.exists():
        return ""
    noise = ("task orders", "gym", "robosuite")  # what the simulator prints when it starts
    lines = [x for x in log.read_text(errors="replace")[-40000:].splitlines()
             if x.strip() and not any(word in x.lower() for word in noise)]
    return f" ({lines[-1].strip()[:200]})" if lines else ""


def main():
    proto, lines = protocol(), [f"E1/E3 full run, {time.strftime('%F %T %Z')}"]
    rows = progress(proto)
    for stage, model, total, done, bad, _ in rows:
        lines.append(f"{'DONE' if done == total else '    '}  {TITLES[stage]:22s} {NAMES[model]:11s} {done:5d} of {total}"
                     + (f", {bad} failed" if bad else ""))
    gpus = max(len(os.environ.get("GPUS", "0").split()), 1)
    left, complete = gpu_hours(rows), all(done == total for _, _, total, done, _, _ in rows)
    if not complete:
        lines.append(f"      about {left:.0f} GPU-hours left: {left / gpus:.1f} hours on {gpus} GPUs, ready around "
                     f"{time.strftime('%a %d %b, %H:%M %Z', time.localtime(time.time() + 3600 * left / gpus))}")
    for model in models():
        path = WORK / "results" / "check" / f"{model}.json"
        if path.exists():
            check = json.loads(path.read_text())
            wrong = [text for text, state in check["checks"].items() if not state]
            lines.append(f"{NAMES[model]}: check before the long stages {'passed' if not wrong else 'FAILED: ' + '; '.join(wrong)}")
        else:
            lines.append(f"{NAMES[model]}: not checked yet")
        first_look(model, lines)
    jobs = WORK / "results" / "full_jobs.json"
    if jobs.exists():
        held = {}
        for name, job in json.loads(jobs.read_text()).items():
            if job["state"].startswith("not started"):
                held.setdefault(job["state"], []).append(name)
            elif job["state"] != "ok":
                lines.append(f"      job {name}: {job['state']}{last_words(name)}")
        for state, names in held.items():
            lines.append(f"      {len(names)} jobs {state} ({', '.join(sorted({n.split('#')[0] for n in names}))})")
    scenes = [json.loads(p.read_text()) for p in sorted((WORK / "scenes" / "success").glob("*.json"))]
    broken = [s for s in scenes if "error" in s]
    if broken:
        lines.append(f"      {len(broken)} of {len(scenes)} scenes of the success stage cannot be opened, for example "
                     f"{broken[0]['name']}: {broken[0]['error']}")
    seen = lambda s, key: any(share >= 0.02 for _, share in s["surfaces"][key]["changed"])
    dull = {key: sum(not seen(s, key) for s in scenes if "error" not in s) for key in ("table", "wall")}
    if scenes:
        lines.append(f"      success stage: a tint cannot be seen on the table in {dull['table']} and on the walls in "
                     f"{dull['wall']} of {len(scenes)} scenes")
    failed = sorted(p for folder in ("results", "scenes") for p in (WORK / folder).glob("**/*.failed")
                    if not p.with_suffix(".json").exists() and not p.with_suffix(".npz").exists())
    for path in failed[:10]:
        lines.append(f"      failed: {path.relative_to(WORK)}: {path.read_text().strip().splitlines()[-1][:200]}")
    if len(failed) > 10:
        lines.append(f"      and {len(failed) - 10} more")
    verdict = "FULL RUN: COMPLETE" if complete else "FULL RUN: NOT FINISHED"
    text = "\n".join([*lines, verdict])
    (WORK / "full_report.txt").write_text(text + "\n")
    write_json(WORK / "results" / "full_report.json", {"verdict": verdict, "progress": rows})
    print(text)
    raise SystemExit(0 if complete else 1)


if __name__ == "__main__":
    main()
