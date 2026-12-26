"""Before a model's long stages: one start through every kind of test, on the real weights. If something fails here, only
this model's stages are held back.

    python -m e1e3.selfcheck --model fastwam
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

from . import competence, episodes, grasp, onechunk, success
from .closedloop import SETTINGS, episode
from .common import WORK, protocol, write_json
from .models import load
from .prepare import result
from .scenes import tasks_of


def exact_episodes(policy, proto, tasks, plus, calls=3):
    """Three calls of a normal episode, against the same with its own video put back at every call, and against one in
    which its plan is rendered (with an edit) but not used. All three must take the same path."""
    row = proto["full"]["success_episodes"][policy.name][0]
    limit = calls * SETTINGS[policy.name]["replan"]
    futures = {"normal": None, "put back": {"execute": "putback"}, "rendered, not used": {"execute": "own"}}
    paths = {}
    for name, options in futures.items():
        scene, seed = success.open_episode(proto, tasks, plus, row, policy.name)
        try:
            future = None
            if options is not None:
                _, look, _ = success.options(proto, scene, "table", row, policy.name)
                drift = 0.03 * success.sideways(scene)
                future = success.PlanFuture(look=look, offset=drift, replan=SETTINGS[policy.name]["replan"], **options)
            _, arrays = episode(policy, scene, scene.warm, seed, future=future, limit=limit)
            paths[name] = arrays
        finally:
            scene.close()
    out = {}
    for name in list(futures)[1:]:
        apart = {key: float(np.abs(paths[name][key] - paths["normal"][key]).max()) for key in ("commands", "eef", "objects")}
        out[f"episode with its own video {name}: commands at most {apart['commands']:.2g} apart, hand and objects "
            f"{1000 * max(apart['eef'], apart['objects']):.2g} mm"] = apart["commands"] < 0.01 and max(
                apart["eef"], apart["objects"]) < 0.001
    return out


def rows_to_try(proto, model):
    """The first episode, the first with a distractor and the first LIBERO-Plus variant of the success stage."""
    rows, easy = proto["full"]["success_episodes"][model], success.WITH_DISTRACTOR
    picks = [rows[0], next(r for r in rows if r["task"] in easy and "variant" not in r)]
    picks += [r for r in rows if "variant" in r][:1]
    return [r for i, r in enumerate(picks) if r not in picks[:i]]


def short_episodes(policy, proto, tasks, plus, folder):
    """Two calls of an episode of every condition of the success and competence stages."""
    out, limit = {}, 2 * SETTINGS[policy.name]["replan"]
    if policy.name in proto["full"]["success_episodes"]:
        for row in rows_to_try(proto, policy.name):
            for condition in proto["full"]["success"][policy.name]["conditions"]:
                if condition == "distractor" and row["task"] not in success.WITH_DISTRACTOR:
                    continue
                name = f"{condition}/{row['name']}"
                success.run_episode(policy, proto, tasks, plus, name, condition, row, folder / "success", limit)
                result = json.loads((folder / "success" / f"{name}.json").read_text())
                if "skipped" in result:
                    out[f"success, {name}: {result['skipped']}"] = "variant" in row  # fine in a changed scene only
                    continue
                change = result["future"]["latent_change"]
                fine = change is None or 0 < change < 10
                out[f"success, {name}"] = bool(fine and result["steps"] == limit)
    names = proto["full"]["competence"][policy.name]
    done = set()
    for name in names:
        for condition in competence.conditions(proto, name):
            if condition not in done:
                done.add(condition)
                competence.run_episode(policy, proto, tasks, name, condition, folder / "competence", limit)
                result = json.loads((folder / "competence" / condition / f"{name}.json").read_text())
                out[f"competence, {condition}/{name}"] = result["steps"] == limit
    return out


def ready(what, name):
    """The pack of this start, built now if its own job did not manage to."""
    if not result(what, name).exists():
        subprocess.run([sys.executable, "-m", "e1e3.prepare", f"{what}:{name}", "--jobs", "1"], check=True,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    model, proto, folder = args.model, protocol(), WORK / "results" / "check"
    report = folder / f"{model}.json"
    if report.exists() and json.loads(report.read_text())["passed"]:
        print("already passed")
        return
    checks, began = {}, time.time()
    tasks = tasks_of(proto)
    policy = load(model, WORK / "weights")
    if model == "lingbot_va":
        for which in ("smoke", "rest"):  # usually nothing is left to do here
            episodes.run_all(policy, tasks, [f"t{t}_s{s}" for t, s in episodes.baseline(model, which)])
        rows = [json.loads(p.read_text()) for p in (WORK / "results" / "baseline" / model).glob("t*.json")]
        solved, need = sum(r["success"] for r in rows), proto["gates"]["lingbot_va_all_min"]
        checks[f"{solved} of {len(rows)} normal episodes solved, {need} of 50 needed"] = bool(
            solved >= need and len(rows) == 50) or bool(os.environ.get("E1E3_TINY"))
        if not all(checks.values()):  # the rest would not mean much
            write_json(report, {"model": model, "passed": False, "checks": checks})
            raise SystemExit(f"FAIL  {next(iter(checks))}")
    plus = None
    if model in proto["full"]["success"]:
        plus = success.variants(proto)
        for row in rows_to_try(proto, model):
            ready("success", success.scene_name(row))
        checks.update(exact_episodes(policy, proto, tasks, plus))
    checks.update(short_episodes(policy, proto, tasks, plus, folder / model))
    for stage, run in (("cells", lambda n, f: onechunk.run_start(policy, tasks, proto, WORK / "scenes/cells" / model, n, f)),
                       ("grasp", lambda n, f: grasp.run_start(policy, tasks, proto, n, f))):
        name = proto["full"][stage][model][0]
        out = WORK / "results" / stage / model / f"{name}.json"
        if not out.exists():
            ready(f"cells/{model}" if stage == "cells" else stage, name)
            run(name, out)
        row = json.loads(out.read_text())
        checks[f"{stage}, {name}"] = "skipped" not in row
        if stage == "cells" and "skipped" not in row:
            match = [c["error"] for c in row["clip_start"].values() if c["match"]]
            differ = [c["error"] for name, c in row["clip_start"].items() if not c["match"] and ":0.5" not in name]
            checks[f"clip start against the live view: at most {max(match):.3g} where the scenes match, usually "
                   f"{np.median(differ):.3g} (at least {min(differ):.3g}) where they differ"] = bool(
                       max(match) < 0.5 * np.median(differ))
            checks[f"own video put back changes the actions by at most {max(row['checks']['putback']):.2g}"] = max(
                row["checks"]["putback"]) <= onechunk.EXACT
    passed = all(checks.values())
    write_json(report, {"model": model, "passed": passed, "checks": checks, "seconds": time.time() - began})
    for text, state in checks.items():
        print(f"{'PASS' if state else 'FAIL'}  {text}", flush=True)
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
