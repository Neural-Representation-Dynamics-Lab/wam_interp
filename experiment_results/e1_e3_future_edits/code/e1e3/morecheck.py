"""Before a long stage of parts 3 and 4 starts for a model: does it do what it should on the real weights? If something fails
here, only this stage of this model is held back.

    python -m e1e3.morecheck --stage late --model fastwam
"""
import argparse
import json
import os
import time

import numpy as np

from . import late, partchunk, parts, success, views
from .clips import open_scene
from .closedloop import SETTINGS, episode, episode_seed, native
from .common import WORK, protocol, write_json
from .models import load, observation
from .onechunk import EXACT
from .scenes import FORMATS, Edits, parse, tasks_of
from .sim import Scene
from .success import variants


def same_as_recorded(policy, proto, tasks, name):
    """The third call of a recorded normal episode again: the state, the pictures and LingBot-VA's memory are rebuilt from
    the recorded commands, and the policy must give the recorded commands once more. -> largest difference."""
    old, (task, state), lingbot = late.recorded(policy.name, name), parse(name), policy.name == "lingbot_va"
    scene = open_scene(proto, tasks, task, state)
    try:
        base, step = Edits(proto, scene, task, state).bases["plain"], late.chunk_start(2) if lingbot else 20
        done = late.repeat(scene, base, old["commands"][:step], {"live": {}}, FORMATS[policy.form][0], lingbot)
        seen = [observation(shot["live"], where, scene.instruction) for shot, where in zip(done["shots"], done["states"])]
        if lingbot:
            policy.recall(late.relive(policy, seen, old["commands"], 2), copy=True)
        count = SETTINGS[policy.name]["replan"]
        again = native(policy, seen[-1], episode_seed(42, task, state) + 2)[:count]
        return float(np.abs(again - old["commands"][step:step + count]).max())
    finally:
        scene.close()


def usable(proto, model):
    """The first scene of every kind of change that can be used."""
    out = {}
    for row in views.rows_of(proto, model):
        note = views.note_path(row["variant"])
        if row["category"] not in out and note.exists() and "error" not in json.loads(note.read_text()):
            out[row["category"]] = row
    return list(out.values())


def same_paths(policy, proto, tasks, plus, row, calls=3):
    """Three calls of an episode in a changed scene, twice each: the normal episode against one that goes through the two
    views although both are the same, and the normal view on both sides against the original scene on its own."""
    limit = calls * SETTINGS[policy.name]["replan"]
    paths = {}
    for name in ("normal", "two views", "normal view", "original scene"):
        scene, seed = views.open_pair(proto, tasks, plus, row, policy.name)
        try:
            look, future = {}, None
            if name == "two views":
                future = views.TwoViews({})
            elif name == "normal view":
                look = views.NORMAL
            elif name == "original scene":
                words, seeds, state = scene.instruction, scene.seeds, plus[str(row["variant"])][1]()[0]
                scene.close()
                scene = Scene(tasks[row["task"]][0], state, warmup=SETTINGS[policy.name]["wait"], seed=seeds[0],
                              episode_seed=seeds[1])
                scene.instruction = words  # LIBERO-Plus ends its instructions in the name of the change
            _, paths[name] = episode(policy, scene, scene.warm, seed, look=look, future=future, limit=limit)
        finally:
            scene.close()
    apart = lambda a, b: max(float(np.abs(paths[a][k] - paths[b][k]).max()) for k in ("commands", "eef", "objects"))
    return apart("two views", "normal"), apart("normal view", "original scene")


def check_late(policy, proto, tasks):
    checks, names = {}, late.names_of(proto, policy.name)
    checks[f"{len(names)} recorded normal episodes to start from"] = bool(names)
    if not names:
        return checks
    apart = same_as_recorded(policy, proto, tasks, names[0])
    checks[f"a recorded episode goes on as recorded: commands at most {apart:.2g} apart"] = bool(
        apart <= EXACT or os.environ.get("E1E3_TINY"))  # tiny models did not record it
    for name in names[:3]:  # one that can be used
        out = WORK / "results" / "late" / policy.name / f"{name}.json"
        if not out.exists():
            late.run_start(policy, tasks, proto, name, out)
        row = json.loads(out.read_text())
        if "skipped" not in row:
            checks[f"later start {name}: own video put back changes the actions by {row['checks']['putback']:.2g}"] = True
            return checks
    return {**checks, "none of the first three later starts can be used": False}


def check_views(policy, proto, tasks):
    plus, checks, rows = variants(proto), {}, usable(proto, policy.name)
    checks[f"scenes of {len(rows)} of 4 kinds of change can be used"] = len(rows) == 4
    for row in rows[:1] if policy.name == "lingbot_va" else rows:
        two, original = same_paths(policy, proto, tasks, plus, row)
        checks[f"{row['name']}: two equal views give the normal episode, at most {two:.2g} apart"] = two <= EXACT
        checks[f"{row['name']}: the normal view gives the episode of the original scene, at most {original:.2g} apart"] = \
            original <= EXACT
    limit, folder = 2 * SETTINGS[policy.name]["replan"], WORK / "results" / "check3" / policy.name
    names = {row["name"] for row in rows}
    for name, condition, row in views.episodes_of(proto, policy.name):
        if row["name"] in names:
            views.run_episode(policy, proto, tasks, plus, name, condition, row, folder, limit)
            got = json.loads((folder / f"{name}.json").read_text())
            checks[f"{name}, two calls"] = got["steps"] == limit
    return checks


def check_partchunk(policy, proto, tasks):
    checks, names = {}, partchunk.names_of(proto, policy.name)
    checks[f"{len(names)} points of recorded normal episodes to start from"] = bool(names)
    for point in partchunk.POINTS:
        for unit in [n for n in names if n.startswith(point)][:3]:  # one that can be used
            out = WORK / "results" / "partchunk" / policy.name / f"{unit}.json"
            if not out.exists():
                partchunk.run_start(policy, tasks, proto, point, unit.split("/")[1], out)
            row = json.loads(out.read_text())
            if "skipped" not in row:
                sizes = [v["all"] for k, v in row["latent_change"].items() if k != "objects_frozen"]  # they may not move here
                checks[f"{unit}: own video put back changes the actions by {row['checks']['putback']:.2g}, the edits change the "
                       f"video by {min(sizes):.2f} to {max(sizes):.2f}"] = 0 < min(sizes) and max(sizes) < 10
                break
        else:
            checks[f"none of the first three starts at the point '{point}' can be used"] = False
    return checks


def check_parts(policy, proto, tasks):
    """Two calls of an episode under every condition. The unedited future must repeat part 2, where the model took part in it;
    for OpenWAM, making an edited render that is not acted on must leave no trace."""
    replan, checks, model = SETTINGS[policy.name]["replan"], {}, policy.name
    units, limit, folder = parts.episodes_of(proto, model), 2 * replan, WORK / "results" / "check3" / "parts" / model
    row = units[0][2]

    def play(future):
        scene, seed = success.open_episode(proto, tasks, {}, row, model)
        scene.remember = isinstance(future, parts.PartsFuture)
        try:
            return episode(policy, scene, scene.warm, seed, future=future, limit=limit)[1]
        finally:
            scene.close()

    old = WORK / "results" / "success" / model / "unedited" / f"{row['name']}.npz"
    if model == "openwam":
        one, two = play(None), play(parts.PartsFuture(freeze="arm", replan=replan, execute="own"))
        name = "an edited render that is not acted on"
    elif old.exists():
        one, two = play(success.PlanFuture(replan=replan)), dict(np.load(old))
        name = "the unedited future against part 2"
    else:
        one, name = None, "(there is no path of part 2 to compare the unedited future with)"
        checks[name] = True
    if one is not None:
        apart = max(float(np.abs(one[k][:limit] - two[k][:limit]).max()) for k in ("commands", "eef", "objects"))
        checks[f"{name}: at most {apart:.2g} apart"] = bool(apart <= EXACT or (model != "openwam" and os.environ.get("E1E3_TINY")))
    for name, condition, unit in units:
        if unit["name"] == row["name"]:
            parts.run_episode(policy, proto, tasks, {}, name, condition, unit, folder, limit)
            got = json.loads((folder / f"{name}.json").read_text())
            change = got["future"]["latent_change"]
            checks[f"{name}, two calls" + ("" if change is None else f", the edit changes the video by {change:.2f}")] = bool(
                got["steps"] == limit and (change is None or 0 < change < 10 or (condition == "objects_frozen" and change == 0)))
    return checks


CHECKS = {"late": check_late, "views": check_views, "partchunk": check_partchunk, "parts": check_parts}


def report_path(stage, model):
    return WORK / "results" / "check3" / f"{stage}_{model}.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=tuple(CHECKS))
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    report = report_path(args.stage, args.model)
    if report.exists() and json.loads(report.read_text())["passed"]:
        print("already passed")
        return
    proto, began = protocol(), time.time()
    tasks, policy = tasks_of(proto), load(args.model, WORK / "weights")
    checks = CHECKS[args.stage](policy, proto, tasks)
    passed = all(checks.values())
    write_json(report, {"model": args.model, "stage": args.stage, "passed": passed, "checks": checks,
                        "seconds": time.time() - began})
    for text, state in checks.items():
        print(f"{'PASS' if state else 'FAIL'}  {text}", flush=True)
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
