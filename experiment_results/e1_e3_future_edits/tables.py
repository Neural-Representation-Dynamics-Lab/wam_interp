"""Recomputes every table of this folder from the merged result files.

    python tables.py            write the results.json files and the tables inside the README files again
    python tables.py --check    change nothing, exit with 1 if a number would change

Needs numpy only. The files are put back into the layout the experiments wrote, one file per episode, in a temporary folder.
Then the analysis in code/e1e3 reads them. It was written before the models ran.
"""
import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for name in ("E1E3_TINY", "EXTRA", "E1E3_WORK"):  # settings of the runner that would change the lists
    os.environ.pop(name, None)
sys.path.insert(0, str(HERE / "code"))
sys.dont_write_bytecode = True
from e1e3 import moreresults, results  # noqa: E402

NAMES = {"fastwam": "Fast-WAM", "lingbot_va": "LingBot-VA", "openwam": "OpenWAM"}
MODELS = tuple(NAMES)


# --- back to one file per episode ---------------------------------------------------------------------------------------
def spread(source, folder):
    """{name: record} in one file -> one file per record."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, record in json.loads(source.read_text()).items():
        (folder / f"{name}.json").write_text(json.dumps(record))


def spread_paths(source, folder):
    """Hand paths, starts x seeds x steps x xyz per cell (NaN: no such cell or step) -> one file per start."""
    with np.load(source) as data:
        arrays = {key: data[key] for key in data.files}
    starts, seeds = arrays.pop("starts"), arrays.pop("seeds")
    for i, start in enumerate(starts):
        out = {"side": arrays["side"][i]} if "side" in arrays else {}
        for cell, x in arrays.items():
            if cell == "side":
                continue
            lanes = {f"{cell}/eef": x[i]} if cell.startswith("script/") else {
                f"{seed}/{cell}/eef": x[i, j] for j, seed in enumerate(seeds)}
            for key, path in lanes.items():
                path = path[~np.isnan(path).any(-1)]
                if len(path):
                    out[key] = path
        np.savez(folder / f"{start}.npz", **out)


def unpack(work):
    """The folder of this pull request -> ``work``/<stage>/<model>/..., as the analysis reads it."""
    for number, stage in (("1_competence", "competence"), ("4_edited_future_episodes", "success"), ("6_normal_view", "views"),
                          ("7_arm_or_objects", "parts")):
        for source in sorted((HERE / number / "episodes").glob("*/*.json")):
            spread(source, work / stage / source.parent.name / source.stem)
    for model in MODELS:
        for number, stage in (("2_one_chunk_edits", "cells"), ("3_grasp_side", "grasp"), ("5_later_start", "late")):
            spread(HERE / number / "starts" / f"{model}.json", work / stage / model)
            paths = HERE / number / "hand_paths" / f"{model}.npz"
            if paths.exists():
                spread_paths(paths, work / stage / model)
        for point in ("reach", "carry"):
            source = HERE / "7_arm_or_objects" / "one_chunk" / model
            spread(source / f"{point}.json", work / "partchunk" / model / point)
            spread_paths(source / f"{point}_hand_paths.npz", work / "partchunk" / model / point)
        paths = HERE / "4_edited_future_episodes" / f"unedited_hand_paths_{model}.npz"
        if paths.exists():
            with np.load(paths) as data:
                ends = np.cumsum(data["length"])
                for name, one in zip(data["episodes"], np.split(data["eef"], ends[:-1])):
                    np.savez(work / "success" / model / "unedited" / f"{name}.npz", eef=one)


# --- numbers as text ----------------------------------------------------------------------------------------------------
def share(ci):
    return f"{ci['mean']:.2f} [{ci['low']:.2f}, {ci['high']:.2f}]".replace("-0.00", "0.00") if ci else "-"


def points(ci, sign=1):
    a, b = sorted((sign * ci["low"], sign * ci["high"]))
    return f"{100 * sign * ci['mean']:+.1f} [{100 * a:+.1f}, {100 * b:+.1f}]"


def percent(x):
    return f"{100 * x:.1f}%"


def grid(head, rows):
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


def by_model(title, rows, cell):
    """One row per (label, key), one column per model."""
    return grid([title, *NAMES.values()], [[label, *(cell(m, key) for m in MODELS)] for label, key in rows])


# --- the tables -----------------------------------------------------------------------------------------------------------
CHANGES = [("Target moved 3 cm", "target"), ("Distractor moved 3 cm", "distractor"), ("Table tinted", "table"),
           ("Walls tinted", "wall"), ("Lights dimmed", "light"), ("Mug turned by 180 degrees", "turned")]
TARGET = [("Target and arm both moved (main test)", "coherent"), ("**Only the target moved**", "target alone"),
          ("**Only the arm moved**", "arm alone"), ("Live view: target really moved", "live view"),
          ("Everything moved: live view, target, arm", "everything moved"),
          ("Extra effect when target and arm agree", "target and arm agree"),
          ("Extra effect when live view and future agree", "live view and future agree"),
          ("The model's own future, target really moved", "own future, target really moved")]
KINDS = [("All four", "all four kinds"), ("Light", "Light Conditions"), ("Background", "Background Textures"),
         ("Sensor noise", "Sensor Noise"), ("Camera", "Camera Viewpoints")]
PARTS = [("As it was", "plain"), ("`no_arm`", "no_arm"), ("`no_objects`", "no_objects"), ("`arm_frozen`", "arm_frozen"),
         ("`objects_frozen`", "objects_frozen"), ("`all_frozen`", "all_frozen"), ("The model's own future", "own")]


def tables(one, two):
    """{(README, name): table}. one, two: the summaries of results.py and moreresults.py."""
    out = {}

    def competence(m, key):
        r = one[m]["competence"][key]
        return f"{percent(r['success'])} against {percent(r['plain'])} (n={r['episodes']}), {'passed' if r['passed'] else '**failed**'}"
    out["1_competence", "success"] = by_model("Change in the real scene", CHANGES, competence)

    def follow(m, key):
        r = one[m]["competence"]
        return share(r["target"]["grasp moves with the target"]) if key == "target" else f"{r['turned']['change of side in degrees']:.0f} degrees"
    out["1_competence", "grasp"] = by_model("Where the hand first closes", [
        ("Moves with the moved target, share of the real move", "target"),
        ("Mug turned by 180 degrees: median change of the side taken, seen from the handle (0 = turned along)", "turned")], follow)

    chunk = lambda m: one[m]["one_chunk"]
    out["2_one_chunk_edits", "target"] = by_model("Response, as a share of the 3 cm shown", TARGET,
                                                 lambda m, k: share(chunk(m)["target"][k]))
    plain = [("Distractor moved 3 cm", "distractor"), ("Table tinted", "table"), ("Walls tinted", "wall"), ("Lights dimmed", "light")]

    def small(m, key):
        r = chunk(m)["unimportant"].get(key)
        return f"{share(r['both edited'])}, {r['both edited, mm']['mean']:.1f} mm" if r else "not run"
    out["2_one_chunk_edits", "unimportant"] = by_model("Edit, in the live view and the future", plain, small)

    def more(m, key):
        r = chunk(m)["unimportant"].get(key)
        return f"{share(r['target of the same size minus this'])}, size x{r['size against the moved target']:.2f}" if r else "not run"
    out["2_one_chunk_edits", "selective"] = by_model("Moved target of the same size, minus this edit", plain, more)
    out["2_one_chunk_edits", "controls"] = by_model("Control", [
        ("Random change of the latents, as large as the moved target's", "random change"),
        ("Own future decoded and encoded again", "decoded and encoded")], lambda m, k: share(chunk(m)[k]))
    speed = [(f"{a}: {b}", (a, b)) for a in ("scripted reach", "own future") for b in ("early minus late", "half speed minus normal", "normal")]
    out["2_one_chunk_edits", "timing"] = by_model("How far along its path the hand is at mid-chunk", speed, lambda m, k: share(
        chunk(m)["timing"].get(k[0], {}).get(k[1])))
    tests = [("Target and arm both moved", "coherent"), ("Only the target moved", "target alone"), ("Distractor", "distractor"),
             ("Table", "table"), ("Walls", "wall"), ("Lights", "light")]
    word = lambda row: f"{row['verdict']} (p {row['holm_p']:.2g})" if row else "not run"
    out["2_one_chunk_edits", "verdicts"] = by_model("Main test", tests, lambda m, k: word(one[m]["verdicts"].get(k)))

    grasp = lambda m: one[m]["grasps"]
    out["3_grasp_side", "response"] = by_model("Response, as a share of what is shown", [
        ("**Side of the mug**", "side"), ("Depth, taken beside the handle", "depth, beside"),
        ("Depth, taken opposite the handle", "depth, opposite")], lambda m, k: share(grasp(m)[k]))
    out["3_grasp_side", "own"] = by_model("Own future", [
        ("Hand is at the mug when the fingers close", "own"), ("The same, mug really turned", "own:turned")],
        lambda m, k: percent(grasp(m)["at the mug"][k]))
    out["3_grasp_side", "verdict"] = by_model("Main test", [("Grasp side", "grasp side")], lambda m, k: word(one[m]["verdicts"][k]))

    edits = [("Arm drifts 3 cm", "arm"), ("Table tinted", "table"), ("Walls tinted", "wall"), ("Distractor drawn 3 cm away", "distractor"),
             ("Table tinted in the future and for real", "table_both")]
    rows = []
    for m, where in (("fastwam", "in distribution"), ("fastwam", "out of distribution"), ("lingbot_va", "in distribution")):
        for label, key in edits:
            r = one[m]["success"][where].get(key)
            if r:
                rows.append([NAMES[m], "LIBERO-10" if where == "in distribution" else "LIBERO-Plus", label, percent(r["success"]),
                             percent(r["plain"]), r["episodes"], points(r["difference"]), f"{r['lost']} / {r['won']}", f"{r['mcnemar_p']:.2g}"])
    out["4_edited_future_episodes", "success"] = grid(
        ["Model", "Episodes", "Edit of the future", "Solved", "Unedited, same episodes", "n", "Difference in points", "Lost / won", "McNemar p"], rows)

    late = lambda m: two[m]["late"]
    out["5_later_start", "target"] = by_model("Response, as a share of the shift shown", TARGET, lambda m, k: share(late(m)["target"][k]))
    out["5_later_start", "change"] = by_model("Later start minus the start of the episode, same starts", [
        ("Target and arm both moved", "coherent"), ("Only the target moved", "target alone"),
        ("The model's own future, target really moved", "own future, target really moved")],
        lambda m, k: share(late(m)["later minus earlier, same starts"][k]))
    out["5_later_start", "verdicts"] = by_model("Main test", tests[:2], lambda m, k: word(late(m)["verdicts"].get(k)))
    out["5_later_start", "starts"] = by_model("Starts", [("Used", 0), ("Left out", 1)], lambda m, k: late(m)["starts"] if k == 0
                                              else len(late(m)["left out"]))

    ways = ("both_shifted", "imagination_normal", "action_normal", "both_normal")
    rows, gains = [], []
    for m in MODELS:
        for label, key in KINDS:
            t = two[m]["views"]["kinds"][key]
            rows.append([NAMES[m], label, t["episodes"], *(percent(t["success"][w]) for w in ways), t["reading"]])
            gains.append([NAMES[m], label, *(points(t[k]) for k in ("imagination", "action side", "loss"))])
    out["6_normal_view", "success"] = grid(["Model", "Change", "Episodes per condition", *(f"`{w}`" for w in ways), "Reading by the fixed rule"], rows)
    out["6_normal_view", "gains"] = grid(["Model", "Change", "Normal view for the imagination", "Normal view for the action side", "For both"], gains)
    fix = two["fastwam"]["views"]["repairs"]
    out["6_normal_view", "repair"] = grid(["Fast-WAM, light", "Solved", "Against `both_shifted`", "Against `decoded`"], [
        ["`decoded`", percent(fix["success"]["decoded"]), points(fix["decoded minus both_shifted"]), "-"],
        ["`matched`", percent(fix["success"]["matched"]), points(fix["matched minus both_shifted"]), points(fix["matched minus decoded"])]])

    whole = lambda m: two[m]["parts"]
    square = [("Future unedited", "unedited"), ("`objects_frozen`: arm moves, objects stand still", "objects_frozen"),
              ("`arm_frozen`: arm stands still, objects move", "arm_frozen"), ("`all_frozen`: still picture", "all_frozen")]
    out["7_arm_or_objects", "square"] = by_model("Solved, on the episodes that ran in all four", square,
                                                 lambda m, k: percent(whole(m)["cross"]["success"][k]) + f" of {whole(m)['cross']['episodes']}")
    out["7_arm_or_objects", "effects"] = by_model("Cost in points", [
        ("**A still arm**", "a still arm"), ("The contradiction between arm and objects", "the contradiction"),
        ("Difference of the two", "still arm minus contradiction")], lambda m, k: points(whole(m)["cross"][k]))
    label = dict([(k, l) for l, k in PARTS] + [("arm", "Arm drifts 3 cm"), ("table", "Table tinted")])
    rows = [[NAMES[m], where, label[k], percent(r["success"]), percent(r["plain"]), r["episodes"], points(r), f"{r['lost']} / {r['won']}"]
            for m in MODELS for where in ("LIBERO-10", "LIBERO-Plus") for k, r in whole(m).get(where, {}).items()]
    out["7_arm_or_objects", "episodes"] = grid(
        ["Model", "Episodes", "Future", "Solved", "Unedited, same episodes", "n", "Loss in points", "Lost / won"], rows)
    out["7_arm_or_objects", "verdicts"] = by_model("Main test", [(k[0].upper() + k[1:], k) for k in (
        "the objects", "the arm", "the arm's motion", "the contradiction")], lambda m, k: word(whole(m)["verdicts"][k]))
    for point in ("reach", "carry"):
        out["7_arm_or_objects", point] = by_model("Share of the way shown that the hand goes", PARTS,
                                                 lambda m, k: share(two[m]["partchunk"][point]["way"][k]))
    return out


def fill(text, name, table):
    """The table between its two marks, or an error if the README does not have them."""
    pattern = re.compile(rf"(<!-- table: {re.escape(name)} -->\n).*?(<!-- end -->)", re.S)
    if len(pattern.findall(text)) != 1:
        raise SystemExit(f"No place for the table '{name}'")
    return pattern.sub(lambda match: match[1] + table + "\n" + match[2], text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        unpack(work)
        one, two = results.read(work, strict=True), moreresults.read(work, strict=True)
    files = {HERE / folder / "results.json": json.dumps({m: pick(m) for m in MODELS if pick(m)}, indent=1, default=float) + "\n"
             for folder, pick in {
                 "1_competence": lambda m: one[m]["competence"],
                 "2_one_chunk_edits": lambda m: {**one[m]["one_chunk"], "verdicts": {k: v for k, v in one[m]["verdicts"].items() if k != "grasp side"}},
                 "3_grasp_side": lambda m: {**one[m]["grasps"], "verdict": one[m]["verdicts"]["grasp side"]},
                 "4_edited_future_episodes": lambda m: one[m]["success"],
                 "5_later_start": lambda m: two[m]["late"], "6_normal_view": lambda m: two[m]["views"],
                 "7_arm_or_objects": lambda m: {"full episodes": two[m]["parts"], "one chunk": two[m]["partchunk"]}}.items()}
    for (folder, name), table in tables(one, two).items():
        path = HERE / folder / "README.md"
        files[path] = fill(files.get(path) or path.read_text(), name, table)
    changed = [p for p, text in files.items() if not p.exists() or p.read_text() != text]
    if not check:
        for path in changed:
            path.write_text(files[path])
    for path in changed:
        print(("would change: " if check else "written: ") + str(path.relative_to(HERE)))
    print(f"{len(files)} files, {len(changed)} {'differ' if check else 'written'}")
    raise SystemExit(1 if check and changed else 0)


if __name__ == "__main__":
    main()
