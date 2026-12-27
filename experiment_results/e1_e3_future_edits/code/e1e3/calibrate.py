"""Sets the strength of every colour and light edit from the change in each model's own video latents, on initial
states 0-4 only. The aim is the change that the coherent moved target (3 cm) makes in the same task.

    python -m e1e3.calibrate --model fastwam     writes results/strengths/fastwam.json, once
"""
import argparse
import json
import os

import numpy as np

from .clips import SURFACES
from .common import WORK, protocol, work_through, write_json
from .gate import Pack
from .models import load, rms


def measure(policy, name, out):
    pack = Pack(WORK / "scenes" / "calibration" / f"{name}.npz")
    plain = policy.encode(pack.frames("plain", policy.form))
    again = rms(policy.encode(pack.frames("plain", policy.form)), plain)
    if again > 1e-3:  # the edits change the latents by about 0.05 and more
        raise RuntimeError(f"Encoding the same clip twice gives different latents ({again:.3g})")
    keys = [*pack.meta["looks"], *(["target"] if pack.meta["target"] else [])]
    sizes = {key: rms(policy.encode(pack.frames(key, policy.form)), plain) for key in keys}
    write_json(out, {"unit": name, "task": pack.meta["task"], "model": policy.name, "sizes": sizes,
                     "plain": rms(plain, 0 * plain)})


def choose(curve, wanted, largest):
    """The strength at which the change reaches ``wanted``, from [(strength, change)], linear in between."""
    points = [(0.0, 0.0), *sorted(curve)]
    for (s0, v0), (s1, v1) in zip(points, points[1:]):
        if v0 < wanted <= v1:
            return min(s0 + (s1 - s0) * (wanted - v0) / (v1 - v0), largest)
    return largest


def freeze(proto, model, rows):
    """The strengths for every task, from the sizes measured on all calibration starts."""
    out, by, full = {}, {}, proto["full"]
    for row in rows:
        by.setdefault(row["task"], []).append(row["sizes"])
    moved = {task: np.mean([r["target"] for r in sizes if "target" in r]) for task, sizes in by.items()
             if any("target" in r for r in sizes)}
    if not moved:
        raise SystemExit(f"{model}: no calibration start with a moved target")
    for task, sizes in sorted(by.items()):
        wanted = moved.get(task, np.mean(list(moved.values())))
        out[str(task)] = {"target": float(wanted)}
        for key in SURFACES:
            curve = [(s, float(np.mean([r[f"{key}:{s}"] for r in sizes]))) for s in full["calibration_strengths"]]
            strength = round(choose(curve, wanted, full["largest_base_strength"]), 3)
            size = float(np.interp(strength, *zip((0.0, 0.0), *curve)))
            out[str(task)][key] = {"strength": strength, "size": size, "ratio": size / wanted, "curve": curve}
    missing = sorted(set(range(10)) - set(by))
    if missing and not os.environ.get("E1E3_TINY"):
        raise SystemExit(f"{model}: no calibration for tasks {missing}")
    for task in missing:  # a rehearsal calibrates on a few tasks only
        out[str(task)] = out[str(min(by))]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    proto, frozen = protocol(), WORK / "results" / "strengths" / f"{args.model}.json"
    if frozen.exists():
        print("the strengths are already set")
        return
    names, folder = proto["full"]["calibration"], WORK / "results" / "calibration" / args.model
    if not all((folder / f"{n}.json").exists() for n in names):
        policy = load(args.model, WORK / "weights")
        failed = work_through([(n, n) for n in names], lambda n: folder / f"{n}.json",
                              lambda n, _: measure(policy, n, folder / f"{n}.json"))
        if failed:
            raise SystemExit(f"{len(failed)} starts failed: {failed}")
    out = freeze(proto, args.model, [json.loads((folder / f"{n}.json").read_text()) for n in names])
    write_json(frozen, out)
    for task, row in out.items():
        print(f"{args.model} task {task}: moved target {row['target']:.3f}; " + ", ".join(
            f"{key} {row[key]['strength']:.2f} (x{row[key]['ratio']:.2f})" for key in SURFACES))


if __name__ == "__main__":
    main()
