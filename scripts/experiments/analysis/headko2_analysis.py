"""HEADKO2 (pre-registered 2026-11-25 before any data): is head 23 (layer 28; C36) why the position read halves
mid-episode (C30: 0.43 vs 0.80)? JMP1 renders after a 40-step native advance, injected as usual (full) and with head
23 / 8 / 2 of layer 28 given the still render's future K/V. Sigma 0.5, 40 scenes, SP1 seeds.

    python headko2_analysis.py <out json> <n_boot> <unused> <HEADKO2 dir>

Position slope per variant (loc_analysis.py), paired bootstrap over scenes.
PRIMARY: RESTORES if the head-23-neutralized slope reaches >= 0.7 (near JMP1's t = 0 value 0.80) with CI lower >=
0.6; NOT THE CAUSE if its delta over full is < 0.1 (CI upper < 0.15); else PARTIAL. Descriptive: delta per head, by
held gripper (closed / open, from the renders' gripper command). Check: full slope = JMP3's (0.429, same seeds).
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("headko_analysis", Path(__file__).with_name("headko_analysis.py"))
hk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hk)
la = hk.la


def analyze(scenes, nb):
    first = next(iter(scenes.values()))
    variants = sorted({k.split("/")[1] for k in first if k.startswith("jump_") and "/" in k})
    jumps = sorted({k.split("/")[0] for k in first if k.startswith("jump_")})
    keys, rng = sorted(scenes), np.random.default_rng(0)
    stat = lambda sel: {v: la.slope([scenes[k] for k in sel], jumps, v) for v in variants}  # noqa: E731
    est, reps = stat(keys), [stat(rng.choice(keys, len(keys))) for _ in range(nb)]
    ci = lambda f: np.quantile([f(r) for r in reps], [0.025, 0.975]).tolist()  # noqa: E731
    R = {"scenes": len(keys), "slope": {v: {"est": est[v], "ci95": ci(lambda r, v=v: r[v])} for v in variants},
         "delta": {v: {"est": est[v] - est["full"], "ci95": ci(lambda r, v=v: r[v] - r["full"])}
                   for v in variants if v != "full"}}
    h = R["slope"]["minus_h23"]
    d = R["delta"]["minus_h23"]
    R["primary"] = ("RESTORES" if h["est"] >= 0.7 and h["ci95"][0] >= 0.6 else "NOT THE CAUSE"
                    if d["est"] < 0.1 and d["ci95"][1] < 0.15 else "PARTIAL")
    grip = {s: float(a["jump_0/full"][0, 6] > 0) for s, a in scenes.items()}   # decoded gripper: > 0 = closed
    R["by_held_gripper_decoded"] = {}
    for g in sorted(set(grip.values())):
        sub = [scenes[s] for s in keys if grip[s] == g]
        R["by_held_gripper_decoded"]["closed" if g else "open"] = {
            "scenes": len(sub), **{v: la.slope(sub, jumps, v) for v in variants}}
    return R


def main():
    out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
    R = analyze(hk.load(run), nb)
    R["checks"] = {"full_equals_jmp3": abs(R["slope"]["full"]["est"] - 0.4294) < 0.002}
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
