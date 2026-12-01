"""JMP3 secondary (pre-registered 2026-11-25 before any JMP3 data): the position read mid-episode (units after a
40-step native advance) minus at t = 0 (JMP1, 17588), sigma 0.5, independent bootstraps over each run's scenes.
SAME if the 95% CI of the difference lies inside +/-0.1; DIFFERENT if it excludes 0; else INCONCLUSIVE. Descriptive:
mid-episode slope by the gripper command held in the renders (closed +1 / open -1). The primary is the frozen
jump_analysis.py rule on the JMP3 run.

    python jump3_compare.py <out json> <n_boot> <unused> <JMP3 dir> <JMP1 dir>
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("jump_analysis", Path(__file__).with_name("jump_analysis.py"))
ja = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ja)
NAMES = ["jump_0"] + [f"jump_{d}{n}" for d in ("py", "ny") for n in (6, 12, 18)]


def boot(scenes, nb, rng):
    keys = sorted(scenes)
    return np.array([ja.slope([scenes[k] for k in rng.choice(keys, len(keys))], NAMES, 0.5) for _ in range(nb)])


def main():
    out, nb, mid_dir, start_dir = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4]), Path(sys.argv[5])
    mid, start = ja.load(mid_dir), ja.load(start_dir)
    rng = np.random.default_rng(0)
    bm, bs = boot(mid, nb, rng), boot(start, nb, rng)
    est = ja.slope(list(mid.values()), NAMES, 0.5) - ja.slope(list(start.values()), NAMES, 0.5)
    lo, hi = np.quantile(bm - bs, [0.025, 0.975]).tolist()
    call = "SAME" if -0.1 < lo and hi < 0.1 else "DIFFERENT" if lo > 0 or hi < 0 else "INCONCLUSIVE"
    grip = {s: float(a["target/scripted/jump_0"][0, 6]) for s, a in mid.items()}
    split = {}
    for g in sorted(set(grip.values())):
        sub = {s: a for s, a in mid.items() if grip[s] == g}
        b = boot(sub, nb, rng)
        split["closed" if g > 0 else "open"] = {"scenes": len(sub), "slope": ja.slope(list(sub.values()), NAMES, 0.5),
                                                "ci95": np.quantile(b, [0.025, 0.975]).tolist()}
    res = {"scenes": {"mid": len(mid), "start": len(start)}, "delta": {"est": est, "ci95": [lo, hi], "call": call},
           "by_held_gripper": split}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
