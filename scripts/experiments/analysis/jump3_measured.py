"""JMP3 (2026-11-25, POST HOC after mid-episode pre-moves were found partly blocked: measured -y offsets ~0.68 of
the commanded ones): the mid-episode and t = 0 position slopes on MEASURED offsets (jump2_analysis's definition),
sigma 0.5, near sideways renders, by held gripper. Descriptive.

    python jump3_measured.py <out json> <n_boot> <unused> <JMP3 dir> <JMP1 dir>
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("jump2_analysis", Path(__file__).with_name("jump2_analysis.py"))
j2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(j2)
NAMES = ["jump_0"] + [f"jump_{d}{n}" for d in ("py", "ny") for n in (6, 12, 18)]

out, nb, mid_dir, start_dir = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4]), Path(sys.argv[5])
mid, start = j2.load(mid_dir), j2.load(start_dir)
res = {"mid": j2.boot(mid, NAMES, j2.AXES["py"], 0.5, nb), "start": j2.boot(start, NAMES, j2.AXES["py"], 0.5, nb)}
grip = {s: float(a["target/scripted/jump_0"][0, 6]) for s, a in mid.items()}
for g in sorted(set(grip.values())):
    res["mid_" + ("closed" if g > 0 else "open")] = j2.boot({s: a for s, a in mid.items() if grip[s] == g}, NAMES,
                                                          j2.AXES["py"], 0.5, nb)
out.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
