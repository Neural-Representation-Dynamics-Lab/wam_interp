"""CAM1 by direction (2026-11-25, POST HOC after CF1 showed the agentview leading for sideways motion while CAM1's
pooled call was WRIST): slopes of full / agent-only / wrist-only per motion direction (pz, py), sigma 0.5 and 0.3,
bootstrap over scenes. Descriptive.

    python cam_dir.py <out json> <n_boot> <unused> <CAM1 dir>
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("cam_analysis", Path(__file__).with_name("cam_analysis.py"))
ca = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ca)

out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
res = {}
for sigma in (0.5, 0.3):
    rows = ca.load(run, sigma)
    for d in ca.sa.DIRS:
        sub = {k: [r for r in v if r["d"] == d] for k, v in rows.items()}
        scenes = sorted({r["scene"] for r in sub["full"]})
        rng = np.random.default_rng(0)
        reps = [{k: ca.sa.slope(v, s) for k, v in sub.items()} for s in
                (rng.choice(scenes, len(scenes)) for _ in range(nb))]
        res[f"{d}/s{sigma:g}"] = {k: {"est": ca.sa.slope(v, scenes),
                                      "ci95": np.quantile([r[k] for r in reps], [0.025, 0.975]).tolist()}
                                  for k, v in sub.items()}
out.write_text(json.dumps(res, indent=1))
for k, v in res.items():
    print(k, {c: (round(x["est"], 3), [round(y, 3) for y in x["ci95"]]) for c, x in v.items()})
