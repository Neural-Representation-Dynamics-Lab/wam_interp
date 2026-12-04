"""LOC2 (pre-registered 2026-11-25 before any data): converse of LOC1. The imagined offset is executed with the action
expert blind to the current frame (C27). Is the "imagined minus present" comparison made by the video expert's future
tokens attending to the current frame? 2 x 2 on JMP1 renders (sigma 0.5): action expert sees / does not see the
current-frame tokens (hidden) x the video expert's future tokens can / cannot attend to them (blind).

    python loc2_analysis.py <out json> <n_boot> <unused> <LOC2 dir> <LOC1 dir>

Offset slope per view as loc_analysis.py, paired bootstrap over scenes.
PRIMARY (blind_hidden: no route from the present image to the actions): LOST if CI upper < 0.3; KEPT if CI lower
>= 0.6; else PARTIAL.
SECONDARY (blind: only the action expert can compare): FALLBACK if slope >= 0.6; NO FALLBACK if CI upper < 0.3; else
PARTIAL. A loss under blind alone could also be disruption of off-distribution future tokens: read with the native
change sizes (descriptive) and with blind vs blind_hidden.
Checks: seen and hidden cells equal LOC1's (same seeds); the run's checks (native seen = base, hiding and blinding
change native).
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("loc_analysis", Path(__file__).with_name("loc_analysis.py"))
la = importlib.util.module_from_spec(spec)
spec.loader.exec_module(la)
VIEWS = ("seen", "hidden", "blind", "blind_hidden")


def analyze(scenes, nb):
    names = sorted({k.split("/")[0] for a in scenes.values() for k in a if k.startswith("jump_")})
    keys, rng = sorted(scenes), np.random.default_rng(0)
    reps = []
    for _ in range(nb):
        s = [scenes[k] for k in rng.choice(keys, len(keys))]
        reps.append({v: la.slope(s, names, v) for v in VIEWS})
    est = {v: la.slope(list(scenes.values()), names, v) for v in VIEWS}
    ci = {v: np.quantile([r[v] for r in reps], [0.025, 0.975]).tolist() for v in VIEWS}
    bh, b = ci["blind_hidden"], ci["blind"]
    primary = "LOST" if bh[1] < 0.3 else "KEPT" if bh[0] >= 0.6 else "PARTIAL"
    secondary = "FALLBACK" if est["blind"] >= 0.6 else "NO FALLBACK" if b[1] < 0.3 else "PARTIAL"
    native = {v: float(np.mean([np.linalg.norm(a[f"native/{v}"] - a["base"]) for a in scenes.values()]))
              for v in VIEWS}
    return {"scenes": len(keys), "renders": names, "primary_blind_hidden": primary, "secondary_blind": secondary,
            "slope": {v: {"est": est[v], "ci95": ci[v]} for v in VIEWS},
            "by_window": {v: {w: la.slope(list(scenes.values()), names, v, sl) for w, sl in la.ja.WINDOWS.items()}
                          for v in VIEWS},
            "native_change_norm": native}


def selftest():
    rng = np.random.default_rng(0)
    out = {}
    for i in range(40):
        a = {"base": np.zeros((32, 7))}
        for n in ["jump_0"] + [f"jump_{d}{s}" for d in ("py", "ny") for s in (6, 12, 18)] + ["native"]:
            for v, g in (("seen", 0.8), ("hidden", 0.86), ("blind", 0.7), ("blind_hidden", 0.05)):
                c = np.zeros((32, 7))
                c[:8, 1] = g * (la.ja.x_of(n) if n != "native" else 0.0) / 8 + rng.normal(0, 0.02)
                a[f"{n}/{v}"] = c
        out[f"s{i}"] = a
    r = analyze(out, 200)
    assert r["primary_blind_hidden"] == "LOST" and r["secondary_blind"] == "FALLBACK", r
    print("selftest ok", flush=True)


def main():
    selftest()
    out, nb, run, loc1 = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4]), Path(sys.argv[5])
    scenes, old = la.load(run), la.load(loc1)
    same = all(np.array_equal(scenes[s][k], old[s][k]) for s in old for k in old[s])
    R = {"checks": {"seen_hidden_equal_loc1": same}, **analyze(scenes, nb)}
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
