"""BODY1 (pre-registered 2026-12-02 before any data): which part of the imagined robot does the action expert read in
the agentview? CAM1's agentview-only sideways renders (py x speeds; wrist view from a still render of the same state)
injected at sigma 0.5 plain and with robot parts hidden in the agentview only (render-only: their geoms moved to a
geom group the renderer does not draw): hide_links (arm base and links, so the hand and fingers float), hide_gripper
(hand and fingers), hide_robot (both).

    python body_analysis.py <out json> <n_boot> <unused> <BODY1 dir> <CAM1 dir>

Slope as speed_analysis.py (policy displacement along the motion on scripted displacement, centred within scene), on
the speeds that pass SP1's frozen trackability gate, direction py only (CAM1-dir: agentview-only pz slope 0.02, nothing
to remove). Paired bootstrap over scenes. Per edit e, loss_e = slope(agent) - slope(agent~e), slope units:
  KEPT     loss_e upper CI < 0.15 (27% of CAM1's 0.56)
  LOST     slope(agent~e) CI inside +/-0.1 (CAM1's NOT READ)
  PARTIAL  otherwise (estimate reported)
CALL: GRIPPER-READ if hide_links KEPT and hide_gripper LOST; LINKS-READ if the reverse; REDUNDANT if both KEPT; JOINT if
both LOST (not separable from a generic collapse on any edited image); else GRADED. Positive control: hide_robot LOST;
if instead slope(agent~hide_robot) lower CI > 0.1, the motion is read from something other than robot pixels
(NOT ROBOT PIXELS, reported in place of the call). GATE (else no call): slope(agent) READ by CAM1's rule (lower CI > 0,
estimate >= 0.2); every unit's body checks pass (hidden geoms draw 0 agentview pixels and > 0 unedited; physics
identical with and without the edit); the plain agent slope reproduces CAM1 (same seeds, renders, GPU type) to 1e-4.
AMENDMENT (2026-12-02 06:10, before any BODY1 data): the L40 node is drained, so BODY1 may run on an L40S (CAM1 ran on an
L40). If the GPU names in nvidia-smi.csv differ, the reproduction tolerance is 0.02 (half-width of CAM1's sideways
agentview-only slope CI) and the difference is reported.
Descriptive: sigma 0.3; generic effect of each edit, mean over scenes of (still~e - still) chunk displacement along y;
pz slopes; sigma 1 equals native for every variant.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import speed_analysis as sa  # noqa: E402

EDITS = ("hide_links", "hide_gripper", "hide_robot")
VARIANTS = {"full": "", "agent": "@agent", **{e: f"@agent~{e}" for e in EDITS}}
KEEP, NULL, READ, SAME, GPU_TOL = 0.15, 0.1, 0.2, 1e-4, 0.02


def load(run, sigma):
    """variant -> rows as speed_analysis.load; 'still' -> {edit: y displacement of (still~e - still)} per scene."""
    out, still = {k: [] for k in VARIANTS}, {e: [] for e in EDITS}
    for f in sorted(Path(run, "arrays").glob("*__scripted.npz")):
        with np.load(f) as z:
            a = {k.replace("__", "/"): z[k] for k in z.files}
        scene = f.name.split("__")[0]
        for n in sorted({m.group(1) for k in a if (m := re.fullmatch(r"scripted/(p[yz]_v[\d.]+)/s[\d.]+", k))}):
            d, v = n.split("_v")
            u, e = sa.DIRS[d], a[f"eef/{n}"]
            for var, suf in VARIANTS.items():
                if f"scripted/{n}{suf}/s{sigma:g}" not in a:      # a CAM1 dir has no edited variants
                    continue
                c = a[f"scripted/{n}{suf}/s{sigma:g}"]
                out[var].append({"scene": scene, "d": d, "v": float(v), "pol": float(c[:, :3].sum(0) @ u),
                                 "tgt": float(a[f"target/scripted/{n}"][:, :3].sum(0) @ u),
                                 "vid": float(100 * (e[-1] - e[0]) @ u), "native": bool(np.array_equal(c, a["base"]))})
        for e in EDITS:
            if f"scripted/still~{e}/s{sigma:g}" in a:
                still[e].append(float((a[f"scripted/still~{e}/s{sigma:g}"] - a[f"scripted/still/s{sigma:g}"])[:, 1].sum()))
    if not out["agent"]:
        raise SystemExit(f"no agentview-only speed arrays under {run}")
    return out, still


def analyze(rows, keep, nb, seed=0):
    rows = {k: [r for r in v if r["d"] == "py" and r["v"] in keep["py"]["kept"]] for k, v in rows.items() if v}
    scenes = sorted({r["scene"] for r in rows["agent"]})
    rng = np.random.default_rng(seed)
    reps = [{k: sa.slope(v, s) for k, v in rows.items()} for s in (rng.choice(scenes, len(scenes)) for _ in range(nb))]
    est = {k: sa.slope(v, scenes) for k, v in rows.items()}
    ci = lambda f: np.quantile([f(r) for r in reps], [0.025, 0.975]).tolist()  # noqa: E731
    res = {"scenes": len(scenes), "slope": {k: {"est": est[k], "ci95": ci(lambda r, k=k: r[k])} for k in rows}, "edit": {}}
    for e in EDITS:
        lo, hi = res["slope"][e]["ci95"]
        loss = {"est": est["agent"] - est[e], "ci95": ci(lambda r, e=e: r["agent"] - r[e])}
        res["edit"][e] = {"loss": loss, "state": "KEPT" if loss["ci95"][1] < KEEP else
                          "LOST" if -NULL < lo and hi < NULL else "PARTIAL"}
    lo = res["slope"]["agent"]["ci95"][0]
    res["agent_read"] = bool(lo > 0 and est["agent"] >= READ)
    s = {e: res["edit"][e]["state"] for e in EDITS}
    res["call"] = ("NOT ROBOT PIXELS" if res["slope"]["hide_robot"]["ci95"][0] > NULL else
                   "GRIPPER-READ" if (s["hide_links"], s["hide_gripper"]) == ("KEPT", "LOST") else
                   "LINKS-READ" if (s["hide_links"], s["hide_gripper"]) == ("LOST", "KEPT") else
                   "REDUNDANT" if s["hide_links"] == s["hide_gripper"] == "KEPT" else
                   "JOINT" if s["hide_links"] == s["hide_gripper"] == "LOST" else "GRADED")
    return res


def selftest():
    keep = {"py": {"kept": [0.1, 0.2, 0.3, 0.45]}, "pz": {"kept": [0.1, 0.2, 0.3, 0.45]}}

    def fake(gains, seed=0):
        rng = np.random.default_rng(seed)
        rows = {k: [] for k in VARIANTS}
        for i in range(40):
            for v in keep["py"]["kept"]:
                tgt = 32 * v
                for k, g in gains.items():
                    rows[k].append({"scene": f"s{i}", "d": "py", "v": v, "tgt": tgt, "vid": 23 * v,
                                    "pol": g * tgt + rng.normal(0, 0.3) + 2.0 * (k != "agent"), "native": False})
        return rows

    cases = {   # planted gains (agent, hide_links, hide_gripper, hide_robot) -> expected call; edits add a generic offset
        "GRIPPER-READ": (0.56, 0.55, 0.02, 0.0), "LINKS-READ": (0.56, 0.01, 0.54, 0.0),
        "REDUNDANT": (0.56, 0.52, 0.53, 0.0), "JOINT": (0.56, 0.0, 0.01, 0.0),
        "GRADED": (0.56, 0.15, 0.45, 0.0),                                   # loss in proportion to hidden area
        "NOT ROBOT PIXELS": (0.56, 0.5, 0.5, 0.4)}
    for want, g in cases.items():
        r = analyze(fake({"full": 0.74, **dict(zip(("agent", *EDITS), g))}), keep, 300)
        assert r["call"] == want and r["agent_read"], (want, r["call"], {e: r["edit"][e] for e in EDITS})
    r = analyze(fake({"full": 0.0, "agent": 0.0, "hide_links": 0.0, "hide_gripper": 0.0, "hide_robot": 0.0}), keep, 300)
    assert not r["agent_read"]
    print("selftest ok", flush=True)


def body_checks(run):
    checks = json.loads(Path(run, "checks.json").read_text())
    want = {f"body_{c}/{e}" for c in ("hidden", "physics_identical") for e in EDITS}
    units = {u: c for u, c in checks.items() if u.endswith("/scripted")}
    return {"units": len(units), "all_present": bool(units) and all(want <= set(c) for c in units.values()),
            "failed": sorted(f"{u}:{k}" for u, c in units.items() for k in want & set(c) if not c[k])}


def gpu(run):
    return Path(run, "nvidia-smi.csv").read_text().splitlines()[1].split(",")[0].strip()


def main():
    if sys.argv[1] == "selftest":
        return selftest()
    selftest()
    out, nb, run, cam1 = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4]), Path(sys.argv[5])
    (r5, still5), (r3, still3) = load(run, 0.5), load(run, 0.3)
    keep = sa.gate(r5["full"])
    cam_rows = [r for r in load(cam1, 0.5)[0]["agent"] if r["d"] == "py" and r["v"] in keep["py"]["kept"]]
    cam_slope = sa.slope(cam_rows, sorted({r["scene"] for r in cam_rows}))
    R = {"gate_speeds": keep, "sigma0.5": analyze(r5, keep, nb), "sigma0.3": analyze(r3, keep, nb),
         "generic_still_effect_y": {e: {"sigma0.5": float(np.mean(still5[e])), "sigma0.3": float(np.mean(still3[e])),
                                        "n": len(still5[e])} for e in EDITS},
         "sigma1_equals_native": all(r["native"] for v in load(run, 1.0)[0].values() for r in v),
         "body_checks": body_checks(run)}
    agent = R["sigma0.5"]["slope"]["agent"]["est"]
    tol = SAME if gpu(run) == gpu(cam1) else GPU_TOL
    R["agent_reproduces_cam1"] = {"body1": agent, "cam1": cam_slope, "gpus": [gpu(run), gpu(cam1)], "tol": tol,
                                  "ok": abs(agent - cam_slope) <= tol}
    R["gate"] = bool(R["sigma0.5"]["agent_read"] and not R["body_checks"]["failed"] and R["body_checks"]["all_present"]
                     and R["agent_reproduces_cam1"]["ok"])
    R["call"] = R["sigma0.5"]["call"] if R["gate"] else "no call (gate failed)"
    pz = {k: [r for r in v if r["d"] == "pz" and r["v"] in keep["pz"]["kept"]] for k, v in r5.items()}
    R["pz_slopes_descriptive"] = {k: sa.slope(v, sorted({r["scene"] for r in v})) for k, v in pz.items() if v}
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps({"call": R["call"], "gate": R["gate"], **{k: R["sigma0.5"]["slope"][k]["est"]
                                                                for k in R["sigma0.5"]["slope"]}}, indent=1))


if __name__ == "__main__":
    main()
