"""CL1 read (tasks/corr2.md): task success and pace under normal vs early futures, replanning every 10 or 32 steps.

Arms (cl_timing.py --arm timed, one seed): N10 / E10 = normal / early clip, replan 10; N32 / E32 = the same, replan 32.
Unit: a start (task, initial state) that every arm ran; arms are paired on the start and its episode seed. Per start:
success (0/1) and policy steps (700 when the episode fails). 95% bootstrap over tasks with their starts, 10,000 draws
(sem1_read.boot).

Gate per replan R: success of N_R, CI lower end >= 0.5; the contrasts for R are read only then.
Primary (R = 32, where the early clip's stop is executed): dS32 = success(E32) - success(N32), SESOI 0.10, two-sided,
with an exact McNemar p on the discordant starts as a cross-check; pace r32 = exp(mean log(steps E32 / steps N32))
over the starts both arms solve (their count reported), SESOI 10% (CI of the log outside +-log 1.1 -> differs).
Secondary: the same at R = 10 (E7's replan; the stop is not executed).
A run stopped by its time limit (report not completed) counts with the episodes it finished, if another run of the
arm (a tail run on the remaining starts) covers every start it did not reach.
Labels: outside the SESOI -> "lower" / "higher" (success) or "slower" / "faster" (pace); inside -> "same";
otherwise "inconclusive".
Descriptive, per arm, from each call's rescue metadata: median match distance, share of calls matched farther than
2.4 cm (the E7 rescue threshold), and progress = median over calls of the source-index advance to the next call per
executed step (1 = keeps the source's pace). NAT32=DIR[,DIR] (cl_timing.py --arm source, replan 32) is optional and
gives native success at replan 32.

CL2 (--own; cl_timing.py --arm own, the model's own future re-timed): the same arms, unit, gate, contrasts and labels;
the per-call descriptive is the median latent change of the re-timed future from the generated one.

  python cl_read.py [--own] N10=DIR[,DIR] E10=DIR[,DIR] N32=DIR[,DIR] E32=DIR[,DIR] [NAT32=DIR[,DIR]]  -> json

CL3 (--cl3; own futures, replan 32): N32 and E32 (CL2's runs), L32 = the late clip (frames 0,0,0,0,0,2,4,6,8: held,
then the path at double speed) and S32 = the slow clip (frames 0,0,1,1,2,2,3,3,4: half the path at half speed, no
fully held latent); each read against N32 as above.

  python cl_read.py --cl3 N32=DIR[,DIR] E32=DIR[,DIR] L32=DIR[,DIR] S32=DIR[,DIR] [NAT32=DIR[,DIR]]   -> json

CL3R (--cl3r; a second seed): N32, E32, L32; primary EL32 = success(E32) - success(L32) with its gate on L32, then
E32 and L32 each against N32.

  python cl_read.py --cl3r N32=DIR[,DIR] E32=DIR[,DIR] L32=DIR[,DIR]                                  -> json
MECH1 (--mech; seed 48, replan 32): CL3R's N32 and E32 and two mixes that run the arm of one re-timed future's chunk
and the gripper of the other's (cl_timing.py --grip-timing): NaEg = arm normal, gripper early; EaNg = arm early,
gripper normal. Primary G = success(NaEg) - success(N32); then A = EaNg and E = E32 each against N32; descriptive
interaction E32 - NaEg - EaNg + N32 (negative: the two halves together cost more than the sum of each).

  python cl_read.py --mech N32=DIR[,DIR] E32=DIR[,DIR] NaEg=DIR[,DIR] EaNg=DIR[,DIR]                   -> json
MECH2 (--mech2; seed 48, replan 32): N32, MECH1's EaNg, and H1 / H2 = the normal chunk with the arm dims of steps
0-15 / 16-31 from the early chunk of the same video (gripper normal). Primary H2 = success(H2) - success(N32) (the
held half's slow arm), then H1 and A = EaNg each against N32.

  python cl_read.py --mech2 N32=DIR[,DIR] EaNg=DIR[,DIR] H1=DIR[,DIR] H2=DIR[,DIR]                     -> json

MECH3 (--mech3; seed 48): N16 / E16 = normal / early own future at replan 16 (only each early chunk's moving half is
run, then the model looks again), with CL3R's N32 / E32. Primary 16 = E16 - N16; then HE = E32 - E16 (what running
the held half too costs; gated on E16) and 32 = E32 - N32.

  python cl_read.py --mech3 N16=DIR[,DIR] E16=DIR[,DIR] N32=DIR[,DIR] E32=DIR[,DIR]                    -> json
CL-LB (--lb; LingBot-VA, seed 48, replan 16 = one whole chunk): N16 / E16 / L16 = normal / early / late own future
(decoded, re-timed, encoded again; the first chunk native). Primary 16 = E16 - N16; then L16 = L16 - N16 and EL16 =
E16 - L16 (gated on L16). NAT16 = unedited LingBot-VA (cl_timing.py --arm source): what the round trip costs.

  python cl_read.py --lb N16=DIR[,DIR] E16=DIR[,DIR] L16=DIR[,DIR] [NAT16=DIR[,DIR]]                   -> json
  python cl_read.py --check-mix MIX_DIR FIRST_REF_DIR OTHER_REF_DIR [HALF]  -> first chunks compared, or an error
  python cl_read.py --check-native CHECK_DIR SOURCE_DIR                      -> episodes compared, or an error
"""
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

from sem1_read import boot

ARMS = {"N10": ("normal", 10), "E10": ("early", 10), "N32": ("normal", 32), "E32": ("early", 32)}
CONTRASTS = {"32": ("E32", "N32"), "10": ("E10", "N10")}  # key -> (arm, its normal arm), read in this order
# CL3 (--cl3, own futures, replan 32): CL2's N32 and E32 runs with the late and slow clips.
ARMS3 = {"N32": ("normal", 32), "E32": ("early", 32), "L32": ("late", 32), "S32": ("slow", 32)}
CONTRASTS3 = {"32": ("E32", "N32"), "L32": ("L32", "N32"), "S32": ("S32", "N32")}
# CL3R (--cl3r, a second seed): N32, E32, L32, with CL3's post hoc early vs late contrast pre-registered as primary.
ARMS3R = {"N32": ("normal", 32), "E32": ("early", 32), "L32": ("late", 32)}
CONTRASTS3R = {"EL32": ("E32", "L32"), "32": ("E32", "N32"), "L32": ("L32", "N32")}
# MECH1 (--mech): arm timing per arm as above; MIX holds each mix's run metadata (cl_timing.py --grip-timing).
ARMSM = {"N32": ("normal", 32), "E32": ("early", 32), "NaEg": ("normal", 32), "EaNg": ("early", 32)}
CONTRASTSM = {"G": ("NaEg", "N32"), "A": ("EaNg", "N32"), "E": ("E32", "N32")}
# MECH2 (--mech2): the arm of one chunk half from the early clip, the rest normal (cl_timing.py --half-timing --half).
ARMSM2 = {"N32": ("normal", 32), "EaNg": ("early", 32), "H1": ("normal", 32), "H2": ("normal", 32)}
CONTRASTSM2 = {"H2": ("H2", "N32"), "H1": ("H1", "N32"), "A": ("EaNg", "N32")}
# MECH3 (--mech3): replan 16 executes only the moving half of each early chunk, no splice; CL3R's replan-32 arms too.
ARMSM3 = {"N16": ("normal", 16), "E16": ("early", 16), "N32": ("normal", 32), "E32": ("early", 32)}
CONTRASTSM3 = {"16": ("E16", "N16"), "HE": ("E32", "E16"), "32": ("E32", "N32")}  # HE gated on E16
# CL-LB (--lb): LingBot-VA, whole 16-action chunks.
ARMSLB = {"N16": ("normal", 16), "E16": ("early", 16), "L16": ("late", 16)}
CONTRASTSLB = {"16": ("E16", "N16"), "L16": ("L16", "N16"), "EL16": ("E16", "L16")}
MIX = {"NaEg": {"grip_timing": "early"}, "EaNg": {"grip_timing": "normal"},
       "H1": {"half_timing": "early", "half": 1}, "H2": {"half_timing": "early", "half": 2}}
SPEC, SPEC3, SPEC3R = (ARMS, CONTRASTS), (ARMS3, CONTRASTS3), (ARMS3R, CONTRASTS3R)
SPECM, SPECM2, SPECM3 = (ARMSM, CONTRASTSM), (ARMSM2, CONTRASTSM2), (ARMSM3, CONTRASTSM3)
SPECLB = (ARMSLB, CONTRASTSLB)
NATIVE = {"NAT32": (None, 32), "NAT16": (None, 16)}
GATE, SESOI_S, SESOI_R, FAR = 0.5, 0.10, np.log(1.1), 0.024


def load_arm(name, dirs, own):
    """(task, state) -> trial over an arm's runs, after checking each run is the arm it claims to be."""
    timing, replan = {**ARMS, **ARMS3, **ARMS3R, **ARMSM, **ARMSM2, **ARMSM3, **ARMSLB, **NATIVE}[name]
    mix = MIX[name] if name in MIX else {}
    if name in NATIVE:
        expect = ("source", None, None, replan)
    else:
        expect = ("own", timing, None, replan) if own else ("timed", timing, "rollout", replan)
    trials, seeds, owed = {}, set(), set()
    for d in dirs:
        reports = sorted(Path(d).glob("libero_10_original*.json"))
        if len(reports) != 1:
            raise RuntimeError(f"{d}: expected one report, found {len(reports)}")
        report = json.loads(reports[0].read_text())
        meta, config = report["config"]["run_metadata"], report["config"]
        if not report["completed"]:  # stopped at its time limit: a tail run must cover the starts it did not reach
            owed |= {tuple(k) for k in meta["starts"]} - {(t["task_id"], t["initial_state_index"])
                                                         for t in report["trials"]}
        # runs before MECH1 / MECH2 have no mix fields; LingBot-VA runs (CL-LB) have no future field
        if (meta["arm"], meta["timing"], meta.get("future") if name in ("N16", "E16", "L16", "NAT16") else meta["future"], config["replan_steps"]) != expect or \
                any(meta.get(k) != mix.get(k) for k in ("grip_timing", "half_timing", "half")):
            raise RuntimeError(f"{d}: not arm {name}")
        seeds.add(config["seed"])
        for t in report["trials"]:
            key = (t["task_id"], t["initial_state_index"])
            if key in trials:
                raise RuntimeError(f"{name}: start {key} twice")
            trials[key] = t
    if len(seeds) != 1:
        raise RuntimeError(f"{name}: runs use seeds {sorted(seeds)}")
    if owed - set(trials):
        raise RuntimeError(f"{name}: an incomplete run's starts {sorted(owed - set(trials))} are in no other run")
    return trials


def label(ci, sesoi, low, high):
    if ci[1] > sesoi:
        return high
    if ci[2] < -sesoi:
        return low
    if ci[1] >= -sesoi and ci[2] <= sesoi:
        return "same"
    return "inconclusive"


def mcnemar(b, c):
    """Exact two-sided McNemar p for b and c discordant pairs."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def calls(trials, replan, own):
    """Match distance, far share and progress per executed step over an arm's calls (CL2: latent change)."""
    if own:
        diff = [c["own"]["future_abs_diff"] for t in trials.values() for i, c in enumerate(t["inference_metadata"])
                if i or c["own"]["future_abs_diff"] is not None]  # CL-LB: the first chunk runs native, unedited
        return {"future_abs_diff_median": float(np.median(diff)), "calls": len(diff)}
    dist, prog = [], []
    for t in trials.values():
        rescue = [c["rescue"] for c in t["inference_metadata"]]
        dist += [r["distance_m"] for r in rescue]
        prog += [(b["source_index"] - a["source_index"]) / replan for a, b in zip(rescue, rescue[1:])]
    return {"match_median_m": float(np.median(dist)), "far_share": float(np.mean(np.array(dist) > FAR)),
            "progress_median": float(np.median(prog)), "calls": len(dist)}


def read(arms, own, spec):
    """arms: name -> {(task, state): trial}; NAT32 optional; own: CL2/CL3 runs; spec: SPEC or SPEC3."""
    names, contrasts = spec
    nat = next((k for k in NATIVE if k in arms), None)
    native = arms.pop(nat) if nat else None
    common = set.intersection(*(set(t) for t in arms.values()))
    for key in common:
        if len({arms[a][key]["seed"] for a in names}) != 1:
            raise RuntimeError(f"Start {key} has different episode seeds across arms")
    units = []
    for task, state in sorted(common):
        u = {"task": task, "state": state}
        for a in names:
            u[f"s_{a}"] = float(arms[a][task, state]["success"])
            u[f"n_{a}"] = arms[a][task, state]["policy_steps"]
        for r, (x, n) in contrasts.items():
            u[f"dS{r}"] = u[f"s_{x}"] - u[f"s_{n}"]
            u[f"lr{r}"] = float(np.log(u[f"n_{x}"] / u[f"n_{n}"]))
        units.append(u)
    out = {"starts": len(units), "dropped": sorted(set.union(*(set(t) for t in arms.values())) - common),
           "success": {a: boot(units, f"s_{a}") for a in names},
           "steps_median": {a: float(np.median([u[f"n_{a}"] for u in units])) for a in names},
           "calls": {a: calls({k: arms[a][k] for k in common}, names[a][1], own) for a in names}}
    if native is not None:
        out[f"native{NATIVE[nat][1]}_success"] = [sum(native[k]["success"] for k in common if k in native),
                                   sum(k in native for k in common)]
    for r, (x, n) in contrasts.items():
        gate = out["success"][n]
        out[f"gate{r}"] = "passed" if gate[1] >= GATE else "failed: normal-timing future solves too few"
        both = [u for u in units if u[f"s_{x}"] and u[f"s_{n}"]]
        b = sum(u[f"s_{x}"] > u[f"s_{n}"] for u in units)
        c = sum(u[f"s_{x}"] < u[f"s_{n}"] for u in units)
        ds, lr = boot(units, f"dS{r}"), boot(both, f"lr{r}")
        out[f"dS{r}"], out[f"r{r}"], out[f"both_solved{r}"] = ds, [float(np.exp(v)) for v in lr], len(both)
        kx, kn = (names[x][0], names[n][0]) if names[x][0] != names[n][0] else (x, n)
        out[f"mcnemar{r}"] = {f"{kx}_only": b, f"{kn}_only": c, "p": mcnemar(b, c)}
        if out[f"gate{r}"] == "passed":
            out[f"success{r}"] = label(ds, SESOI_S, "lower", "higher")
            out[f"pace{r}"] = label(lr, SESOI_R, "faster", "slower")
    if names is ARMSM:  # descriptive: does the early arm and the early gripper's joint loss exceed the sum of each?
        for u in units:
            u["ix"] = u["s_E32"] - u["s_NaEg"] - u["s_EaNg"] + u["s_N32"]
        out["interaction"] = boot(units, "ix")
    return out


def check_native(check_dir, source_dir):
    """Every episode of the --future native check equals the source run's episode of the same name, bit for bit."""
    files = sorted(Path(check_dir, "rollouts").glob("*.npz"))
    if not files:
        raise RuntimeError(f"No episodes in {check_dir}")
    for f in files:
        a, b = np.load(f), np.load(Path(source_dir, "rollouts", f.name))
        for key in ("actions", "states"):
            if not np.array_equal(a[key], b[key]):
                raise RuntimeError(f"{f.name}: {key} differ from the source run")
    return len(files)


def check_mix(mix_dir, first_dir, other_dir, half=None, warmup=30, chunk=32):
    """Each mix episode's first chunk (the same state and seed in every run) must equal, bit for bit, the first
    reference run's chunk with the second's in the mixed part: MECH1 the gripper (dim 6), MECH2 (half 1 or 2) the
    arm dims (0-5) of that half of the chunk."""
    files = sorted(Path(mix_dir, "rollouts").glob("*.npz"))
    if not files:
        raise RuntimeError(f"No episodes in {mix_dir}")
    rows = slice(None) if half is None else slice((int(half) - 1) * chunk // 2, int(half) * chunk // 2)
    dims = [6] if half is None else list(range(6))
    for f in files:
        mix, first, other = [np.load(Path(d, "rollouts", f.name))["actions"][warmup:warmup + chunk]
                             for d in (mix_dir, first_dir, other_dir)]
        expect = first.copy()
        expect[rows, dims] = other[rows, dims]
        if not np.array_equal(mix, expect):
            raise RuntimeError(f"{f.name}: the first chunk differs from the reference runs")
    return len(files)


def main():
    if sys.argv[1] == "--check-mix":
        print(f"MIX CHECK PASSED: {check_mix(*sys.argv[2:6])} first chunks identical")
        return
    if sys.argv[1] == "--check-native":
        print(f"NATIVE CHECK PASSED: {check_native(*sys.argv[2:4])} episodes identical")
        return
    spec = {"--cl3": SPEC3, "--cl3r": SPEC3R, "--mech": SPECM, "--mech2": SPECM2, "--mech3": SPECM3, "--lb": SPECLB}.get(sys.argv[1], SPEC)
    own = sys.argv[1] in ("--own", "--cl3", "--cl3r", "--mech", "--mech2", "--mech3", "--lb")
    pairs = dict(arg.split("=", 1) for arg in sys.argv[1 + own:])
    native = {"NAT16"} if spec is SPECLB else {"NAT32"}
    if not set(spec[0]) <= set(pairs) <= set(spec[0]) | native:
        raise SystemExit(f"need {sorted(spec[0])} and optionally {sorted(native)}")
    arms = {a: load_arm(a, d.split(","), own) for a, d in pairs.items()}
    print(json.dumps(read(arms, own, spec), indent=1, default=str))


if __name__ == "__main__":
    main()
