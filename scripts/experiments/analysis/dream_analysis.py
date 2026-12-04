"""DREAM0 (pre-registered 2026-12-02, before the run): can the policy plan from its own imagined frame instead of its
camera? Stage 0 of novelty #8 ("eyes closed"), open loop.

    python dream_analysis.py <out json> <n_boot> <unused> <sweep out dir>
    python dream_analysis.py selftest

Per scene (LIBERO-Goal task x init), the native capture-seed chunk is executed for k = 8 / 16 / 32 steps. At that real
state (real proprio throughout), the chunk is replanned (action seeds 1, 2) with the present image replaced by:
  base        the real image (reference)
  recon       the real video through the VAE, frame k / 4   (the fresh image, VAE-matched)
  frozen_vae  the t = 0 image through the VAE               (the stale image, VAE-matched)
  dream       the model's own decoded imagined frame k / 4 from t = 0, capture seed (the noise of the executed chunk)
  other       the same from another video seed (a plausible but unmatched imagination)
  frozen      the raw t = 0 image; dream@agent / dream@wrist: the dream in one camera, the real image in the other
d(X) = mean over the 32 steps of |xyz_X - xyz_base| (decoded commands, command units), per unit.

PRIMARY (k = 16): q = sum (d_frozen_vae - d_dream) / sum (d_frozen_vae - d_recon): the share of the fresh image's
benefit over the stale one that the dream recovers (every image VAE-decoded, so blur cancels). 95% CI from a bootstrap
over TASKS (all scenes and seeds of a resampled task together; the 10 tasks share one layout).
  EYES      lower CI > 0.75     (it plans from its own imagination about as well as from its camera)
  USEFUL    lower CI > 0.25     (and not EYES)
  USELESS   CI inside [-0.25, 0.25]
  HARMFUL   upper CI < -0.25    (its own imagination is worse than a stale image)
  else INCONCLUSIVE
GATE (else no call): every unit's checks pass (present_image_roundtrip, present_matches_base,
dream_obs_matches_capture); >= 30 scenes reach k = 16; the fresh image matters: mean (d_frozen_vae - d_recon) has
lower CI > 0 and estimate >= 0.5 x the seed floor (mean step L2 between the base chunks of seeds 1 and 2).
SECONDARY (pre-listed): specificity, s = q(dream) - q(other): MATCHED if lower CI > 0.1, GENERIC if CI inside
+-0.1, else unresolved.
DESCRIPTIVE: q for dream@agent / dream@wrist / other / raw frozen (vs d_recon); k = 8 and 32; raw d per condition and
the seed floor per k; mean pixel difference to the real image per condition.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

CONDS = ("frozen", "frozen_vae", "dream", "other", "recon", "dream@agent", "dream@wrist")
CHECKS = ("present_image_roundtrip", "present_matches_base", "dream_obs_matches_capture")
EYES, USE, BAND, SPEC, MIN_SCENES, POWER = 0.75, 0.25, 0.25, 0.1, 30, 0.5


def load(run):
    """[{scene, task, k, seed, d: {cond: float}, pix: {cond: float}, base: [32, 3]}]."""
    units = []
    for f in sorted(Path(run, "arrays").glob("*__dream.npz")):
        m = re.fullmatch(r"(.+-t(\d+)-s\d+)__k(\d+)__a(\d+)__dream\.npz", f.name)
        with np.load(f) as z:
            base = z["base"][:, :3]
            units.append({"scene": m.group(1), "task": int(m.group(2)), "k": int(m.group(3)), "seed": int(m.group(4)),
                          "d": {c: float(np.linalg.norm(z[f"dream__{c}"][:, :3] - base, axis=1).mean()) for c in CONDS},
                          "pix": {c: float(z[f"pixdiff__{c}"]) for c in CONDS}, "base": base})
    if not units:
        raise SystemExit(f"no dream arrays under {run}")
    return units


def seed_floor(units):
    """Per scene: mean step L2 between the base chunks of two seeds, at each k."""
    by = {}
    for u in units:
        by.setdefault((u["scene"], u["k"]), []).append(u["base"])
    return {key: float(np.linalg.norm(b[0] - b[1], axis=1).mean()) for key, b in by.items() if len(b) == 2}


def q(us, cond, stale="frozen_vae"):
    den = sum(u["d"][stale] - u["d"]["recon"] for u in us)
    if den == 0:
        raise ZeroDivisionError("no image effect")
    return sum(u["d"][stale] - u["d"][cond] for u in us) / den


def boot(units, stat, nb, seed=0):
    tasks = sorted({u["task"] for u in units})
    by = {t: [u for u in units if u["task"] == t] for t in tasks}
    rng = np.random.default_rng(seed)
    reps = [stat([u for t in rng.choice(tasks, len(tasks)) for u in by[t]]) for _ in range(nb)]
    return {"est": float(stat(units)), "ci95": np.quantile(reps, [0.025, 0.975]).tolist()}


def analyze(units, floor, checks_ok, nb):
    out = {}
    for k in sorted({u["k"] for u in units}):
        us = [u for u in units if u["k"] == k]
        fl = [v for (s, kk), v in floor.items() if kk == k]
        gap = boot(us, lambda x: float(np.mean([u["d"]["frozen_vae"] - u["d"]["recon"] for u in x])), nb)
        r = {"units": len(us), "scenes": len({u["scene"] for u in us}), "seed_floor": float(np.mean(fl)),
             "gap_frozen_vae_minus_recon": gap,
             "d": {c: float(np.mean([u["d"][c] for u in us])) for c in CONDS},
             "pixdiff": {c: float(np.mean([u["pix"][c] for u in us])) for c in CONDS},
             "q": {c: boot(us, lambda x, c=c: q(x, c), nb) for c in ("dream", "other", "dream@agent", "dream@wrist")},
             "q_raw_frozen_ref": boot(us, lambda x: q(x, "dream", "frozen"), nb),
             "specificity": boot(us, lambda x: q(x, "dream") - q(x, "other"), nb)}
        r["gate"] = bool(checks_ok and r["scenes"] >= MIN_SCENES and gap["ci95"][0] > 0
                         and gap["est"] >= POWER * r["seed_floor"])
        lo, hi = r["q"]["dream"]["ci95"]
        r["call"] = ("no call (gate failed)" if not r["gate"] else "EYES" if lo > EYES else "USEFUL" if lo > USE else
                     "USELESS" if -BAND <= lo and hi <= BAND else "HARMFUL" if hi < -BAND else "INCONCLUSIVE")
        slo, shi = r["specificity"]["ci95"]
        r["specificity_call"] = "MATCHED" if slo > SPEC else "GENERIC" if -SPEC <= slo and shi <= SPEC else "unresolved"
        out[f"k{k}"] = r
    return out


def selftest():
    def d(x):
        return float(np.linalg.norm(x, axis=1).mean())

    def fake(lam, mu, effect=1.0, seed=0):
        """Chunk offsets from base: the stale image pushes by F (|F_t| ~ 0.9 effect), the dream by lam F, another
        seed's dream by mu F; recon is base plus noise. Seed floor 1.0, so the gate needs a gap >= 0.5."""
        rng = np.random.default_rng(seed)
        units = []
        for t in range(10):
            for s in range(4):
                F = effect * rng.normal(0, 1, (32, 3)) / np.sqrt(3)
                for a in (1, 2):
                    base = rng.normal(0, 1, (32, 3))
                    n = lambda: rng.normal(0, 0.03, (32, 3))  # noqa: E731
                    off = {"frozen": 1.05 * F + n(), "frozen_vae": F + n(), "recon": n(), "dream": lam * F + n(),
                           "other": mu * F + n(), "dream@agent": 0.5 * (1 + lam) * F + n(), "dream@wrist": F + n()}
                    units.append({"scene": f"g-t{t}-s{s}", "task": t, "k": 16, "seed": a, "base": base,
                                  "d": {c: d(v) for c, v in off.items()}, "pix": {c: 1.0 for c in CONDS}})
        floor = {(f"g-t{t}-s{s}", 16): 1.0 for t in range(10) for s in range(4)}
        return units, floor

    cases = {(0.0, 1.0): ("EYES", "MATCHED"), (0.5, 0.5): ("USEFUL", "GENERIC"), (1.0, 1.0): ("USELESS", "GENERIC"),
             (1.6, 1.0): ("HARMFUL", "unresolved")}
    for (lam, mu), (want, spec) in cases.items():
        r = analyze(*fake(lam, mu), True, 300)["k16"]
        assert (r["call"], r["specificity_call"]) == (want, spec), (lam, mu, r["call"], r["specificity_call"],
                                                                   r["q"]["dream"], r["specificity"])
    r = analyze(*fake(0.0, 1.0, effect=0.4), True, 300)["k16"]         # fresh image worth < half a seed change
    assert r["call"] == "no call (gate failed)", r["gap_frozen_vae_minus_recon"]
    assert analyze(*fake(0.0, 1.0), False, 300)["k16"]["call"] == "no call (gate failed)"
    print("selftest ok", flush=True)


def main():
    if sys.argv[1] == "selftest":
        return selftest()
    selftest()
    out, nb, run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
    units = load(run)
    checks = json.loads(Path(run, "checks.json").read_text())
    dream = {u: c for u, c in checks.items() if u.endswith("/dream")}
    failed = sorted(f"{u}:{k}" for u, c in dream.items() for k in CHECKS if c.get(k) is not True)
    R = {"checks": {"units": len(dream), "failed": failed},
         **analyze(units, seed_floor(units), bool(dream) and not failed, nb)}
    R["call"] = R["k16"]["call"]
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps({"call": R["call"], "specificity": R["k16"]["specificity_call"],
                      "q_dream": R["k16"]["q"]["dream"], "gap": R["k16"]["gap_frozen_vae_minus_recon"],
                      "seed_floor": R["k16"]["seed_floor"], "failed_checks": len(failed)}, indent=1))


if __name__ == "__main__":
    main()
