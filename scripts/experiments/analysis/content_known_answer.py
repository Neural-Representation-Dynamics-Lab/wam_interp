"""Known-answer test for content_analysis.py in the sweep's npz format.

Synthetic policy: chunk = (1 - h * conflict) * (b + ac[src] * [X=A] * (a - b) + ai * [E=A] * (a - b)) + noise, with
native chunks of different instructions independent and of equal norm (so a stalled chunk scores toward ~(1-h)/2).
Truth for each effect = the analysis applied to the noise-free cells; cases also check the decision."""
import sys
import tempfile
from pathlib import Path

import numpy as np

import content_analysis as CA

SIGMAS, ENCS = (0.9, 0.5), ("A", "B", "empty")


def write(run, ac, ai, h, noise, n_scenes=40, rng=None, edits=None):
    rng = rng or np.random.default_rng(0)
    (run / "arrays").mkdir(parents=True)
    for k in range(n_scenes):
        b = rng.normal(size=(32, 7))
        natives = {tag: rng.normal(size=(32, 7)) for tag in ("p1", "p2")}
        arr = {"native_b": b, "video_seed_floor": b + 0.05 * rng.normal(size=b.shape),
               "future_hidden": 0.7 * b}
        for tag, a in natives.items():
            arr[f"{tag}/native_a"] = a
            cells = [("real", 1.0, x, e) for x in "AB" for e in ENCS]
            cells += [(src, s, x, e) for src in ac for s in SIGMAS for x in "AB" for e in ENCS]
            cells += [(f"real@{k}", s, x, "B") for k in (edits or {}) for s in SIGMAS for x in "AB"]
            for src, s, x, e in cells:
                conflict = (x, e) in (("A", "B"), ("B", "A"))
                gain = ac["real"] * edits[src[5:]] if src.startswith("real@") else ac[src]
                c = b + (gain * (x == "A") * (s < 1) + ai * (e == "A")) * (a - b)
                arr[f"{tag}/{src}/s{s:g}/content{x}/enc{e}"] = (1 - h * conflict) * c + noise * rng.normal(size=b.shape)
        np.savez(run / "arrays" / f"libero_goal-t{k % 10}-s{k // 10}__a1__content.npz",
                 **{key.replace("/", "__"): v for key, v in arr.items()})


def analyze(ac, ai, h, noise, edits=None):
    with tempfile.TemporaryDirectory() as d:
        write(Path(d), ac, ai, h, noise, edits=edits)
        res = CA.analyze(CA.load(d), 400)
    with tempfile.TemporaryDirectory() as d:
        write(Path(d), ac, ai, h, 0.0, edits=edits)
        truth = CA.analyze(CA.load(d), 10)
    return res, truth


def case(name, ac, ai, h, noise, expect):
    res, truth = analyze(ac, ai, h, noise)
    ok = True
    for r, t in zip(res["primary"], truth["primary"]):
        good = r["decision"] == expect[r["effect"]] and abs(r["est"] - t["est"]) < 0.05
        ok &= good
        print(f"  {name}: {r['effect']:16s} est {r['est']:+.3f} truth {t['est']:+.3f} "
              f"{np.round(r['ci'], 3)} -> {r['decision']} (want {expect[r['effect']]}) {'ok' if good else 'X'}")
    return ok, res


def main():
    oks = []
    ok, res = case("content 0.6, instr 0.2, hesitation 0.15", {"real": 0.6, "gen": 0.6}, 0.2, 0.15, 0.2,
                   {"content_specific": "present", "instr_specific": "present", "gen_vs_real": "absent"})
    oks.append(ok)
    print("    other-donor ceiling", res["other_donor_ceiling"])
    ok, res = case("hesitation only (0.3)", {"real": 0.0, "gen": 0.0}, 0.0, 0.3, 0.2,
                   {"content_specific": "absent", "instr_specific": "absent", "gen_vs_real": "absent"})
    raw = res["toward"]["own/real/s0.5/contentA/encB"] - res["toward"]["own/real/s0.5/contentB/encB"]
    print(f"    raw (content A - content B, enc B) = {raw:+.3f}  <- what the first version would have called content")
    oks.append(ok and raw > CA.SESOI)
    oks.append(case("gen steers less (0.6 vs 0.2)", {"real": 0.6, "gen": 0.2}, 0.0, 0.0, 0.2,
                    {"content_specific": "present", "instr_specific": "absent", "gen_vs_real": "present"})[0])
    for edits, want in (({"light_half": 1.0, "table_as_floor": 1.0}, "pass"), ({"light_half": 1.0,
                                                                                 "table_as_floor": 0.5}, "fail")):
        res, _ = analyze({"real": 0.6, "gen": 0.6}, 0.0, 0.0, 0.2, edits=edits)
        nc = res["negative_controls"]
        print(f"  T-C edits {edits}: verdict {nc['verdict']} (want {want}); "
              + ", ".join(f"{t['effect']}@{t['sigma']} {t['est']:+.3f} {t['decision']}" for t in nc["tests"]))
        oks.append(nc["verdict"] == want)
    try:
        with tempfile.TemporaryDirectory() as d:
            write(Path(d), {"real": 0.5, "gen": 0.5}, 0.0, 0.0, 0.0, n_scenes=2)
            f = next(Path(d, "arrays").glob("*.npz"))
            z = dict(np.load(f))
            z["p1__native_a"] = z["native_b"]
            np.savez(f, **z)
            CA.analyze(CA.load(d), 10)
        oks.append(False)
    except ValueError as e:
        print("  zero pole gap raises:", str(e)[:60])
        oks.append(True)
    assert CA.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    print("known-answer:", "OK" if all(oks) else "FAILED")
    sys.exit(0 if all(oks) else 1)


if __name__ == "__main__":
    main()
