"""BRIGHT1 confirmatory read (corr2.md BRIGHT1, pre-registered 2026-12-07 ~05:55 before any confirmatory episode was
read): does Fast-WAM IDM imagine dark (Light Conditions) scenes brighter than they are, more than other OOD scenes?

Per episode b = mean over chunks of mean intensity(imagined frame) / mean intensity(executed frame) at the last saved
imagined frame of the chunk (offset 8); same for offset 4 and for the VAE round trip (rt, the null). Primary: light minus
other-factor mean of per-variant b (seeds averaged), cluster bootstrap over variants within each group (10,000,
seed 0) and a Welch t-interval on the variant means; the verdict uses the wider of the two.

  python bright_conf.py EP_DIR...        python bright_conf.py --test
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

SESOI = 0.03
LIGHT = "Light Conditions"


def ratio(e, src, f):
    from corr2.load import frames
    a = frames(e.jpg[src][:, f], e.cam).reshape(len(e.t0), -1).mean(1)  # [C]
    r = frames(e.jpg["real"][:, f], e.cam).reshape(len(e.t0), -1).mean(1)  # [C]
    return float(np.mean(a / r))


def diff_ci(light, other, rng):
    """light, other: {variant: [b per seed]} -> light mean - other mean of per-variant means, percentile 95% CI."""
    L = np.array([np.mean(v) for v in light.values()])  # [n_light]
    O = np.array([np.mean(v) for v in other.values()])  # [n_other]
    draws = np.array([rng.choice(L, len(L)).mean() - rng.choice(O, len(O)).mean() for _ in range(10000)])
    sl, so = L.var(ddof=1) / len(L), O.var(ddof=1) / len(O)
    df = (sl + so) ** 2 / (sl ** 2 / (len(L) - 1) + so ** 2 / (len(O) - 1))  # Welch
    h = stats.t.ppf(.975, df) * np.sqrt(sl + so)
    m = float(L.mean() - O.mean())
    return {"value": m, "ci": np.percentile(draws, [2.5, 97.5]).tolist(), "ci_welch": [m - h, m + h],
            "n_light_variants": len(L), "n_other_variants": len(O)}


def verdict(d):
    """Both intervals must agree; the wider bounds decide."""
    lo, hi = min(d["ci"][0], d["ci_welch"][0]), max(d["ci"][1], d["ci_welch"][1])
    if lo > SESOI:
        return "present"
    if -SESOI < lo and hi < SESOI:
        return "absent"
    return "inconclusive"


def main(dirs):
    from corr2.load import episode
    rows = []
    for d in dirs:
        for p in sorted(Path(d).glob("*.npz")):
            e = episode(p)
            F = e.jpg["imag"].shape[1]
            rows.append({"stem": e.stem, "variant": e.cluster, "factor": e.factor, "seed": e.meta["seed"],
                         "b": ratio(e, "imag", F - 1), "b_mid": ratio(e, "imag", F // 2), "rt": ratio(e, "rt", F - 1)})
    group = lambda light: {r["variant"]: [] for r in rows if (r["factor"] == LIGHT) == light}
    out = {}
    for key in ("b", "b_mid", "rt"):
        L, O = group(True), group(False)
        for r in rows:
            (L if r["factor"] == LIGHT else O)[r["variant"]].append(r[key])
        out[key] = diff_ci(L, O, np.random.default_rng(0))
    out["verdict_primary"] = verdict(out["b"])
    light = [r for r in rows if r["factor"] == LIGHT]
    out["light_b_minus_b_mid"] = float(np.mean([r["b"] - r["b_mid"] for r in light]))
    out["rt_max_abs_dev"] = float(max(abs(r["rt"] - 1) for r in rows))
    out["n_episodes"] = {"light": len(light), "other": len(rows) - len(light)}
    out["rows"] = rows
    print(json.dumps(out, indent=1))


def test():
    rng = np.random.default_rng(1)
    mk = lambda mu, n: {f"v{i}": list(rng.normal(mu, 0.01, 2)) for i in range(n)}
    same = diff_ci(mk(1.0, 10), mk(1.0, 40), np.random.default_rng(0))
    big = diff_ci(mk(1.10, 10), mk(1.0, 40), np.random.default_rng(0))
    small = diff_ci(mk(1.01, 10), mk(1.0, 40), np.random.default_rng(0))
    assert verdict(same) == "absent", same
    assert verdict(big) == "present", big
    assert verdict(small) == "absent", small
    print("known answers pass:", round(same["value"], 4), round(big["value"], 4), round(small["value"], 4))


if __name__ == "__main__":
    test() if sys.argv[1] == "--test" else main(sys.argv[1:])
