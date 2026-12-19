"""First_frame drop on the OOD variants Fast-WAM solves under every seed, against ID. After the fact, 12-11.

Mannes, 12-11: OOD variants that pass arm B's S rule (solved with the future under all of seeds 42 to 46) hold up
under seed changes as ID does, so comparing their drop with ID's answers "OOD episodes just break more easily".
Picking variants on the same episodes that are then scored puts idm at 100% by construction, so the main
number holds one seed out: a unit counts on seed s if idm solves it on the other four seeds, and both conditions
are scored on s. The same rule is applied to ID. Intervals resample units, each arm on its own. Not in PROTOCOL.md.
"""

import json
from pathlib import Path

import numpy as np

import analyze_firstframe_id as base

HERE = Path(__file__).resolve().parent
LANGUAGE = "Language Instructions"


def table(arm):
    """Success per unit, seed and condition (idm, first_frame), and each unit's perturbation factor on OOD."""
    runs = {c: base.load(arm, c) for c in base.CONDITIONS}
    units = sorted({u for _, u in runs["idm"]})
    success = np.array([[[bool(runs[c][s, u]["success"]) for c in base.CONDITIONS] for s in base.SEEDS] for u in units])
    factors = [runs["idm"][base.SEEDS[0], u]["category"] for u in units] if arm == "ood" else None
    return units, success, factors


def held_out(success):
    """Per unit: seeds that count, and idm and first_frame successes on them."""
    idm = success[:, :, 0]
    counts = (idm.sum(axis=1, keepdims=True) - idm) == idm.shape[1] - 1
    return np.stack([counts.sum(axis=1), (counts & idm).sum(axis=1), (counts & success[:, :, 1]).sum(axis=1)], axis=1)


def rates(rows):
    episodes, idm, first = rows.sum(axis=-2).T
    return np.stack([idm / episodes, first / episodes, (idm - first) / idm])


def summary(rows, rng):
    index = rng.integers(0, len(rows), (base.BOOT, len(rows)))
    return rows.sum(axis=0), rates(rows), rates(rows[index])


def main():
    rng = np.random.default_rng(0)
    out = {}
    draws = {}
    for arm in ("id", "ood"):
        units, success, factors = table(arm)
        groups = {arm: np.ones(len(units), dtype=bool)}
        if arm == "ood":
            groups["ood_without_language"] = np.array([f != LANGUAGE for f in factors])
        for name, keep in groups.items():
            chosen = success[keep]
            always = chosen[:, :, 0].all(axis=1)
            totals, point, boot = summary(held_out(chosen), rng)
            draws[name] = boot[2]
            low, high = np.percentile(boot, [2.5, 97.5], axis=1)
            out[name] = {
                "units": int(keep.sum()),
                "same_seeds": {"units_idm_solves_on_all_seeds": int(always.sum()),
                               "first_frame_successes": int(chosen[always][:, :, 1].sum()),
                               "episodes": int(always.sum()) * len(base.SEEDS)},
                "one_seed_held_out": {
                    "units_with_a_counted_seed": int((held_out(chosen)[:, 0] > 0).sum()),
                    "episodes": int(totals[0]), "idm_successes": int(totals[1]),
                    "first_frame_successes": int(totals[2]),
                    **{key: {"value": float(point[i]), "ci95": [float(low[i]), float(high[i])]}
                       for i, key in enumerate(("idm_rate", "first_frame_rate", "relative_drop"))}},
            }
            if arm == "ood":
                by_factor = {}
                for factor in sorted(set(f for f, k in zip(factors, keep) if k)):
                    rows = held_out(success[np.array([f == factor for f in factors])])
                    by_factor[factor] = dict(zip(("episodes", "idm_successes", "first_frame_successes"),
                                                 map(int, rows.sum(axis=0))))
                out[name]["one_seed_held_out"]["by_factor"] = by_factor
    for name in ("ood", "ood_without_language"):
        gap = draws[name] - draws["id"]
        point = out[name]["one_seed_held_out"]["relative_drop"]["value"] - out["id"]["one_seed_held_out"]["relative_drop"]["value"]
        out[f"{name}_minus_id"] = {"relative_drop": {"value": float(point),
                                                     "ci95": [float(x) for x in np.percentile(gap, [2.5, 97.5])]}}
    (HERE / "srule_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
