"""Reproduce motion uncertainty using paired group averages. NumPy only.

The input order matters. Each consecutive group of three consists of the
three starts in one task. Preserve this order across methods and repeats.
"""

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
N_RESAMPLES = 10000


def weights():
    rng = np.random.default_rng(15062026)
    blocks = [rng.multinomial(3, [1 / 3] * 3, size=N_RESAMPLES) for _ in range(10)]
    return np.stack(blocks, axis=1).reshape(N_RESAMPLES, 30) / 30


def summary(values, draws):
    z = np.asarray(values, dtype=float)
    if z.shape not in ((30,), (10,)) or not np.isfinite(z).all():
        raise ValueError("Expected one or three means per task")
    by_task = z.reshape(10, -1).mean(axis=1)
    omissions = (by_task.sum() - by_task) / 9
    result = {"mean": float(z.mean()), "drop_task": [float(omissions.min()), float(omissions.max())]}
    if len(z) == 30:
        result["ci95"] = np.quantile(draws @ z, [0.025, 0.975]).tolist()
    return result


def equal(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-10)


def examine(d, draws):
    checks = 0
    totals = d["total"]
    for key, block in d["pooled_means"].items():
        if key == "paired":
            ref = {
                k: dict(mean=v["shift_minus_ordinary"], ci95=v["ci95"]) for k, v in d["paired"].items()
            }
        else:
            if key == "full":
                x = totals["weighted"]
            elif key in totals["pathways"]:
                x = totals["pathways"][key]
            elif key == "commands":
                x = totals["motion_given_commands"]
            else:
                (x,) = [r for r in totals["thresholds"] if key == f"limit_{r['limit_px']}"]
            ref = {
                k: {
                    field: x[field][k] for field in ("mean", "ci95", "drop_task") if k in x.get(field, {})
                }
                for k in x["mean"]
            }
        if ref.keys() != block["mean"].keys():
            raise ValueError(f"Incomplete measurements in {key}")
        for k, values in block["mean"].items():
            est = summary(values, draws)
            for field, expected in ref[k].items():
                equal(est[field], expected)
                checks += 1
    return checks


def contrasts(panels, draws):
    def column(name, block, field):
        return np.array(panels[name]["pooled_means"][block]["mean"][field])

    result = {}
    for name in panels:
        orig = panels[name]["pooled_means"]
        if "limit_2" in orig:
            for k in ("track_gain", "local_gain"):
                x = column(name, "limit_2", k) - column(name, "full", k)
                result[name + "/" + k + "_filter_change"] = summary(x, draws)
        if "commands" in orig:
            x = column(name, "commands", "plan0_gain_local") - column(
                name, "commands", "plan8_gain_local"
            )
            result[name + "/decline_0_to_8"] = summary(x, draws)
        if name == "third":
            for key in ("track_gain", "local_gain", "vs_fit", "track_gap"):
                x = column("third", "full", key) - column("primary", "full", key)
                result["third_minus_primary/" + key] = summary(x, draws)
    return result


def run(directory):
    draws = weights()
    panels = {}
    for name in ("primary", "third", "fresh"):
        result = json.loads((directory / (name + "-motion.json")).read_bytes())
        count = examine(result, draws)
        print(f"{name}  {count} pooled estimates and bounds reproduced")
        panels[name] = result
    extra = contrasts(panels, draws)
    recorded = json.loads((directory / "paired_changes.json").read_bytes())
    if extra.keys() != recorded.keys():
        raise ValueError("Missing or extra contrasts")
    for k, record in extra.items():
        if record.keys() != recorded[k].keys():
            raise ValueError(k)
        for field, x in record.items():
            equal(x, recorded[k][field])
        a, b = record.get("ci95", record["drop_task"])
        note = "95% interval" if "ci95" in record else "task omission range"
        print(f"{k}  {record['mean']:+.4f}  {note} [{a:+.4f}, {b:+.4f}]")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--numbers", type=Path, default=ROOT / "numbers")
    run(p.parse_args().numbers)
