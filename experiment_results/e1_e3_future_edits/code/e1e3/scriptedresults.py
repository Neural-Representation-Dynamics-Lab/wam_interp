"""The analysis of parts 5 and 6, by the rules of PROTOCOL_5.md and PROTOCOL_6.md. Written and tested on made-up results before
any model ran."""
import json

import numpy as np

from .results import boot, holm

KINDS = ("Light Conditions", "Camera Viewpoints", "Background Textures", "Sensor Noise")
ALL = "all four kinds"
FAMILIES = (KINDS[:2], KINDS[2:])  # Fast-WAM and OpenWAM: the main tests of part 5, and those of part 6
WAYS = ("changed", "video_normal", "live_normal", "normal")
OWN = dict(zip(WAYS, ("both_shifted", "imagination_normal", "action_normal", "both_normal")))  # run 2: the policy's own video
MATTERS = 0.10
MISMATCH, LOOK = "mismatch", "changed look on both, against normal on both"
RIGHT = "right motion instead of its own, changed look on both"


def outcomes(*folders):
    out = {}
    for path in [p for folder in folders for p in sorted(folder.glob("*/v*.json"))]:
        row = json.loads(path.read_text())
        if "skipped" not in row:
            out.setdefault(path.parent.name, {})[path.stem] = row
    return out


def scenes(values):
    """[(episode, value)] -> the mean value of every scene, and the scenes' tasks."""
    by = {}
    for episode, value in values:
        by.setdefault((episode["variant"], episode["task"]), []).append(value)
    return [float(np.mean(v)) for v in by.values()], [task for _, task in by]


def table(rows, names, kind):
    """Success per condition, and what the mismatch and the changed look cost, for the episodes that ran under all four.
    The seeds of a scene are averaged first: scenes are resampled, not seeds."""
    use = [n for n in sorted(set.intersection(*(set(rows.get(w, {})) for w in names)))
           if kind in (ALL, rows[names[0]][n]["episode"]["category"])]
    if not use:
        return None
    s = {n: [float(rows[w][n]["success"]) for w in names] for n in use}  # changed, video normal, live normal, normal
    effects = {
        MISMATCH: lambda c, v, l, n: (v + l - c - n) / 2,  # look of video and live view differ, minus they agree
        "only the video normal, against both changed": lambda c, v, l, n: v - c,
        "only the video changed, against both normal": lambda c, v, l, n: l - n,
        LOOK: lambda c, v, l, n: c - n}
    episode = lambda n: rows[names[0]][n]["episode"]
    out = {"episodes": len(use), "scenes": len({episode(n)["variant"] for n in use}),
           "success": {w: float(np.mean([s[n][i] for n in use])) for i, w in enumerate(WAYS)}}
    for key, call in effects.items():
        out[key] = boot(*scenes([(episode(n), call(*s[n])) for n in use]))
    return out


def rescue(rows, own, kind):
    """What the right motion gains over the policy's own video (run 2) on the same episodes, the look being changed on both sides."""
    ours, theirs = rows.get("changed", {}), own.get("both_shifted", {})
    use = [n for n in sorted(set(ours) & set(theirs)) if kind in (ALL, ours[n]["episode"]["category"])]
    return boot(*scenes([(ours[n]["episode"], float(ours[n]["success"]) - float(theirs[n]["success"])) for n in use])) if use else None


def verdict(ci, p):
    """Is the loss clear, small, or neither?"""
    if p < 0.05 and ci["mean"] < 0:
        return "costs success"
    if p < 0.05:
        return "raises success"
    return "costs less than 10 points" if ci["low"] > -MATTERS else "not settled"


def scripted(folder, model):
    rows, own = outcomes(folder / "scripted" / model, folder / "rest" / model), outcomes(folder / "views" / model)
    if not all(w in rows for w in WAYS):
        return None
    out = {"kinds": {}}
    for kind in (*KINDS, ALL):
        if kind == ALL and len(out["kinds"]) < len(KINDS):
            continue
        got = table(rows, WAYS, kind)
        if got:
            sizes = [r["future"]["latent_change"] for r in rows["changed"].values() if kind in (ALL, r["episode"]["category"])]
            out["kinds"][kind] = {**got, "video difference": float(np.mean(sizes)),
                                  "own video": table(own, tuple(OWN.values()), kind) if all(w in own for w in OWN.values()) else None,
                                  RIGHT: rescue(rows, own, kind)}
    # The main tests of a model, corrected together. LingBot-VA: over all four kinds, because its loss in run 2 was clear there, and of the single
    # kinds only on camera.
    families = [[(ALL, MISMATCH), (ALL, LOOK), (ALL, RIGHT)]] if model == "lingbot_va" else [
        [(kind, key) for kind in family for key in (MISMATCH, LOOK)] for family in FAMILIES]
    for family in families:
        main = {(kind, key): out["kinds"][kind][key] for kind, key in family if out["kinds"].get(kind, {}).get(key)}
        corrected = holm({k: ci["p"] for k, ci in main.items()})
        for (kind, key), ci in main.items():
            out["kinds"][kind].setdefault("verdicts", {})[key] = {"verdict": verdict(ci, corrected[kind, key]), "holm_p": corrected[kind, key]}
    return out if out["kinds"] else None


def points(ci):
    return f"{100 * ci['mean']:+.1f} [{100 * ci['low']:+.1f}, {100 * ci['high']:+.1f}]"


def text_of(out):
    if not out:
        return []
    lines = ["4  Same motion, with and without the change of look. Solved, in %:",
             f"     {'':34s} {'both':>8s} {'only the':>9s} {'only the':>10s} {'both':>7s}",
             f"     {'':34s} {'changed':>8s} {'video n.':>9s} {'live v. n.':>10s} {'normal':>7s}"]
    for kind, t in out["kinds"].items():
        for name, x in ((f"{kind}, scripted motion", t), ("   run 2, its own video", t["own video"])):
            if x:
                lines.append(f"     {name:34s} " + " ".join(f"{100 * x['success'][w]:{n}.1f}" for w, n in zip(WAYS, (8, 9, 10, 7)))
                             + f"   {x['episodes']} episodes of {x['scenes']} scenes")
    for kind, t in out["kinds"].items():
        lines.append(f"   {kind}, in points:")
        for key, ci in t.items():
            if isinstance(ci, dict) and "low" in ci:
                word = t.get("verdicts", {}).get(key)
                lines.append(f"     {key:54s} {points(ci)}" + (f": {word['verdict']} (corrected p {word['holm_p']:.2g})" if word else ""))
        if t["own video"]:
            lines.append(f"     {'mismatch in run 2, its own video':54s} {points(t['own video'][MISMATCH])}")
    return lines
