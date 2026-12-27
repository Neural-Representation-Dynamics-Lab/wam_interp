"""The analysis of part 4 (the arm or the objects), by the rules of PROTOCOL_4.md. Written and tested on made-up results
before any model ran. moreresults.py calls it.

Full episodes: success under every edit against the unedited future on the same episodes. The three futures in which something
stands still, together with the unedited one, are a 2 x 2: does the arm move, and do arm and objects contradict each other?

                        no contradiction     contradiction
  the arm moves         unedited             objects_frozen
  the arm stands still  all_frozen           arm_frozen
"""
import json

import numpy as np

from .closedloop import standing
from .common import protocol
from .results import boot, holm, paired, shown

COUNTS = 0.10  # a loss counts if its interval lies above 10 points, and does not count if it lies below
EDITS = ("no_arm", "no_objects", "arm_frozen", "objects_frozen", "all_frozen")
WORDS = {"no_arm": "without the arm", "no_objects": "without the objects", "arm_frozen": "arm stands still",
         "objects_frozen": "objects stand still", "all_frozen": "still picture", "arm": "arm drifts 3 cm", "table": "table tinted",
         "unedited": "unedited"}


# --- full episodes ----------------------------------------------------------------------------------------------------------
def rows(folder, quiet=None, model="fastwam"):
    """{name: episode}. ``quiet``: count an episode as not solved where the rule of part 4 would have ended it before. That
    rule is looked at before every call of the policy."""
    first, again = (12, 16) if model == "lingbot_va" else (10, 10)
    out = {}
    for path in sorted(folder.glob("*.json")):
        row = json.loads(path.read_text())
        if "skipped" in row:
            continue
        if quiet and row["success"] and path.with_suffix(".npz").exists():
            with np.load(path.with_suffix(".npz")) as data:
                eef = np.asarray(data["eef"], float)
            row["success"] = not any(standing(eef[:i + 1], quiet) for i in range(first, len(eef) - 1, again))
        out[path.stem] = row
    return out


def loss(edited, plain, where=lambda r: True):
    """How much success an edit costs, on the same episodes."""
    names = [n for n in sorted(set(edited) & set(plain)) if where(edited[n])]
    if not names:
        return None
    e, p = ([bool(x[n]["success"]) for n in names] for x in (edited, plain))
    ci = boot(np.array(p, float) - np.array(e, float), [edited[n]["episode"]["task"] for n in names], COUNTS)
    pair = paired(e, p)
    return {**ci, "episodes": len(names), "success": float(np.mean(e)), "plain": float(np.mean(p)), "lost": pair["lost"],
            "won": pair["won"], "mcnemar_p": pair["mcnemar_p"]}


def cross(table, names, value):
    """The two effects of the 2 x 2, per episode or start: what a still arm costs, and what the contradiction costs."""
    u, o, a, s = (np.array([value(table[k][n]) for n in names]) for k in ("unedited", "objects_frozen", "arm_frozen",
                                                                         "all_frozen"))
    return (u + o - a - s) / 2, (u + s - a - o) / 2


def full(folder, model):
    base = folder / "parts" / model
    if not base.is_dir():
        return None
    quiet = protocol()["more"]["parts"]["quiet"]
    table = {p.name: rows(p) for p in sorted(base.iterdir()) if p.is_dir()}
    if "unedited" not in table:  # Fast-WAM and LingBot-VA: from part 2
        table["unedited"] = rows(folder / "success" / model / "unedited", quiet, model)
    plain, out = table["unedited"], {}
    for where, inside in (("LIBERO-10", lambda r: "variant" not in r["episode"]), ("LIBERO-Plus", lambda r: "variant" in r["episode"])):
        have = {k: row for k in (*EDITS, "arm", "table") if (row := loss(table.get(k, {}), plain, inside))}
        if have:
            out[where] = have
    four = ("unedited", "objects_frozen", "arm_frozen", "all_frozen")
    names = sorted(set.intersection(*(set(table.get(k, {})) for k in four)))
    if names:
        still, clash = cross(table, names, lambda r: float(r["success"]))
        tasks = [plain[n]["episode"]["task"] for n in names]
        out["cross"] = {"episodes": len(names), "success": {k: float(np.mean([table[k][n]["success"] for n in names])) for k in four},
                        "a still arm": boot(still, tasks, COUNTS), "the contradiction": boot(clash, tasks, COUNTS),
                        "still arm minus contradiction": boot(still - clash, tasks)}
    ended = {k: sum(bool(r.get("stood_still")) for r in v.values()) for k, v in table.items()}
    return {**out, "ended because nothing moved": {k: v for k, v in ended.items() if v}, "verdicts": verdicts(out)} if out else None


def verdicts(out):
    """The main tests of a model, corrected together: does each of these cost more, or less, than 10 points?"""
    main, normal = {}, out.get("LIBERO-10", {})
    for key, name in (("no_objects", "the objects"), ("no_arm", "the arm")):
        if key in normal:
            main[name] = normal[key]
    if "cross" in out:
        main.update({"the arm's motion": out["cross"]["a still arm"], "the contradiction": out["cross"]["the contradiction"]})
    corrected, words = holm({k: ci["p"] for k, ci in main.items()}), {}
    for key, ci in main.items():
        yes, no = ("hurts", "does not hurt") if key == "the contradiction" else ("needed", "not needed")
        words[key] = {"verdict": "inconclusive" if corrected[key] >= 0.05 else yes if ci["mean"] > COUNTS else no,
                      "holm_p": corrected[key]}
    if words.get("the arm's motion", {}).get("verdict") == "needed":
        clear = out["cross"]["still arm minus contradiction"]["low"] > 0
        words["the arm's motion"]["verdict"] += ", and it costs more than the contradiction" if clear else \
            ", but it does not clearly cost more than the contradiction"
    return words


# --- one chunk ----------------------------------------------------------------------------------------------------------------
def chunk(folder, model):
    out = {}
    for point in ("reach", "carry"):
        paths = sorted((folder / "partchunk" / model / point).glob("t*.json"))
        have = [json.loads(p.read_text()) for p in paths]
        good = [r for r in have if "skipped" not in r]
        if not good:
            continue
        tasks = [r["task"] for r in good]
        cells = good[0]["cells"]
        table = {"starts": len(good), "left out": {r["unit"]: r["skipped"] for r in have if "skipped" in r},
                 "way": {c: boot([r["way"][c] for r in good], tasks) for c in cells},
                 "less way than plain": {c: boot([r["way"]["plain"] - r["way"][c] for r in good], tasks) for c in EDITS}}
        if point == "carry":
            u, o, a, s = (np.array([r["way"][c] for r in good]) for c in ("plain", "objects_frozen", "arm_frozen", "all_frozen"))
            table["a still arm"] = boot((u + o - a - s) / 2, tasks)
            table["the contradiction"] = boot((u + s - a - o) / 2, tasks)
        out[point] = table
    return out or None


# --- text ---------------------------------------------------------------------------------------------------------------------
def points(ci):
    return f"{100 * ci['mean']:+.1f} [{100 * ci['low']:+.1f}, {100 * ci['high']:+.1f}]"


def text_of(one, two):
    lines = []
    if one:
        lines.append("3a The arm or the objects, one chunk. How much of the way shown the hand goes:")
        for point, t in one.items():
            place = "on the way to the target" if point == "reach" else "while something is carried"
            lines.append(f"     {place}, {t['starts']} starts ({len(t['left out'])} left out)")
            lines += [f"       {WORDS.get(c, {'plain': 'as it was', 'own': 'own future'}.get(c, c)):22s} {shown(ci)}"
                      for c, ci in t["way"].items()]
            if "a still arm" in t:
                lines.append(f"       a still arm costs {shown(t['a still arm'])}, the contradiction {shown(t['the contradiction'])}")
    if two:
        lines.append("3b The arm or the objects, full episodes. Loss of success against the unedited future, in points:")
        for where in ("LIBERO-10", "LIBERO-Plus"):
            for key, r in two.get(where, {}).items():
                lines.append(f"     {where:11s} {WORDS[key]:22s} {100 * r['success']:.1f}% against {100 * r['plain']:.1f}% on the same "
                             f"{r['episodes']}: {points(r)}, lost {r['lost']}, won {r['won']}")
        if "cross" in two:
            c = two["cross"]
            lines.append(f"     On the {c['episodes']} episodes with all four: " + ", ".join(
                f"{WORDS[k]} {100 * v:.1f}%" for k, v in c["success"].items()))
            lines.append(f"     A still arm costs {points(c['a still arm'])} points, the contradiction {points(c['the contradiction'])}, "
                         f"difference {points(c['still arm minus contradiction'])}")
        if two["ended because nothing moved"]:
            lines.append("     ended early because the hand stood still: " + ", ".join(
                f"{WORDS[k]} {v}" for k, v in two["ended because nothing moved"].items()))
        lines += [f"     {key:18s} {row['verdict']} (corrected p {row['holm_p']:.2g})" for key, row in two["verdicts"].items()]
    return lines
