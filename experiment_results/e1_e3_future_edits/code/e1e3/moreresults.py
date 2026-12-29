"""The analysis of parts 3 and 4, by the rules of PROTOCOL_3.md and PROTOCOL_4.md. Written and tested on made-up results before
any model ran.

    python -m e1e3.moreresults                  reads $E1E3_WORK/results, prints the tables
    python -m e1e3.moreresults --folder PATH    the same for an unpacked results zip

Intervals are 95%, from 10,000 resamples of tasks and of the starts (or scenes) inside them, as in part 2. The main tests
of a model and stage are corrected together (Holm).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import partsresults, scriptedresults
from .common import WORK, write_json
from .results import MATTERS, NAMES, Start, boot, competence, holm, paired, shown, target_effects

KINDS = ("Light Conditions", "Background Textures", "Sensor Noise", "Camera Viewpoints")
WAYS = ("both_shifted", "imagination_normal", "action_normal", "both_normal")
WORDS = {"both_shifted": "changed scene on both sides", "imagination_normal": "only the imagination sees the normal view",
         "action_normal": "only the action side sees the normal view", "both_normal": "normal view on both sides",
         "decoded": "own video decoded and encoded again", "matched": "the same, colours matched to the live view"}


# --- 1: the target, closer to the grasp ----------------------------------------------------------------------------------
def late(folder, model):
    paths = sorted((folder / "late" / model).glob("t*.json"))
    rows = [json.loads(p.read_text()) for p in paths]
    out = {r["unit"]: r["skipped"] for r in rows if "skipped" in r}
    starts = [Start(p) for p, r in zip(paths, rows) if "skipped" not in r]
    if not starts:
        return None
    tasks, effects = [s.task for s in starts], [target_effects(s) for s in starts]
    table = {k: boot([e[k] for e in effects], tasks, MATTERS) for k in effects[0]}
    early = {}
    for s, e in zip(starts, effects):  # the same start at the beginning of the episode, from part 2
        path = folder / "cells" / model / f"{s.meta['unit']}.json"
        if path.exists() and "skipped" not in json.loads(path.read_text()):
            early[s.meta["unit"]] = (e, target_effects(Start(path)), s.task)
    change = {k: boot([a[k] - b[k] for a, b, _ in early.values()], [t for *_, t in early.values()])
              for k in ("coherent", "target alone", "own future, target really moved")} if early else {}
    checks = competence(folder / "competence" / model) if (folder / "competence" / model).is_dir() else None
    return {"starts": len(starts), "left out": out, "steps": float(np.mean([s.steps for s in starts])), "target": table,
            "later minus earlier, same starts": change, "verdicts": late_verdicts(table, checks)}


def late_verdicts(table, checks):
    main = {key: table[key] for key in ("coherent", "target alone")}
    corrected, out = holm({key: ci["p"] for key, ci in main.items()}), {}
    known = (checks or {}).get("target", {}).get("passed")
    for key, ci in main.items():
        clear = corrected[key] < 0.05
        word = "inconclusive" if not clear else "sensitive" if ci["mean"] > MATTERS else \
            "not sensitive" if ci["low"] > -MATTERS else \
            "responds the opposite way" if ci["high"] < -MATTERS else "inconclusive"
        if word == "not sensitive" and table["own future, target really moved"]["low"] <= MATTERS:
            word = "inconclusive (it does not follow a real move within this window either)"
        if known is None:
            word += " (competence not known here)"
        elif not known:
            word = f"no claim, competence failed (it would be: {word})"
        out[key] = {"verdict": word, "holm_p": corrected[key]}
    return out


# --- 2: the normal view for one side --------------------------------------------------------------------------------------
def outcomes(folder):
    """{condition: {episode name: row}}"""
    out = {}
    for path in sorted(folder.glob("*/v*.json")):
        row = json.loads(path.read_text())
        if "skipped" not in row:
            out.setdefault(path.parent.name, {})[path.stem] = row
    return out


def difference(rows, one, two, kinds=KINDS):
    """Success under ``one`` minus under ``two`` on the same episodes. The seeds of a scene are averaged first: scenes are
    resampled, not seeds."""
    a, b = rows.get(one, {}), rows.get(two, {})
    names = [n for n in sorted(set(a) & set(b)) if a[n]["episode"]["category"] in kinds]
    if not names:
        return None
    by = {}
    for n in names:
        by.setdefault(a[n]["episode"]["variant"], []).append((float(a[n]["success"]) - float(b[n]["success"]),
                                                             a[n]["episode"]["task"]))
    ci = boot([np.mean([d for d, _ in v]) for v in by.values()], [v[0][1] for v in by.values()])
    pair = paired([a[n]["success"] for n in names], [b[n]["success"] for n in names])
    return {**ci, "episodes": len(names), "lost": pair["lost"], "won": pair["won"], "mcnemar_p": pair["mcnemar_p"]}


def views(folder, model):
    rows = outcomes(folder / "views" / model)
    if not all(way in rows for way in WAYS):
        return None
    complete = set.intersection(*(set(rows[way]) for way in WAYS))  # an early stop leaves some episodes half done
    four = {way: {n: r for n, r in rows[way].items() if n in complete} for way in WAYS}
    out = {"episodes": len(complete), "kinds": {}}
    for name, kinds in (("all four kinds", KINDS), *((k, (k,)) for k in KINDS)):
        have = [n for n in complete if four["both_shifted"][n]["episode"]["category"] in kinds]
        if not have:
            continue
        table = {"episodes": len(have),
                 "success": {way: float(np.mean([four[way][n]["success"] for n in have])) for way in WAYS},
                 "loss": difference(four, "both_normal", "both_shifted", kinds),
                 "imagination": difference(four, "imagination_normal", "both_shifted", kinds),
                 "action side": difference(four, "action_normal", "both_shifted", kinds),
                 "imagination minus action side": difference(four, "imagination_normal", "action_normal", kinds)}
        table["reading"] = reading(table)
        out["kinds"][name] = table
    light = ("Light Conditions",)
    extra = {f"{a} minus {b}": d for a, b in (("decoded", "both_shifted"), ("matched", "both_shifted"),
                                             ("matched", "decoded")) if (d := difference(rows, a, b, light))}
    if extra:
        name = {k: rows[k] for k in ("decoded", "matched") if k in rows}
        out["repairs"] = {"success": {k: float(np.mean([r["success"] for r in v.values()])) for k, v in name.items()},
                          **extra}
        drift = [r["future"]["brighter_by"] for r in rows.get("decoded", {}).values() if "brighter_by" in (r.get("future") or {})]
        if drift:
            out["repairs"]["imagined frames brighter by"] = float(np.mean(drift))
    return out


def reading(table):
    """Which side the changed look fails, by the protocol's table. The two main tests are corrected together."""
    loss, one, two, gap = (table[k] for k in ("loss", "imagination", "action side", "imagination minus action side"))
    if loss["low"] <= 0:
        return "no clear loss to explain"
    p = holm({"imagination": one["p"], "action side": two["p"]})
    helps = {k: p[k] < 0.05 and table[k]["mean"] > 0 for k in p}
    if helps["imagination"] and helps["action side"]:
        return "both sides fail" if gap["low"] <= 0 <= gap["high"] else \
            f"both sides fail, more so the {'imagination' if gap['mean'] > 0 else 'action side'}"
    if helps["imagination"] or helps["action side"]:
        side = "imagination" if helps["imagination"] else "action side"
        clear = gap["low"] > 0 if side == "imagination" else gap["high"] < 0
        return f"the {side} fails" if clear else f"the {side} fails, the other side is not clear"
    return "one normal view does not help, it takes both"


# --- text -------------------------------------------------------------------------------------------------------------------
def points(ci):
    return "too little data" if ci is None else f"{100 * ci['mean']:+.1f} [{100 * ci['low']:+.1f}, {100 * ci['high']:+.1f}]"


def text_of(model, out):
    lines = [f"=== {NAMES[model]}"]
    one, two = out["late"], out["views"]
    if one:
        lines.append(f"1  Target position, closer to the grasp: {one['starts']} starts, read off after {one['steps']:.0f} steps on "
                     f"average. Share of the shift that is shown:")
        lines += [f"     {key:32s} {shown(ci)}" for key, ci in one["target"].items()]
        if one["later minus earlier, same starts"]:
            lines.append("   Later start minus the beginning of the episode, same starts:")
            lines += [f"     {key:32s} {shown(ci)}" for key, ci in one["later minus earlier, same starts"].items()]
        if one["left out"]:
            reasons = {}
            for name, why in one["left out"].items():
                reasons.setdefault(why.split(" already")[0].split(" ends")[0], []).append(name)
            lines.append(f"     left out: " + "; ".join(f"{len(v)} ({k})" for k, v in reasons.items()))
        lines += [f"     {key:12s} {row['verdict']} (corrected p {row['holm_p']:.2g})" for key, row in one["verdicts"].items()]
    if two:
        lines.append(f"2  Normal view for one side, {two['episodes']} episodes under every condition. Solved, in %:")
        lines.append(f"     {'':20s} {'changed':>8s} {'imag.':>7s} {'action':>7s} {'both':>7s}   gain in points: normal view for the "
                     f"imagination, for the action side, for both")
        for kind, t in two["kinds"].items():
            s = t["success"]
            lines.append(f"     {kind:20s} " + " ".join(f"{100 * s[w]:{7 if i else 8}.1f}" for i, w in enumerate(WAYS))
                         + f"   {points(t['imagination'])}, {points(t['action side'])}, {points(t['loss'])}: {t['reading']}")
        if "repairs" in two:
            r = two["repairs"]
            lines.append("   Light, own video repaired: " + ", ".join(f"{WORDS[k]} {100 * v:.1f}%" for k, v in r["success"].items()))
            lines += [f"     {key:28s} {points(ci)} points, lost {ci['lost']}, won {ci['won']}" for key, ci in r.items()
                      if isinstance(ci, dict) and "low" in ci]
            if "imagined frames brighter by" in r:
                lines.append(f"     imagined frames brighter than the live one by {100 * r['imagined frames brighter by']:+.1f}%")
    lines += partsresults.text_of(out.get("partchunk"), out.get("parts"))
    lines += scriptedresults.text_of(out.get("scripted"))
    lines += [f"could not be read: {error}" for error in out["errors"]]
    return lines


def read(folder, strict=False):
    """{model: tables} of a results folder. A stage that cannot be read is named and does not hide the others."""
    out = {}
    for model in NAMES:
        found, errors = dict.fromkeys(("late", "views", "partchunk", "parts", "scripted")), []
        for stage, call in (("late", late), ("views", views), ("partchunk", partsresults.chunk), ("parts", partsresults.full),
                            ("scripted", scriptedresults.scripted)):
            if (folder / stage / model).is_dir() or (stage == "scripted" and (folder / "rest" / model).is_dir()):
                try:
                    found[stage] = call(folder, model)
                except Exception as error:
                    if strict:
                        raise
                    errors.append(f"{stage}: {type(error).__name__}: {error}")
        if any(found.values()) or errors:
            out[model] = {**found, "errors": errors}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=WORK)
    folder = parser.parse_args().folder / "results"
    out = read(folder)
    write_json(folder / "more_summary.json", out)
    print("\n".join(line for model, rows in out.items() for line in text_of(model, rows)) or "no results yet")


if __name__ == "__main__":
    main()
