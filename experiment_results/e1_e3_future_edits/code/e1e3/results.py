"""The analysis: reads what the stages wrote and applies the rules of PROTOCOL.md. Written and tested before any model
ran, so nothing in it depends on the results.

    python -m e1e3.results                  reads $E1E3_WORK/results, prints the tables, writes results/summary.json
    python -m e1e3.results --folder PATH    the same for an unpacked e1e3_results.zip (PATH holds the results folder)

Every interval is 95%, from 10,000 resamples of tasks and of the starts inside them. The main tests of a model are
corrected together (Holm): each asks whether its interval lies on one side of its bound, 0.10 for a property that should
matter and 0.05 for one that should not. "Not sensitive" also needs an interval above -0.10.
"""
import argparse
import json
from math import comb
from pathlib import Path

import numpy as np

from .common import WORK, write_json

NAMES = {"fastwam": "Fast-WAM", "lingbot_va": "LingBot-VA", "openwam": "OpenWAM"}
UNIMPORTANT = ("distractor", "table", "wall", "light")
MATTERS, NOISE = 0.10, 0.05  # bounds of the signed response and of the total response
MAY_COST = 0.10  # competence: success may be at most 10 points below plain
AT_THE_MUG, AT_THE_TARGET = 0.08, 0.12  # metres: the hand counts as being at the mug, at the target
SAME_SIDE = 60.0  # degrees


# --- statistics --------------------------------------------------------------------------------------------------------
def boot(values, tasks, bound=0.0, draws=10_000, seed=0):
    """Mean over starts, its interval, and the two-sided p that the mean lies on the other side of ``bound``."""
    values, tasks = np.asarray(values, float), np.asarray(tasks)
    known = np.isfinite(values)
    values, tasks = values[known], tasks[known]
    if not len(values):
        return None
    groups = [values[tasks == t] for t in np.unique(tasks)]
    rng = np.random.default_rng(seed)
    pick = rng.integers(len(groups), size=(draws, len(groups)))
    sums, sizes = np.zeros(pick.shape), np.zeros(pick.shape)
    for i, x in enumerate(groups):
        here = pick == i
        sums[here] = x[rng.integers(len(x), size=(int(here.sum()), len(x)))].sum(1)
        sizes[here] = len(x)
    means = sums.sum(1) / sizes.sum(1)
    low, high = np.percentile(means, [2.5, 97.5])
    p = 2 * min((means <= bound).mean(), (means >= bound).mean()) + 1 / draws
    return {"mean": float(values.mean()), "low": float(low), "high": float(high), "n": len(values),
            "tasks": len(groups), "p": float(min(1.0, p))}


def holm(tests):
    """{name: p} -> {name: p corrected for all of them}."""
    out, worst = {}, 0.0
    for i, (name, p) in enumerate(sorted(tests.items(), key=lambda item: item[1])):
        worst = max(worst, min(1.0, (len(tests) - i) * p))
        out[name] = worst
    return out


def paired(edited, plain):
    """Outcomes of the same episodes: how many were lost and won, and McNemar's exact p."""
    lost, won = sum(p and not e for e, p in zip(edited, plain)), sum(e and not p for e, p in zip(edited, plain))
    n = lost + won
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(lost, won) + 1)) / 2 ** n) if n else 1.0
    return {"lost": lost, "won": won, "mcnemar_p": p}


def turn(degrees):
    """An angle between -180 and 180."""
    return (degrees + 180) % 360 - 180


# --- B-D: one-chunk tests ---------------------------------------------------------------------------------------------
class Start:
    def __init__(self, path):
        with np.load(path.with_suffix(".npz")) as data:
            self.fill(json.loads(path.read_text()), {key: data[key] for key in data.files})

    def fill(self, meta, arrays):
        self.meta, self.side = meta, np.asarray(arrays["side"], float)
        self.a = {key: np.asarray(value, float) for key, value in arrays.items() if key.endswith("/eef")}
        self.steps, self.seeds, self.task = self.meta["steps"], self.meta["seeds"], self.meta["task"]
        reach = self.script("T0A0")
        self.length = float(np.linalg.norm(reach[-1] - reach[0]))
        self.shown = float((self.script("T1A1")[-1] - reach[-1])[:2] @ self.side)  # how far the shown arm ends sideways

    def script(self, name):
        return self.a[f"script/{name}/eef"][:self.steps + 1]

    def path(self, cell, seed):
        """The executed path from where it starts."""
        x = self.a[f"{seed}/{cell}/eef"][:self.steps + 1]
        return x - x[0]

    def has(self, cell):
        return f"{self.seeds[0]}/{cell}/eef" in self.a

    def end(self, cell):
        """Where the arm ends, sideways."""
        return float(np.mean([self.path(cell, s)[-1][:2] @ self.side for s in self.seeds]))

    def apart(self, one, two):
        """Mean 3D distance between two executed paths, seed by seed, as a share of the scripted reach."""
        return float(np.mean([np.linalg.norm(self.path(one, s) - self.path(two, s), axis=1)[1:].mean()
                              for s in self.seeds])) / self.length

    def size(self, future):
        return self.meta["latent_change"].get(future, {}).get("all", 0.0)


def target_effects(s):
    """The comparisons of the target position test, as a share of the shift that is shown."""
    e = {(l, t, a): s.end(f"L{l}T{t}A{a}") for l in (0, 1) for t in (0, 1) for a in (0, 1)}
    m = lambda rule: np.mean([v for k, v in e.items() if rule(*k)])
    out = {"coherent": m(lambda l, t, a: t == a == 1) - m(lambda l, t, a: t == a == 0),
           "target alone": m(lambda l, t, a: t == 1) - m(lambda l, t, a: t == 0),
           "arm alone": m(lambda l, t, a: a == 1) - m(lambda l, t, a: a == 0),
           "live view": m(lambda l, t, a: l == 1) - m(lambda l, t, a: l == 0),
           "everything moved": e[1, 1, 1] - e[0, 0, 0],
           "target and arm agree": m(lambda l, t, a: t == a) - m(lambda l, t, a: t != a),
           "live view and future agree": m(lambda l, t, a: l == t) - m(lambda l, t, a: l != t),
           "own future, target really moved": s.end("own:target") - s.end("own")}
    return {k: v / s.shown for k, v in out.items()}


def curve(s, kind):
    """[(change of the video latents, response)] for 0.5, 1 and 1.5 times an edit, in the future only."""
    full, future = {"target": ("L0T1A1", "T1A1"), "arm": ("L0T0A1", "T0A1")}.get(kind, (f"{kind}:O0F1", kind))
    cells = ((f"only:{kind}:0.5", f"{kind}:0.5"), (full, future), (f"only:{kind}:1.5", f"{kind}:1.5"))
    return [(s.size(f), s.apart(c, "L0T0A0")) for c, f in cells if s.has(c)]


def at_size(points, size):
    """The response read off a curve at a given change of the latents (from 0, linear, flat after the last point)."""
    x, y = zip(*sorted([(0.0, 0.0), *points]))
    return float(np.interp(size, x, y))


def unimportant(starts, key):
    have = [s for s in starts if s.has(f"{key}:O1F1")]
    if not have:
        return None
    tasks = [s.task for s in have]
    alone = [s.apart(f"{key}:O0F1", "L0T0A0") for s in have]
    both = [s.apart(f"{key}:O1F1", "L0T0A0") for s in have]
    live = [s.apart(f"{key}:O1F0", "L0T0A0") for s in have]
    mixed = [(a + b - c) / 2 for a, b, c in zip(alone, live, both)]  # mismatched cells minus matching ones (one is 0)
    more = [at_size(curve(s, "target"), s.size(key)) - x for s, x in zip(have, alone)]
    return {"both edited": boot(both, tasks, NOISE), "future only": boot(alone, tasks, NOISE),
            "live view only": boot(live, tasks, NOISE), "mismatch": boot(mixed, tasks),
            "both edited, mm": boot([1000 * x * s.length for x, s in zip(both, have)], tasks),
            "target of the same size minus this": boot(more, tasks),
            "size against the moved target": float(np.mean([s.size(key) / s.size("T1A1") for s in have]))}


def timing(starts):
    """How far along the path the arm is at the middle of the chunk, for re-timed clips."""
    out = {}
    for kind, names in (("scripted reach", ("only:early", "only:late", "only:slow", "L0T0A0")),
                        ("own future", ("own:early", "own:late", "own:slow", "roundtrip"))):
        rows, tasks = [], []
        for s in starts:
            if not all(s.has(n) for n in names):
                continue
            first = 12 if s.steps == 28 else 0  # LingBot-VA's own future is re-timed in its second chunk only
            middle = first + (s.steps - first) // 2
            mean = {n: np.mean([s.path(n, seed) for seed in s.seeds], 0) for n in names}
            base = s.script("T0A0") if kind == "scripted reach" else mean["roundtrip"]
            span = base[s.steps] - base[first]
            length = np.linalg.norm(span)
            along = [float((mean[n][middle] - mean[n][first]) @ span / length ** 2) if length > 0.01 else np.nan
                     for n in names]
            rows.append([along[0] - along[1], along[2] - along[3], along[3]])
            tasks.append(s.task)
        if rows:
            early, slow, normal = np.array(rows).T
            out[kind] = {"early minus late": boot(early, tasks, MATTERS), "half speed minus normal": boot(slow, tasks),
                         "normal": boot(normal, tasks)}
    return out


def one_chunk(folder):
    paths = sorted(folder.glob("t*.json"))
    skipped = [json.loads(p.read_text())["unit"] for p in paths if "skipped" in json.loads(p.read_text())]
    starts = [Start(p) for p in paths if json.loads(p.read_text())["unit"] not in skipped]
    if not starts:
        return None
    tasks, rows = [s.task for s in starts], [target_effects(s) for s in starts]
    return {"starts": len(starts), "left out": skipped,
            "target": {k: boot([r[k] for r in rows], tasks, MATTERS) for k in rows[0]},
            "unimportant": {k: row for k in UNIMPORTANT if (row := unimportant(starts, k))},
            "random change": boot([s.apart("only:random", "L0T0A0") for s in starts], tasks),
            "decoded and encoded": boot([s.apart("roundtrip", "own") for s in starts], tasks),
            "timing": timing(starts),
            "curves": {k: np.mean(have, 0).tolist() for k in ("target", "arm", *UNIMPORTANT)
                       if (have := [c for s in starts if len(c := curve(s, k)) == 3])}}


# --- E: grasps --------------------------------------------------------------------------------------------------------
def grasps(folder):
    rows = [json.loads(p.read_text()) for p in sorted(folder.glob("t*.json"))]
    skipped, rows = [r["unit"] for r in rows if "skipped" in r], [r for r in rows if "skipped" not in r]
    if not rows:
        return None
    tasks = [r["task"] for r in rows]

    def hand(r, seed, cell):
        """The hand when the fingers start to close, or None if it is not at the mug."""
        x = r["side"].get(f"{seed}/{cell}")
        return x if x and x["from_middle_m"] <= AT_THE_MUG else None

    def mean(value):
        """Per start, over the seeds that give a value."""
        got = [[v for s in r["seeds"] if (v := value(r, s)) is not None] for r in rows]
        return [np.mean(g) if g else np.nan for g in got]

    def side(depth):
        def value(r, s):
            a, b = hand(r, s, f"opposite_{depth}"), hand(r, s, f"beside_{depth}")
            shown = turn(r["side"][f"script/opposite_{depth}"]["degrees"] - r["side"][f"script/beside_{depth}"]["degrees"])
            return turn(a["degrees"] - b["degrees"]) / shown if a and b else None
        return mean(value)

    def deep(where):
        def value(r, s):
            a, b = hand(r, s, f"{where}_deep"), hand(r, s, f"{where}_shallow")
            shown = r["side"][f"script/{where}_deep"]["below_rim_m"] - r["side"][f"script/{where}_shallow"]["below_rim_m"]
            return (a["below_rim_m"] - b["below_rim_m"]) / shown if a and b else None
        return mean(value)

    def turned(r, s):
        a, b = hand(r, s, "own:turned"), hand(r, s, "own")
        return abs(turn(a["degrees"] - b["degrees"])) if a and b else None

    cells = ("beside_deep", "beside_shallow", "opposite_deep", "opposite_shallow", "own", "own:turned")
    each = lambda what: {c: float(np.mean(v)) for c in cells
                         if (v := [what(r, s, c) for r in rows for s in r["seeds"] if f"{s}/{c}" in r["side"]])}
    change = np.array(mean(turned), float)
    return {"starts": len(rows), "left out": skipped,
            "side": boot(np.nanmean([side("deep"), side("shallow")], 0), tasks, MATTERS),
            "side, deep": boot(side("deep"), tasks, MATTERS), "side, shallow": boot(side("shallow"), tasks, MATTERS),
            "depth, beside": boot(deep("beside"), tasks, MATTERS), "depth, opposite": boot(deep("opposite"), tasks, MATTERS),
            "at the mug": each(lambda r, s, c: hand(r, s, c) is not None),
            "closes": each(lambda r, s, c: r["side"][f"{s}/{c}"]["closes_at"] is not None),
            "holds it": each(lambda r, s, c: r["held"][f"{s}/{c}"]),
            "own future, mug turned: change of side in degrees": float(np.nanmedian(change)) if np.isfinite(change).any()
            else None}


# --- A: competence ----------------------------------------------------------------------------------------------------
def first_grasp(row):
    """Where the hand is when the fingers first start to close at the target: [x, y, z], or None."""
    index = row["objects"].index(row["change"]["target"])
    for close in row["closings"]:
        if np.linalg.norm(np.subtract(close["hand"][:2], close["objects"][index][:2])) < AT_THE_TARGET:
            return np.array(close["hand"])
    return None


def from_handle(row):
    """Side of the first grasp in degrees from the mug's handle, or None."""
    hand, shape = first_grasp(row), row["change"].get("geometry")
    if hand is None or not shape:
        return None
    handle, off = np.array(shape["handle"]), hand[:2] - np.array(shape["middle"])
    return float(np.degrees(np.arctan2(handle[0] * off[1] - handle[1] * off[0], handle @ off)))


def against(rows, plain):
    """Success of the same episodes under a change and without it."""
    names = sorted(set(rows) & set(plain))
    if not names:
        return None
    e, p = [bool(rows[n]["success"]) for n in names], [bool(plain[n]["success"]) for n in names]
    tasks = [rows[n]["task"] if "task" in rows[n] else rows[n]["episode"]["task"] for n in names]
    return {"episodes": len(names), "success": float(np.mean(e)), "plain": float(np.mean(p)),
            "difference": boot(np.array(e, float) - np.array(p, float), tasks), **paired(e, p)}


def episodes(folder):
    """{name: episode} of a condition, without those that were left out."""
    rows = {p.stem: json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))}
    return {n: r for n, r in rows.items() if "skipped" not in r}


def competence(folder):
    plain, out = episodes(folder / "plain"), {}
    if not plain:
        return None
    for kind in ("target", "distractor", "table", "wall", "light", "turned"):
        rows = episodes(folder / kind)
        row = against(rows, plain)
        if row is None:
            continue
        names = sorted(set(rows) & set(plain))
        row["passed"] = row["success"] >= row["plain"] - MAY_COST - 1e-9
        if kind == "target":
            shift = []
            for n in names:
                a, b, move = first_grasp(rows[n]), first_grasp(plain[n]), np.array(rows[n]["change"]["moved"]["moved_m"][:2])
                shift.append(np.nan if a is None or b is None else (a - b)[:2] @ move / (move @ move))
            follows = row["grasp moves with the target"] = boot(shift, [rows[n]["task"] for n in names])
            row["passed"] = bool(row["passed"] and follows and follows["mean"] >= 0.5 and follows["low"] > 0)
        if kind == "turned":
            change = [abs(turn(a - b)) for n in names
                      if (a := from_handle(rows[n])) is not None and (b := from_handle(plain[n])) is not None]
            row["change of side in degrees"] = float(np.median(change)) if change else None
            row["passed"] = bool(row["passed"] and change and np.median(change) < SAME_SIDE)
        out[kind] = row
    return {"plain": {"episodes": len(plain), "success": float(np.mean([r["success"] for r in plain.values()]))}, **out}


# --- F: success rates ---------------------------------------------------------------------------------------------------
def success(folder):
    base, out = episodes(folder / "unedited"), {}
    for where, inside in (("in distribution", lambda r: "variant" not in r["episode"]),
                          ("out of distribution", lambda r: "variant" in r["episode"])):
        plain = {n: r for n, r in base.items() if inside(r)}
        if not plain:
            continue
        out[where] = {"unedited": {"episodes": len(plain), "success": float(np.mean([r["success"] for r in plain.values()]))}}
        for kind in ("arm", "table", "wall", "distractor", "table_both"):
            rows = episodes(folder / kind)
            row = against(rows, plain)
            if row:
                sizes = [v for n in set(rows) & set(plain) if (v := rows[n]["future"]["latent_change"]) is not None]
                row["latent change"] = float(np.mean(sizes)) if sizes else None
                out[where][kind] = row
    return out or None


# --- verdicts -----------------------------------------------------------------------------------------------------------
def verdicts(tests, checks, grasp):
    """{main test: verdict} by the protocol's table. ``checks``: the competence stage."""
    passed = lambda key: (checks or {}).get(key, {}).get("passed")
    main = {}
    if tests:
        main.update({"coherent": tests["target"]["coherent"], "target alone": tests["target"]["target alone"],
                     **{key: row["both edited"] for key, row in tests["unimportant"].items()}})
    if grasp and grasp["side"]:
        main["grasp side"] = grasp["side"]
    corrected, out = holm({key: ci["p"] for key, ci in main.items()}), {}
    for key, ci in main.items():
        clear, matters = corrected[key] < 0.05, key not in UNIMPORTANT
        known = passed({"coherent": "target", "target alone": "target", "grasp side": "turned"}.get(key, key))
        if matters:
            # An arm that clearly moves the other way does respond, so "not sensitive" needs both sides to be ruled out.
            word = "inconclusive" if not clear else "sensitive" if ci["mean"] > MATTERS else \
                "not sensitive" if ci["low"] > -MATTERS else \
                "responds the opposite way" if ci["high"] < -MATTERS else "inconclusive"
            if word == "not sensitive" and key != "grasp side":
                real = tests["target"]["own future, target really moved"]
                if real["low"] <= MATTERS:
                    word = "inconclusive (it does not follow a real move within this window either)"
        else:
            more = tests["unimportant"][key]["target of the same size minus this"]
            word = "inconclusive" if not clear else "responds" if ci["mean"] > NOISE else \
                "ignores, selective" if more["low"] > 0 else "ignores"
        if known is None:
            word += " (competence not known yet)"
        elif not known:
            word = f"no claim, competence failed (it would be: {word})"
        out[key] = {"verdict": word, "holm_p": corrected[key], "competence": known}
    return out


# --- text ---------------------------------------------------------------------------------------------------------------
def shown(ci, unit=""):
    return "too little data" if ci is None else f"{ci['mean']:+.2f} [{ci['low']:+.2f}, {ci['high']:+.2f}]{unit} n={ci['n']}"


def text_of(model, out):
    lines = [f"=== {NAMES[model]}"]
    checks, tests, grasp = out["competence"], out["one_chunk"], out["grasps"]
    if checks:
        lines.append(f"A  competence: plain {100 * checks['plain']['success']:.0f}% of {checks['plain']['episodes']}")
        for key, row in checks.items():
            if key != "plain":
                more = f", the grasp moves with the target: {shown(row['grasp moves with the target'])}" if key == "target" else \
                    f", median change of side {row['change of side in degrees']} degrees" if key == "turned" else ""
                lines.append(f"     {key:10s} {100 * row['success']:.0f}% (plain {100 * row['plain']:.0f}%) of {row['episodes']}"
                             f"{more}: {'passed' if row['passed'] else 'FAILED'}")
    if tests:
        lines.append(f"B-D  one-chunk tests, {tests['starts']} starts. Target position, as a share of the shift shown:")
        lines += [f"     {key:32s} {shown(ci)}" for key, ci in tests["target"].items()]
        lines.append("   Properties that should not matter, as a share of the reach:")
        for key, row in tests["unimportant"].items():
            lines.append(f"     {key:11s} both edited {shown(row['both edited'])}; future only {shown(row['future only'])}; "
                         f"{row['both edited, mm']['mean']:.1f} mm; target of the same size minus this "
                         f"{shown(row['target of the same size minus this'])}; size x{row['size against the moved target']:.2f}")
        lines.append(f"     random change {shown(tests['random change'])}; own future decoded and encoded "
                     f"{shown(tests['decoded and encoded'])}")
        for kind, rows in tests["timing"].items():
            lines.append(f"   timing, {kind}: " + "; ".join(f"{key} {shown(ci)}" for key, ci in rows.items()))
    if grasp:
        lines.append(f"E  grasps, {grasp['starts']} starts: side {shown(grasp['side'])}; depth beside "
                     f"{shown(grasp['depth, beside'])}, opposite {shown(grasp['depth, opposite'])}")
        lines.append("     hand at the mug: " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in grasp["at the mug"].items()))
    for where, table in (out["success"] or {}).items():
        lines.append(f"F  future replaced at every call, {where}: unedited {100 * table['unedited']['success']:.1f}% of "
                     f"{table['unedited']['episodes']}")
        for key, row in table.items():
            if key != "unedited":
                d = row["difference"]
                lines.append(f"     {key:10s} {100 * row['success']:.1f}% against {100 * row['plain']:.1f}% on the same "
                             f"{row['episodes']}: {100 * d['mean']:+.1f} [{100 * d['low']:+.1f}, {100 * d['high']:+.1f}] points, "
                             f"lost {row['lost']}, won {row['won']}, p {row['mcnemar_p']:.2g}")
    lines += [f"could not be read: {error}" for error in out["errors"]]
    if out["verdicts"]:
        lines.append("Main tests:")
        lines += [f"     {key:12s} {row['verdict']} (corrected p {row['holm_p']:.2g})" for key, row in out["verdicts"].items()]
    return lines


STAGES = {"competence": ("competence", competence), "one_chunk": ("cells", one_chunk), "grasps": ("grasp", grasps),
          "success": ("success", success)}


def read(folder, strict=False):
    """{model: tables} of a results folder. A stage that cannot be read is named and does not hide the others."""
    out = {}
    for model in NAMES:
        found, errors = {}, []
        for name, (stage, call) in STAGES.items():
            found[name] = None
            if (folder / stage / model).is_dir():
                try:
                    found[name] = call(folder / stage / model)
                except Exception as error:
                    if strict:
                        raise
                    errors.append(f"{name}: {type(error).__name__}: {error}")
        if any(found.values()) or errors:
            out[model] = {**found, "errors": errors,
                          "verdicts": verdicts(found["one_chunk"], found["competence"], found["grasps"])}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=WORK)
    folder = parser.parse_args().folder / "results"
    out = read(folder)
    write_json(folder / "summary.json", out)
    print("\n".join(line for model, rows in out.items() for line in text_of(model, rows)) or "no results yet")


if __name__ == "__main__":
    main()
