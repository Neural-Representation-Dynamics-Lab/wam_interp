"""The analysis of part 7, by the rules of PROTOCOL_7.md. Written and tested on made-up results before any model ran."""
import numpy as np

from .bright import CONDITIONS
from .results import boot, holm
from .scriptedresults import outcomes, points, scenes, verdict

# a mismatch, against the conditions without a mismatch that share its video or its live view
TESTS = {"brighter video, towards training": ("brighter_video", ("matched",)),
         "darker video, away from training": ("darker_video", ("matched", "both_darker")),
         "darker live view": ("darker_live", ("matched", "both_darker")),
         "brighter than normal video, away from training": ("beyond_normal", ("normal", "both_brighter"))}
CONTROLS = {"both darker, against matched": ("both_darker", ("matched",)),
            "both brighter, against normal": ("both_brighter", ("normal",)), "dark, against normal": ("matched", ("normal",))}


def bright(folder, model):
    rows = outcomes(folder / "bright" / model)
    use = sorted(set.intersection(*(set(rows.get(c, {})) for c in CONDITIONS)))
    if not use:
        return None
    won = lambda c, n: float(rows[c][n]["success"])
    episode = lambda n: rows["matched"][n]["episode"]
    effect = lambda one, others: boot(*scenes([(episode(n), won(one, n) - np.mean([won(o, n) for o in others])) for n in use]))
    out = {"episodes": len(use), "scenes": len({episode(n)["variant"] for n in use}),
           "success": {c: float(np.mean([won(c, n) for n in use])) for c in CONDITIONS},
           "tests": {k: effect(*v) for k, v in TESTS.items()}, "controls": {k: effect(*v) for k, v in CONTROLS.items()},
           "video changed by": {c: float(np.mean([rows[c][n]["future"]["latent_change"] for n in use])) for c in CONDITIONS}}
    corrected = holm({k: ci["p"] for k, ci in out["tests"].items()})
    out["verdicts"] = {k: {"verdict": verdict(ci, corrected[k]), "holm_p": corrected[k]} for k, ci in out["tests"].items()}
    return out


def text_of(out):
    if not out:
        return []
    lines = [f"5  Right motion, only the brightness changed. {out['episodes']} episodes of {out['scenes']} light scenes. Solved, in %:"]
    lines += [f"     {c:16s} {100 * v:5.1f}   (video changed by {out['video changed by'][c]:.2f})" for c, v in out["success"].items()]
    lines.append("   A mismatch against no mismatch, in points:")
    lines += [f"     {k:48s} {points(ci)}: {out['verdicts'][k]['verdict']} (corrected p {out['verdicts'][k]['holm_p']:.2g})"
              for k, ci in out["tests"].items()]
    lines.append("   Without any mismatch, in points:")
    return lines + [f"     {k:48s} {points(ci)}" for k, ci in out["controls"].items()]
