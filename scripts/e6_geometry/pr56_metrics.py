"""Independent scoring with the upstream gr3 metric code on our execution images.

Compute PR 56's per-question, change and transition results on this panel.
No reader receives anything from this module. Rollout-level rows stay private.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from cohorts import digest, load, require
from decision import confusion
from samples import HEADS

SOURCE = "65ec3e28aedaf8f0347f5ba6017b25c2ca7c8ea7"


def rollouts(panel, manifest):
    from gr3 import data

    roots = load(manifest / "roots.json")
    index = load(manifest / "index.json")
    mapping = load(Path(__file__).with_name("questions.json"))
    images, rows = [], []
    for order, i in enumerate(panel.ids):
        r = index[i]
        archive = Path(roots[r["panel"]]) / "runs" / r["case"] / r["archive"]
        with np.load(archive, allow_pickle=False) as z:
            questions, full = data.units(
                r["task"], load(archive.with_suffix(".json"))["predicates"], z["pred"]
            )
        require(questions == [mapping[k] for k in HEADS[r["task"]]], "Question order changed")
        # A scheduled image which coincides with an ending can come first
        # in the capture dictionary. Change F1 needs chronological examples.
        ix = np.flatnonzero(panel.real & (panel.episode == order))
        ix = ix[np.argsort(panel.key[ix, 2])]
        steps = panel.key[ix, 2]
        y = full[steps]
        require(
            steps[-1] == len(full) - 1
            and (np.diff(steps) > 0).all()
            and np.array_equal(y, panel.y[ix, : len(questions)]),
            "Upstream predicate or step mismatch",
        )
        images.append(ix)
        rows.append(
            data.Rollout(
                name=str(order),
                task=r["task"],
                state=r["init"],
                policy=r["model"],
                jpg=None,
                steps=steps,
                questions=questions,
                y=y,
                y_all=full,
            )
        )
    return images, rows


def upstream(panel, manifest, scores, summaries):
    from gr3 import data, metrics

    measurement = sys.modules[metrics.complete_pairs.__module__]
    ids, rs = rollouts(panel, manifest)
    ex, transitions = data.examples(rs), data.transitions(rs)
    ix = np.array([ids[k][j] for k, j in zip(ex["r"], ex["i"], strict=True)])
    require(np.array_equal(panel.y[ix, ex["u"]], ex["y"]), "Bad upstream example order")
    out = dict(
        revision=SOURCE,
        sources={Path(m.__file__).name: digest(Path(m.__file__)) for m in [data, metrics, measurement]},
        real_images=sum(map(len, ids)),
        questions=len(ix),
        near_negatives=int(ex["h"].sum()),
        successes=len(transitions),
        successes_with_T_minus_5=sum(int(rs[k].steps[i] - 5 in rs[k].steps) for k, i, _ in transitions),
        methods={},
    )
    for name, values in scores.items():
        pred = values[ix, ex["u"]] > 0.0
        result = metrics.summary(rs, ex, pred, transitions)
        t = result["transition"]
        del t["rows"]
        ours = summaries[name]["zero"]
        pair = ours["pair"]
        require(
            [t["n"], t["both_correct"], t["e6"]["reversed"], t["e6"]["both_yes"], t["e6"]["both_no"]]
            == [ours["successes"], pair[1][2], pair[2][1], pair[2][2], pair[1][1]],
            f"Transition mismatch for {name}",
        )
        result["questions"] = confusion(ex["y"], pred)
        result["near_false_yes"] = int(pred[ex["h"]].sum())
        # Round-trip NumPy scalar values emitted by the pinned metric code.
        out["methods"][name] = json.loads(json.dumps(result, default=lambda x: x.item(), allow_nan=False))
    return out
