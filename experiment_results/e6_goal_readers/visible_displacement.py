"""A descriptive check on the spatial scale of the newly completed requirements."""
from __future__ import annotations

from supervisor_inputs import require

GROUPS = ("joint", "offscreen", "small", "larger")
DISPLAY = {"joint": "Articulation", "offscreen": "Off screen", "small": "Below 1 px", "larger": "At least 1 px"}


def shift(cam, positions):
    """Distance at the four-panel reader's resolution. Reflections cancel."""
    import numpy as np

    xyz = np.asarray(positions, dtype=float)
    require(xyz.shape == (2, 3) and np.isfinite(xyz).all(), "Two finite positions needed")
    xyz1 = np.column_stack((xyz, np.ones(2)))
    sensor = xyz1 @ np.asarray(cam["world_to_cam"], float).T
    pixels = sensor[:, :3] @ np.asarray(cam["K"], float).T
    if np.any(pixels[:, 2] <= 0):
        return None
    uv = (pixels[:, :2]/pixels[:, 2:] + .5)/np.array([cam["W"], cam["H"]])
    require(np.isfinite(uv).all(), "Invalid projection")
    if np.any(uv < 0) or np.any(uv >= 1):
        return None
    return float(np.linalg.norm(128*(uv[1]-uv[0])))


def group(cam, names, predicates, positions, truth):
    """Use simulator truth only for grouping pairs after decisions are frozen."""
    require(len(truth) == 2 and not all(truth[0]) and all(truth[1]), "Expected first success")
    require(len(truth[0]) == len(truth[1]) == len(predicates), "Unequal conditions")
    new = [g.strip("() ").split() for g, val in zip(predicates, truth[0], strict=True) if not val]
    if any(g[0] in ("close", "turnon") for g in new):
        return "joint", None
    require(all(g[0] in ("on", "in") for g in new), "Unexpected relation")
    values = [shift(cam, positions[:, names.index(g[1])]) for g in new]
    if None in values:
        return "offscreen", None
    largest = max(values)
    return ("small" if largest < 1 else "larger"), largest


def contrast(table, arm):
    """Compute larger minus small for tasks that have both. Never impute missing tasks."""
    sizes = [0, 0]
    diffs = []
    for task in table:
        a, b = (task[k][arm] for k in ("small", "larger"))
        if sum(a) and sum(b):
            sizes[0] += sum(a)
            sizes[1] += sum(b)
            diffs.append(b[1]/sum(b)-a[1]/sum(a))
    return dict(tasks=len(diffs), small=sizes[0], larger=sizes[1],
                delta_pp=100*sum(diffs)/len(diffs) if diffs else None)


def tables(d):
    labels = ("Direct RGB", "Checklist", "RGB margins", "Geometry")
    first = ["| Model | Executions | New condition | " + " | ".join(labels) + " |",
             "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    fields = ("margin_rule", "checklist", "vision", "state")
    for k, label in (("qwen", "Qwen"), ("molmo", "Molmo")):
        if k not in d:
            continue
        for sample, n in (("old", 600), ("h2", 200)):
            for key in GROUPS:
                out = []
                for method in fields:
                    a = d[k][sample]["total"][key][method]
                    out.append(f"{a[1]}/{sum(a)}" if sum(a) else "—")
                if out[0] != "—":
                    first.append(f"| {label} | {n} | {DISPLAY[key]} | "+" | ".join(out)+" |")
    return "\n".join(first)
