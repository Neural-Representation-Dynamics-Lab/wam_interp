"""Tools for inspecting saved LIBERO-10 states and matched RGB histories.

Restore a trajectory snapshot before calling physical(). Never supply predicate
answers, an episode flag or the time of the last action as a model input.
"""
from __future__ import annotations

import math
from operator import gt, ge, lt

HISTORY = ("opening", "earlier", "recent", "current")
ARMS = ("literal", "checklist", "state", "state_blank", "state_swap", "state_flags",
        "vision", "vision_blank", "vision_swap", "vision_flags")
COMPARISONS = {">": gt, ">=": ge, "<": lt}
REQUIREMENTS = (
    ("soup can in basket", "tomato sauce in basket"),
    ("cream cheese in basket", "butter in basket"),
    ("stove on", "pot on stove"),
    ("bottom drawer closed", "bowl inside bottom drawer"),
    ("white mug on left plate", "two-color mug on right plate"),
    ("book in back compartment",),
    ("white mug on plate", "pudding in marked region right of plate"),
    ("soup can in basket", "cream cheese in basket"),
    ("both pots on stove", "stove on"),
    ("two-color mug in microwave", "microwave closed"),
)
HEADS = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10,), (11, 12), (0, 2), (13, 14), (15, 16))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reading(name, value, operator, bound):
    require(operator in COMPARISONS and math.isfinite(value) and math.isfinite(bound), "Invalid evidence")
    return (name, float(value), operator, float(bound))


def physical(core, goals):
    """Read the geometry, never a cached reward or a predicate outcome.

    Distances are in mm. Use the exact axis conventions of the pinned tasks,
    including their site approximation. Contact with a parent is required for
    physical supports, but the site contact for containment is a constant.
    """
    import numpy as np

    fields = []
    for j, (op, obj, *dest) in enumerate(goals):
        label = f"item {j+1} {obj.replace('_', ' ')}"

        def add(key, value, cmp, bound):
            fields.append(reading(label+" "+key, value, cmp, bound))

        if op in ("turnon", "close"):
            item = core.object_sites_dict[obj] if obj in core.object_sites_dict else core.get_object(obj)
            require(len(item.joints) == 1, "Unsupported joint layout")
            addr = core.sim.model.get_joint_qpos_addr(item.joints[0])
            require(isinstance(addr, (int, np.integer)), "Ambiguous address")
            value = core.sim.data.qpos[addr] * 1000
            if op == "turnon":
                require(obj == "flat_stove_1", "Unsupported power switch")
                add("switch", value, ">=", 500)
            else:
                require(obj in ("white_cabinet_1_bottom_region", "microwave_1"), "Unsupported door")
                add("joint", value, ">", 0 if obj.startswith("white") else -5)
            continue
        require(len(dest) == 1 and op in ("in", "on"), "Unknown relation")
        region = dest[0]
        target = core.object_states_dict[region]
        center = target.get_geom_state()["pos"]
        pos = core.object_states_dict[obj].get_geom_state()["pos"]
        diff = pos-center
        body = core.get_object(obj)
        if region not in core.object_sites_dict:
            require(op == "on" and region.startswith("plate_"), "Unexpected physical support")
            touch = core.check_contact(core.get_object(region), body)
            add("contact", int(touch), ">", 0)
            add("height", 1000*diff[2], ">=", 0)
            add("radius", 1000*np.linalg.norm(diff[:2]), "<", 30)
            continue
        site = core.object_sites_dict[region]
        mat = core.sim.data.get_site_xmat(region)
        if op == "in":
            size = np.abs(mat @ site.size)
            lo, hi = -size[2]-.01, size[2]
        else:
            size = site.size
            diff = mat @ diff
            lo, hi = size[2]-.005, size[2]+.1
            parent = core.get_object(target.parent_name)
            if parent is not None:
                add("contact", int(core.check_contact(parent, body)), ">", 0)
        add("x distance", 1000*abs(diff[0]), "<", 1000*size[0])
        add("y distance", 1000*abs(diff[1]), "<", 1000*size[1])
        add("height minimum", 1000*diff[2], ">", 1000*lo)
        add("height maximum", 1000*diff[2], "<", 1000*hi)
    require(fields, "No measurements")
    return fields


def visual(task, margins):
    """Use one signed score per requirement from the frozen four-picture reader."""
    require(0 <= task < 10 and len(margins) == 17, "Missing scores")
    return [reading(name, margins[k], ">", 0)
            for name, k in zip(REQUIREMENTS[task], HEADS[task], strict=True)]


def checks(rows):
    require(len(rows) > 0, "Empty evidence")
    return [COMPARISONS[c](v, b) for _, v, c, b in (reading(*r) for r in rows)]


def display(v):
    return format(float(v), ".8g")


def evidence(rows, flags):
    parts = []
    for (name, value, op, bound), ok in zip(rows, checks(rows), strict=True):
        if flags:
            item = "pass" if ok else "fail"
        else:
            left, right = display(value), display(bound)
            if COMPARISONS[op](float(left), float(right)) != ok:
                left, right = repr(float(value)), repr(float(bound))
            item = f"measured {left}, requires {op} {right}"
        parts.append(f"{name}: {item}")
    return "\n".join(parts)


def query(task, instruction, arm, rows=None):
    require(arm in ARMS and 0 <= task < len(REQUIREMENTS), "Unknown question")
    blank = arm.endswith("_blank")
    view = ("The pictures are hidden. Use the monitor readings only." if blank else
            "These pictures run from top left to top right, then bottom left to bottom right. "
            "Judge the bottom right picture only.")
    lines = [view, "Robot task: "+instruction.strip()+"."]
    if arm != "literal":
        lines.append("Require all of these now: "+", ".join(REQUIREMENTS[task])+".")
    if arm not in ("literal", "checklist"):
        channel = ("simulator sensor" if arm.startswith("state") else "image detector")
        lines.append(f"The {channel} reports the following current checks. Every check must pass.")
        lines.append(evidence(rows, arm.endswith("_flags")))
    lines.append("Is the entire task already complete now? Answer exactly Yes or No.")
    return "\n".join(lines)


def montage(pictures, blank=False):
    """Preserve all four 128-pixel inputs. No arrows, timestamps or metadata."""
    import numpy as np

    require(pictures.shape == (4, 128, 128, 3) and pictures.dtype == np.uint8, "Bad history")
    if blank:
        return np.full((256, 256, 3), 128, dtype=np.uint8)
    return np.concatenate([np.hstack(pictures[:2]), np.hstack(pictures[2:])])
