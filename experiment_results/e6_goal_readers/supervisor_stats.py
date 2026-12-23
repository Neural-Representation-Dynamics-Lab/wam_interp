"""Paired arithmetic for adjacent-judgment tool tests. Inputs are aggregate counts."""
from __future__ import annotations

from supervisor_inputs import ARMS, require

CONTROLS = ("geometry_rule", "margin_rule")
NAMES = CONTROLS + ARMS
SEED = 19122617
DRAWS = 10000
METHOD = {
    "geometry_rule": "Apply geometric tests directly", "margin_rule": "Apply RGB cutoffs directly",
    "literal": "Instruction", "checklist": "Checklist", "state": "Geometry",
    "state_blank": "Geometry, gray", "state_swap": "Geometry, opposite time",
    "state_flags": "Geometry, individual flags", "vision": "RGB margins",
    "vision_blank": "RGB margins, gray", "vision_swap": "RGB margins, opposite time",
    "vision_flags": "RGB margins, individual flags",
}
COMPARE = (("checklist", "literal"), ("state", "checklist"), ("vision", "checklist"),
           ("vision", "margin_rule"), ("state", "state_blank"), ("vision", "vision_blank"),
           ("state_flags", "state"), ("vision_flags", "vision"))


def summarize(bins):
    """For successes then for timeouts, count (No/No, No/Yes, Yes/No, Yes/Yes)."""
    require(len(bins) == 8 and all(type(n) is int and n >= 0 for n in bins), "Bad pattern")
    p, n = sum(bins[:4]), sum(bins[4:])
    tp, fp = bins[1]+bins[3], bins[5]+bins[7]
    return dict(pattern=bins, success=p, timeout=n, tp=tp, fp=fp, exact=bins[1],
                early=bins[2]+bins[3], timeout_any=n-bins[4],
                terminal_ba=.5*(tp/p+1-fp/n) if p and n else None,
                adjacent_ba=.5*(1+(bins[1]-bins[2])/p) if p else None)


def combine(sets):
    require(len(sets) > 0, "No starts")
    return {arm: summarize([sum(col) for col in zip(*(s[arm] for s in sets), strict=True)])
            for arm in NAMES}


def intervals(groups):
    """Percentage-point differences. Repeat the exact paired draws on each model."""
    import numpy as np

    length = len(groups)
    require(length in (20, 60), "Expected two or six starts per task")
    slots = length // 10
    x = np.asarray([[g[key] for key in NAMES] for g in groups], dtype=np.int64)
    require(x.shape == (length, len(NAMES), 8), "Counts expected")
    require((x.sum(2) == 10).all() and x.min() >= 0, "Invalid coverage")
    require(np.all(x[:, :, :4].sum(2) == x[:, :1, :4].sum(2)), "Missing positives")
    ref = x.sum(0)
    rng = np.random.default_rng(SEED)
    within = rng.multinomial(slots, [1/slots]*slots, size=(DRAWS, 10)).reshape(DRAWS, length)
    tasks = np.repeat(rng.multinomial(10, [.1]*10, size=DRAWS), slots, axis=1)

    def metrics(z):
        pos, neg = z[..., :4].sum(-1), z[..., 4:].sum(-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return dict(exact=z[..., 1]/pos, early=(z[..., 2]+z[..., 3])/pos,
                        timeout_any=1-z[..., 4]/neg,
                        terminal_ba=.5*(1+(z[..., 1]+z[..., 3])/pos-(z[..., 5]+z[..., 7])/neg),
                        adjacent_ba=.5*(1+(z[..., 1]-z[..., 2])/pos))

    def summary(a, b):
        delta = 100*(a-b)
        boot = delta[1:][np.isfinite(delta[1:])]
        ci = np.quantile(boot, [.025, .975]).tolist() if len(boot) >= .95*DRAWS else None
        return dict(point=float(delta[0]), valid=len(boot), ci95=ci)

    out = {a+"_minus_"+b: {} for a, b in COMPARE}
    for key, weights in (("starts", within), ("tasks", tasks)):
        sampled = (weights @ x.reshape(length, -1)).reshape(DRAWS, len(NAMES), 8)
        values = metrics(np.concatenate((ref[None], sampled)))
        for a, b in COMPARE:
            out[a+"_minus_"+b][key] = {
                k: summary(m[:, NAMES.index(a)], m[:, NAMES.index(b)]) for k, m in values.items()
            }
    return out


def passes(data):
    """Only the numerical image-derived tool with the original pictures is eligible."""
    change = data["paired"]["vision_minus_margin_rule"]
    v, baseline = (data["methods"][k] for k in ("vision", "margin_rule"))
    require(v["success"] == baseline["success"] > 0 and v["timeout"] == baseline["timeout"] > 0,
            "Classes must match")
    return (100*(v["exact"]-baseline["exact"]) >= 5*v["success"]
            and all(change[axis]["exact"]["ci95"] is not None
                    and change[axis]["exact"]["ci95"][0] > 0 for axis in ("starts", "tasks"))
            and v["early"] <= baseline["early"] and v["timeout_any"] <= baseline["timeout_any"])


def rows(data):
    table = ["| Evidence | Exact | Early | Final TP | Any timeout alarm | Final FP | End BA | Adjacent BA |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for k in NAMES:
        x = data["methods"][k]
        s, n = x["success"], x["timeout"]
        table.append(f'| {METHOD[k]} | {x["exact"]}/{s} | {x["early"]}/{s} | {x["tp"]}/{s} | '
                     f'{x["timeout_any"]}/{n} | {x["fp"]}/{n} | {x["terminal_ba"]:.2%} | '
                     f'{x["adjacent_ba"]:.2%} |')
    return "\n".join(table)
