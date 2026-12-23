"""Paired diagnostics for two ways of restoring positions and contacts."""
from __future__ import annotations

from supervisor_inputs import require
from supervisor_stats import summarize, SEED, DRAWS

ARMS = ("state", "state_blank", "state_swap", "state_flags")
ORDER = ("main", "repeat", "cached")
DIRECTION = ("exact", "early", "timeout_any", "terminal_ba", "adjacent_ba")


def rates(x):
    import numpy as np

    pos, neg = x[..., :4].sum(-1), x[..., 4:].sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(exact=x[..., 1]/pos, early=(x[..., 2]+x[..., 3])/pos,
                    timeout_any=1-x[..., 4]/neg,
                    terminal_ba=.5*(1+(x[..., 1]+x[..., 3])/pos-(x[..., 5]+x[..., 7])/neg),
                    adjacent_ba=.5*(1+(x[..., 1]-x[..., 2])/pos))


def paired(counts):
    import numpy as np

    x = np.asarray(counts)
    require(x.ndim == 3 and x.shape[1:] == (3, 8) and len(x) in (20, 60), "Bad clock totals")
    require(x.dtype.kind in "iu" and x.min() >= 0 and np.all(x.sum(-1) == 10), "Bad starts")
    require(np.all(x[..., :4].sum(-1) == x[:, :1, :4].sum(-1)), "Changed cases")
    slots = len(x)//10
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(slots, [1/slots]*slots, size=(DRAWS, 10)).reshape(DRAWS, -1)
    v = np.repeat(rng.multinomial(10, [.1]*10, size=DRAWS), slots, axis=1)
    data = dict(cached_minus_repeat={}, repeat_minus_main={})
    for key, weights in (("starts", w), ("tasks", v)):
        sample = (weights @ x.reshape(len(x), -1)).reshape(DRAWS, 3, 8)
        fields = rates(np.vstack((x.sum(0)[None], sample)))
        for label, index in (("cached_minus_repeat", 2), ("repeat_minus_main", 1)):
            estimates = {}
            for name, values in fields.items():
                a = 100*(values[:, index]-values[:, index-1])
                b = a[1:][np.isfinite(a[1:])]
                ci = np.quantile(b, [.025, .975]).tolist() if len(b) >= .95*DRAWS else None
                estimates[name] = dict(point=float(a[0]), valid=len(b), ci95=ci)
            data[label][key] = estimates
    return data


def totals(counts):
    require(len(counts) in (20, 60), "Unknown sample")
    return {name: summarize([sum(values) for values in zip(*[x[i] for x in counts], strict=True)])
            for i, name in enumerate(ORDER)}


def table(data):
    names = ("Readings", "Gray", "Opposite time", "Flags")
    rows = ["| Model | Executions | Evidence | Main | Repeat | Cached | Change, pp [95%] | Changed replies | Identical input flips |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, label in (("qwen", "Qwen"), ("molmo", "Molmo")):
        if key not in data:
            continue
        for tag in ("old", "h2"):
            for arm, name in zip(ARMS, names, strict=True):
                a = data[key][tag]["results"][arm]
                r = a["conditions"]
                vals = " | ".join(f'{r[t]["exact"]}/{r[t]["success"]}' for t in ORDER)
                est = a["intervals"]["cached_minus_repeat"]["starts"]["exact"]
                lo, hi = est["ci95"]
                ch = a["paired_inputs"]
                rows.append(f'| {label} | {ch["all"]//2} | {name} | {vals} | '
                            f'{est["point"]:+.2f} [{lo:+.2f}, {hi:+.2f}] | '
                            f'{ch["changed_flip"]}/{ch["changed"]} | {ch["same_flip"]}/{ch["same"]} |')
    return "\n".join(rows)
