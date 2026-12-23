"""Compute uncertainty from anonymous aggregate counts, retaining repeated movie families."""
from __future__ import annotations

METHODS = ("zero", "level", "rise", "pixels", "any_head", "end", "timing")
LEVELS = ("v01", "v23", "locked")
COPY = tuple(f"{k}_flip" for k in (*METHODS, *LEVELS))
EXT = METHODS + LEVELS + COPY
PROGRESS = ("rr", "r1", "ia")
TITLES = dict(zero="Original v23", level="Goal level", rise="Goal rise", pixels="Pixel motion",
              any_head="All heads", end="Ending fit", timing="Timing fit",
              locked="Locked", v01="Original v01", v23="Original v23")


def fields(world):
    if world:
        return ["positive", "negative", "sides",
                *[f"{m}_{k}" for m in EXT for k in ("tp", "fp", "credit")],
                *[f"{m}_credit" for m in PROGRESS]]
    return ["positive", "negative",
            *[f"{m}_{k}" for m in METHODS for k in ("tp", "fp", "exact", "before")]]


def contrasts(data, world):
    def acc(name):
        return .5*(1 + data[name+"_tp"]/data["positive"] - data[name+"_fp"]/data["negative"])

    def pair(name):
        return .5*(1 + (data[name+"_tp"]-data[name+"_before"])/data["positive"])

    def rank(name):
        return data[name+"_credit"]/data["sides"]

    result = {"rise_level": acc("rise")-acc("level"), "rise_pixels": acc("rise")-acc("pixels"),
              "end_timing": acc("end")-acc("timing")}
    if world:
        for k in LEVELS + ("rise", "end", "timing", "any_head", "pixels"):
            result["flip_"+k] = acc(k+"_flip")-acc(k)
        for k in PROGRESS:
            for j in ("pixels", "any_head"):
                result[k+"_over_"+j] = rank(k)-rank(j)
    else:
        for a, b in (("rise", "level"), ("rise", "pixels"), ("end", "timing")):
            result["adjacent_"+a+"_"+b] = pair(a)-pair(b)
            result["exact_"+a+"_"+b] = (data[a+"_exact"]-data[b+"_exact"])/data["positive"]
        for k in METHODS:
            result["ending_minus_adjacent_"+k] = acc(k)-pair(k)
    return result


def resample(groups, world):
    import numpy as np

    rng = np.random.default_rng(19122026)
    sizes = [len(x) for x in groups]
    q = np.asarray([r for task in groups for r in task], dtype=float)
    bags = {}
    if max(sizes) > 1:
        weights = np.column_stack([rng.multinomial(n, [1/n]*n, size=10000) for n in sizes])
        bags["groups"] = weights @ q
    nt = len(groups)
    by_task = np.asarray([np.asarray(rows).sum(axis=0) for rows in groups])
    bags["tasks"] = rng.multinomial(nt, [1/nt]*nt, size=10000) @ by_task
    result = {}
    for name, mat in bags.items():
        with np.errstate(divide="ignore", invalid="ignore"):
            draws = contrasts(dict(zip(fields(world), mat.T, strict=True)), world)
        result[name] = {}
        for k, values in draws.items():
            valid = values[np.isfinite(values)]
            record = dict(valid=len(valid), ci95=None, ci975=None)
            if len(valid) >= 9500:
                record.update(ci95=np.quantile(valid, [.025, .975]).tolist(),
                              ci975=np.quantile(valid, [.0125, .9875]).tolist())
            result[name][k] = record
    return result


def combined(groups, world):
    names = fields(world)
    return {k: sum(row[i] for task in groups for row in task) for i, k in enumerate(names)}
