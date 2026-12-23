"""Strict JSON reading and numerical checks shared by the offline reports."""
from __future__ import annotations

import json
import math
from pathlib import Path

from measurement import Counts, complete_pairs, from_screen

ROOT = Path(__file__).resolve().parent


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def same(x, y, tol=1e-10):
    if x is None or y is None:
        check(x == y, f"Expected {y}, got {x}")
    else:
        check(math.isclose(x, y, rel_tol=0, abs_tol=tol), f"Expected {y}, got {x}")


def ratio(a, b):
    return a / b if b else None


def reject_repeated(items):
    result = {}
    for key, value in items:
        check(key not in result, f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def invalid(name):
    raise ValueError(f"Unexpected number {name!r}")


def read(name):
    data = (ROOT / "numbers" / (name + ".json")).read_text(encoding="utf-8")
    return json.loads(data, object_pairs_hook=reject_repeated, parse_constant=invalid)


def check_interval(arm, n=10000):
    check(0 <= arm["valid"] <= n, "Invalid replicate count")
    bounds = arm["ci95"]
    if bounds is None:
        check(arm["valid"] < .95 * n, "Unnecessary loss of interval")
    else:
        check(len(bounds) == 2 and bounds[0] <= bounds[1], "Bad interval order")


def check_fields(actual, expected, label="fields"):
    for k, v in expected.items():
        check(k in actual, f"Missing {label} field {k}")
        other = actual[k]
        if isinstance(v, list):
            for x, y in zip(other, v, strict=True):
                same(x, y)
        elif isinstance(v, float):
            same(other, v)
        else:
            check(other == v, f"Inconsistent {label} field {k}, expected {v}, found {other}")


def counts(data):
    c = Counts(**{k: data[k] for k in Counts.__annotations__})
    check_fields(data, c.report(), "binary summaries")
    return c


def paired(data, expected):
    c = from_screen(**{k: data[k] for k in (
        "pairs", "fp", "fn", "unknown_negative", "unknown_positive", "both"
    )})
    same(c.neg, expected)
    same(c.pos, expected)
    same(c.tn, data["tn"])
    same(c.tp, data["tp"])


def check_matrix(data, n=None):
    summary = complete_pairs(data["matrix"])
    check_fields(data, summary, "transition matrix")
    if n is not None:
        same(data["eligible"], n)
