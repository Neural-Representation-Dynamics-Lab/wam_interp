"""Check the JSON logs emitted by either public replay against shared totals."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from audit import check, read, same


def parse_log(output):
    # Progress and some CUDA libraries can write to stdout. Accept one report.
    decoder = json.JSONDecoder()
    matches = []
    for offset, char in enumerate(output):
        if char == "{":
            try:
                value, _ = decoder.raw_decode(output[offset:])
            except ValueError:
                continue
            if isinstance(value, dict) and {"requested", "sequence_checks"} <= value.keys():
                matches.append(value)
    check(len(matches) == 1, "Expected one report with a clip count and sequence digests")
    return matches[0]


def distances(expected, actual):
    if isinstance(expected, dict):
        check(expected.keys() == actual.keys(), "Different fields")
        for key in expected:
            yield from distances(expected[key], actual[key])
    elif isinstance(expected, list):
        for x, y in zip(expected, actual, strict=True):
            yield from distances(x, y)
    else:
        yield abs(expected - actual)


def compare(reference, result):
    same(result["requested"], reference["requested"])
    a = {k: v for k, v in reference.items() if k != "sequence_checks"}
    b = {k: v for k, v in result.items() if k != "sequence_checks"}
    errors = list(distances(a, b))
    return {
        "sequence_match": result["sequence_checks"] == reference["sequence_checks"],
        "max_discrepancy": max(errors),
        "comparisons": len(errors),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("log", type=Path, nargs="+")
    q = cli.parse_args()
    release = read("replay")
    success = True
    for path in q.log:
        observed = parse_log(path.read_text(encoding="utf-8-sig"))
        n = str(observed["requested"])
        if n not in release["original"]:
            cli.error("Reference available only for 16 and 800 clips")
        arm = "ratings" if "scores" in observed else "completion"
        difference = compare(release["original"][n][arm], observed)
        print(arm, n, difference)
        success &= difference["sequence_match"] and difference["max_discrepancy"] <= 1e-10
    raise SystemExit(0 if success else 1)


if __name__ == "__main__":
    main()
