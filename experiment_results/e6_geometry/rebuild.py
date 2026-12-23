"""CPU-only analysis replay. Use with the exact release, pinned gr3 sources and trusted private artifacts."""

import argparse
from pathlib import Path
import sys
import numpy as np
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
COMMITMENT = "95a3341327eaa16798f41fbf1ed1ce8b6cfc07a3e51f17956faf28f2e7396480"


def require(b, why):
    if not b:
        raise ValueError(why)


def compare_sums(a, b):
    """Only totals of continuous auxiliary errors may vary by rounding."""
    if isinstance(a, dict) and isinstance(b, dict):
        require(a.keys() == b.keys(), "Changed auxiliary fields")
        diffs = []
        for k in a:
            if k == "absolute_sum" and a[k] != b[k]:
                require(b[k] > 0 and np.isfinite([a[k], b[k]]).all(), "Invalid error sum")
                diffs.append(abs(a[k] - b[k]) / b[k])
            else:
                diffs.extend(compare_sums(a[k], b[k]))
        return diffs
    require(a == b, "Non-sum changed")
    return []


def audit_results(output, numbers, reference_medians):
    from cohorts import digest, load

    common = {"lock.json", "question_support.json", "cutoff_bounds.json", "kit.json"}
    panels = ("dev", "test", "prospective")
    expected = common | {
        f.relative_to(numbers).as_posix()
        for panel in panels
        for f in (numbers / panel).glob("*.json")
        if f.name != "serving.json"
    }
    seen = {f.relative_to(output).as_posix() for f in output.rglob("*.json")}
    require(seen == expected and len(expected) == 93, "Missing or extra output")
    differences = {}
    for k in sorted(expected):
        if digest(numbers / k) == digest(output / k):
            continue
        if k == "lock.json":
            require(reference_medians > 0, "Lock differs on disk without reference variation")
            differences[k] = {"one_ulp_training_medians": reference_medians}
            continue
        require(k in {f"{panel}/auxiliary.json" for panel in panels}, f"Different output {k}")
        delta = compare_sums(load(output / k), load(numbers / k))
        # Post hoc host check. Keep all discrepancies visible even below the limit.
        require(delta and max(delta) <= 1e-14, "Unexpected change to physical errors")
        differences[k] = {"absolute_sums": len(delta), "max_relative_difference": max(delta)}
    return {
        "commitment": COMMITMENT,
        "checked": len(expected),
        "byte_identical": len(expected) - len(differences),
        "differences": differences,
    }


def main(args):
    release = ROOT
    numbers = release / "numbers"
    src = release.parents[1] / "scripts/e6_geometry"
    gr3 = args.gr3.resolve() / "scripts"
    sys.path[:0] = [str(src), str(gr3), str(release)]
    from cohorts import load, digest, save
    from freeze import freeze, extract
    from evaluate import evaluate
    import qwen_repeats
    from question_support import count
    from check_kit import main as portable
    from cutoff_bounds import main as bounds

    require(digest(numbers / "lock.json") == COMMITMENT, "Wrong public version")
    sources = load(numbers / "prospective/pr56.json")["sources"]
    for fname, want in sources.items():
        f = (
            gr3.parent / "experiment_results/e6_goal_readers" if fname == "measurement.py" else gr3 / "gr3"
        ) / fname
        require(digest(f) == want, f"Upstream {fname}")
    published = load(numbers / "lock.json")
    for fname, want in published["hardq"]["source"].items():
        if fname != "hardq.py":
            require(digest(gr3 / "gr3" / fname) == want, f"Training source {fname}")
    output = args.out.resolve()
    require(not output.is_relative_to(release.parents[1]), "Use a private directory outside this checkout")
    output.mkdir(parents=True, exist_ok=True)
    settings = dict(
        manifest=args.manifest,
        geometry=args.geometry,
        scores=args.scores,
        hardq=args.models / "hardq0",
    )
    prospective = Path(load(args.manifest / "roots.json")["prospective"]) / "cohort-lock.json"
    save(output / "question_support.json", count(settings["manifest"]))
    require(
        digest(output / "question_support.json") == digest(numbers / "question_support.json"),
        "Training question support",
    )
    print("All 1400 training episodes yielded the original question pools", flush=True)
    freeze(
        SimpleNamespace(
            **settings,
            out=output / "lock.json",
            repeats=args.models,
            assignment=digest(prospective),
        )
    )
    # Keep the issued lock authoritative. Report any local differences explicitly.
    local = load(output / "lock.json")
    changed = set(k for k in local.keys() | published.keys() if local.get(k) != published.get(k))
    require(changed <= {"reference"}, "A comparison, weight, threshold, or other lock field differs")
    left = np.array(local["reference"], dtype=float)
    right = np.array(published["reference"], dtype=float)
    np.testing.assert_array_max_ulp(left, right, maxulp=1)
    unequal = (left != right) & np.isfinite(right)
    print("Training medians differing by 1 ULP", int(unequal.sum()), flush=True)
    for split in ("dev", "test", "prospective"):
        opts = SimpleNamespace(
            **settings, out=output, commitment=COMMITMENT, lock=numbers / "lock.json", split=split
        )
        evaluate(opts)
        if split != "dev":
            panel, score, *_ = extract(opts, split, published)
            pos = qwen_repeats.positions(panel)
            saved = load(numbers / split / "repeats.json")
            runs = {}
            for name, expected in saved["scores"].items():
                file = opts.scores / split / "qwen-repeats" / (name + ".npz")
                require(digest(file) == expected, "Different Qwen repeat")
                with np.load(file, allow_pickle=False) as sub:
                    require(np.array_equal(sub["key"], panel.key[pos]), "Endpoint positions")
                    margins = np.zeros_like(score["hardq"])
                    margins[pos] = sub["margins"]
                    runs[name] = margins
            stats = qwen_repeats.summarize(panel, score, runs)
            save(
                output / split / "repeats.json",
                dict(
                    split=split, panel=panel.digest, commitment=COMMITMENT, scores=saved["scores"], **stats
                ),
            )
        print("Reconstructed", split, flush=True)
    portable(
        SimpleNamespace(
            blind=args.blind,
            scores=settings["scores"],
            models=args.models,
            out=output / "kit.json",
        )
    )
    bounds(
        SimpleNamespace(scores=settings["scores"], models=args.models, out=output / "cutoff_bounds.json")
    )
    report = audit_results(output, numbers, int(unequal.sum()))
    save(args.report, report)
    print(report, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("gr3", "manifest", "geometry", "scores", "models", "blind", "out", "report"):
        cli.add_argument("--" + field, type=Path, required=True)
    main(cli.parse_args())
