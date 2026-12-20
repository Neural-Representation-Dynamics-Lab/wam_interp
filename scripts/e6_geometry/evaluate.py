"""Compute public, aggregate-only E6 goal reader outcomes from private, aligned scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from boundaries import by_group, stratify
from cohorts import digest, load, require
from freeze import code_hashes, extract
from outcomes import DRAWS, RESAMPLE_SEED, clusters, endpoints, paired, scheduled
from persistence import initial_truth, shifts

DETAILED = ("rgb", "both", "ordering", "history", "combined", "hardq", "v23", "history_rgb")


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    text = json.dumps(data, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
    if path.exists():
        require(path.read_bytes() == text.encode(), "Existing aggregate differs")
    else:
        with path.open("xb") as out:
            out.write(text.encode())


def evaluate(args):
    require(digest(args.lock) == args.commitment, "Calibration commitment changed")
    lock = load(args.lock)
    require(lock["analysis"] == code_hashes(), "Analysis sources changed")
    if args.split == "prospective":
        roots = load(args.manifest / "roots.json")
        require(
            digest(Path(roots["prospective"]) / "cohort-lock.json") == lock["prospective_assignment"],
            "Prospective assignment differs from commitment",
        )
    if args.split == "dev":
        require(
            digest(args.scores / "dev" / "receipt.json") == lock["dev_receipt"],
            "Development scores changed",
        )
        panel, scores, seeds, receipt, hardq = extract(args, args.split)
        require(hardq == lock["hardq"] and sorted(scores) == lock["readers"], "Development readers changed")
    else:
        panel, scores, seeds, receipt, hardq = extract(args, args.split, lock)
    folder = args.out / args.split
    from auxiliary import summarize as auxiliary_report

    measurement, localization = auxiliary_report(
        panel, args.geometry, lock["reference"], args.scores / args.split, receipt, scores
    )
    write(folder / "auxiliary.json", measurement)
    write(folder / "localization.json", localization)
    if lock["legacy"]:
        from legacy import summarize

        require(receipt["legacy"]["members"] == lock["legacy"], "Legacy reader changed")
        write(folder / "legacy.json", summarize(panel, args.scores / args.split, receipt["legacy"]))
    start = initial_truth(panel, args.geometry, args.manifest)
    from question_screen import questions

    write(
        folder / "requirements.json",
        {name: questions(panel, start, scores[name], bounds) for name, bounds in lock["questions"].items()},
    )
    categories = stratify(panel, args.geometry)
    summary = {}
    for name, score in scores.items():
        rule = lock["calibration"][name]
        end = endpoints(panel, score, rule, name in DETAILED)
        scheduled_out = scheduled(panel, score, lock["questions"].get(name), name in DETAILED)
        entry = dict(
            end=end,
            scheduled=scheduled_out,
            boundaries=by_group(panel, score, categories),
            persistence=shifts(panel, score, start, lock["pooled"][name]),
        )
        if name in seeds:
            entry["seeds"] = {
                str(k): endpoints(panel, value, rule, False)["zero"]["all"]
                for k, value in seeds[name].items()
            }
        write(folder / (name + ".json"), entry)
        row = end["zero"]["all"]
        summary[name] = dict(
            zero=row, rank=end["ranking"], tuned=end["tuned"]["all"], selective=end["selective"]["all"]
        )
        print(
            name,
            "exact",
            row["pair"][1][2],
            "/",
            row["successes"],
            "first",
            row["first_at_T"],
            "timeout FP",
            row["terminal"][0][2],
            "early",
            row["early"],
            flush=True,
        )
    if hardq:
        from pr56_metrics import upstream

        write(folder / "pr56.json", upstream(panel, args.manifest, scores, summary))
    blocks = clusters(panel, scores)
    write(
        folder / "paired.json",
        dict(blocks=blocks, contrasts=paired(blocks, lock["comparisons"]), draws=DRAWS, seed=RESAMPLE_SEED),
    )
    write(
        folder / "summary.json",
        dict(
            split=args.split,
            commitment=args.commitment,
            panel=panel.digest,
            scheduled=len(panel.grid[0]),
            attempts=len(panel.end),
            receipt=digest(args.scores / args.split / "receipt.json"),
            hardq_scores=digest(args.hardq / (args.split + ".npz")) if hardq else None,
            methods=summary,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "scores", "out", "lock", "geometry"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--hardq", type=Path)
    cli.add_argument("--commitment", required=True)
    cli.add_argument("--split", required=True, choices=("dev", "test", "prospective"))
    evaluate(cli.parse_args())
