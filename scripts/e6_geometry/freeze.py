"""Commit fitted readers, code, calibration and analysis without looking at held scores."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

from auxiliary import training_reference
from cohorts import digest, load, require, save
from decision import calibrate, calibrate_questions
from panel import scores_from
from persistence import pooled

COMBINE = ("both", "ordering", "history")
SEEDS = (20261220, 20261221, 20261222)
SOURCES = (
    "ANALYSIS.md",
    "PROTOCOL.md",
    "reader.py",
    "hardq.py",
    "infer.py",
    "learn.py",
    "samples.py",
    "targets.py",
    "cohorts.py",
    "audit_inputs.py",
    "extract.py",
    "decision.py",
    "panel.py",
    "freeze.py",
    "outcomes.py",
    "evaluate.py",
    "persistence.py",
    "boundaries.py",
    "legacy.py",
    "auxiliary.py",
    "capture.py",
    "compare_capture.py",
    "check_serving.py",
    "question_support.py",
    "question_screen.py",
    "study.sh",
    "simulator.sh",
    "bootstrap.sh",
    "reader-requirements.txt",
    "exposure.py",
    "variants.json",
    "predict.py",
    "pr56_metrics.py",
    "questions.json",
    "predict_qwen.py",
    "qwen_repeats.py",
)


def code_hashes():
    return {k: digest(Path(__file__).with_name(k)) for k in SOURCES}


def extract(args, split, lock=None):
    folder = args.scores / split
    receipt = load(folder / "receipt.json")
    require(receipt["split"] == split, "Split changed")
    panel = None
    readers = {}
    members = {}
    names = {}
    for name, proof in receipt["scores"].items():
        path = folder / (name + ".npz")
        require(digest(path) == proof["predictions"], f"Predictions changed for {name}")
        panel, score = scores_from(path, args.manifest, split, panel)
        if name == "v23":
            readers[name] = score
            continue
        info = receipt["models"][name]
        group, tag = name.split("/")
        require(
            re.fullmatch(r"[a-z0-9_]+", group) and tag == f"{info['arm']}-{info['seed']}",
            "Unexpected model ID",
        )
        key = ("" if group == "matched" else group + "_") + info["arm"]
        members.setdefault(key, {})[info["seed"]] = score
        names.setdefault(key, []).append(name)
    require(panel is not None and receipt["panel"] == panel.digest, "Panel ID mismatch")
    require(
        len({info["train_digest"] for info in receipt["models"].values()}) == 1, "Training panels differ"
    )
    for arm, scores in members.items():
        require(tuple(sorted(scores)) == SEEDS and len(names[arm]) == len(SEEDS), f"Missing seed in {arm}")
        readers[arm] = np.mean([scores[seed] for seed in SEEDS], axis=0)
    readers["combined"] = np.mean([readers[k] for k in COMBINE], axis=0)
    hardq = None
    if args.hardq:
        hardq = load(args.hardq / "trained.json")
        require(
            hardq["adapter"] == digest(args.hardq / "adapter" / "adapter_model.safetensors"),
            "Qwen adapter changed",
        )
        require(
            all(hardq["train_digest"] == m["train_digest"] for m in receipt["models"].values()),
            "Different training queries for hardq",
        )
        _, readers["hardq"] = scores_from(args.hardq / (split + ".npz"), args.manifest, split, panel)
    if lock is not None:
        require(
            lock["models"] == receipt["models"]
            and lock["hardq"] == hardq
            and lock["readers"] == sorted(readers),
            "Checkpoints changed since calibration",
        )
        require(receipt["commitment"] == args.commitment, "Uncommitted analysis")
    return panel, readers, members, receipt, hardq


def freeze(args):
    panel, scores, members, doc, hardq = extract(args, "dev")
    require(doc["commitment"] is None, "Expected uncommitted development outputs")
    repeats = None
    if args.repeats:
        from qwen_repeats import receipts

        repeats = receipts(args.repeats)
        require(hardq == repeats["seeds"]["0"]["training"], "Wrong Qwen reference fit")
    comparisons = [
        ["both", "rgb"],
        ["physical", "rgb"],
        ["crop", "rgb"],
        ["ordering", "both"],
        ["history", "ordering"],
        ["history", "history_rgb"],
        ["combined", "rgb"],
        ["combined", "hardq"],
        ["combined", "v23"],
        ["rgb", "v23"],
        ["rgb", "hardq"],
        ["both", "noaux_both"],
        ["history", "noaux_history"],
        ["cold_both", "cold_rgb"],
        ["cold_history", "cold_rgb"],
        ["history", "cold_history"],
        ["rule_direct", "both"],
        ["rule_direct_history", "history"],
        ["schedule_rgb", "rgb"],
        ["schedule_both", "both"],
        ["schedule_direct", "rule_direct"],
        ["large_rgb", "rgb"],
        ["large_ordering", "ordering"],
    ]
    contrasts = [pair for pair in comparisons if set(pair) <= scores.keys()]
    rules = {name: calibrate(panel, values) for name, values in scores.items()}
    questions = {
        name: calibrate_questions(panel, scores[name])
        for name in ("combined", "rgb", "v23", "hardq")
        if name in scores
    }
    lock = dict(
        version=1,
        analysis=code_hashes(),
        groups=doc["groups"],
        models=doc["models"],
        hardq=hardq,
        qwen_repeats=repeats,
        legacy=doc["legacy"]["members"] if doc["legacy"] else None,
        calibration=rules,
        reference=training_reference(args.manifest, args.geometry),
        pooled={name: pooled(panel, score) for name, score in scores.items()},
        questions=questions,
        readers=sorted(scores),
        comparisons=contrasts,
        score_digest=doc["panel"],
        dev_receipt=digest(args.scores / "dev" / "receipt.json"),
        prospective_assignment=args.assignment,
        members=sorted(members),
        combine=list(COMBINE),
        v23=next((r["initial"] for r in doc["models"].values() if r["initial"]), None),
    )
    save(args.out, lock)
    print("Frozen", digest(args.out), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "scores", "out", "geometry"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--hardq", type=Path)
    cli.add_argument("--repeats", type=Path, help="Parent of the three hardq checkpoint folders")
    cli.add_argument(
        "--assignment", required=True, help="SHA256 of the prior prospective assignment record"
    )
    args = cli.parse_args()
    require(re.fullmatch(r"[a-f0-9]{64}", args.assignment), "Invalid assignment")
    freeze(args)
