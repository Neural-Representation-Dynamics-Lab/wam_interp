"""Write predictions for a complete, clock-matched E6 panel using frozen checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cohorts import digest, load, require, save
from learn import predict, save_scores
from reader import ARMS, Visual, V23_CUTS, restore
from samples import STREAMS, samples
from auxiliary import measure


def record(directory):
    info = load(directory / "training.json")
    info.setdefault("schedule", False)
    info.setdefault("side", 128)
    require(info["weight"] == digest(directory / "reader.pt"), "Weights changed")
    require(directory.name == f"{info['arm']}-{info['seed']}", "Wrong arm or seed")
    return {
        k: info[k]
        for k in (
            "arm",
            "seed",
            "spec",
            "schedule",
            "side",
            "initial",
            "weight",
            "train_digest",
            "dev_digest",
            "train_rows",
            "train_cases",
            "steps",
            "lr",
            "physical_weight",
            "spatial_weight",
            "batch",
            "code",
            "torch",
        )
    }


def emit(output, panel, name, score, previous=None):
    diff = None
    if previous:
        with np.load(previous, allow_pickle=False) as z:
            observed = panel.key[:, 3] == 0
            require(
                np.array_equal(z["key"], panel.key[observed])
                and np.array_equal(z["truth"], panel.y[observed]),
                "Wrong development sample",
            )
            diff = float(np.max(np.abs(score[observed] - z["score"])))
    filename = output / f"{name}.npz"
    save_scores(filename, panel, score)
    return dict(predictions=digest(filename), real_replay_max_abs=diff)


def infer(args):
    audit = load(args.audit)
    require(
        audit["manifest"] == digest(args.manifest / "index.json") and not any(audit["overlaps"].values()),
        "Check the assignment and exposure overlap first",
    )
    dev = args.split == "dev"
    lock = None if dev else load(args.lock)
    if not dev:
        require(digest(args.lock) == args.commitment, "Lock digest changed")
        require(lock["groups"] == args.groups, "Model group order differs from the frozen list")
    panel = samples(args.manifest, args.geometry, args.split, streams=STREAMS)
    require(torch.cuda.is_bf16_supported(), "This replay needs CUDA bf16 support")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    output = args.out / args.split
    output.mkdir(parents=True, exist_ok=False)
    specs = {}
    provenance = {}
    variants = []
    for group in args.groups:
        path = args.models / group
        directories = sorted(f.parent for f in path.glob("*/training.json"))
        require(directories, f"No members in {group}")
        for directory in directories:
            name = f"{group}/{directory.name}"
            specs[name] = record(directory)
            variants.append((name, directory))
    if not dev:
        require(lock["models"] == specs, "Weights or training receipts do not match")
        require(bool(args.warm) == ("v23" in lock["readers"]), "Original reader missing")
        require(bool(args.legacy) == bool(lock["legacy"]), "Legacy setting changed")
    legacy = None
    if args.legacy:
        from legacy import MEMBERS, replay

        ix, score = replay(panel, args.manifest, args.legacy)
        np.savez_compressed(output / "legacy.npz", ids=panel.key[ix[1::2], 0], scores=score)
        legacy = dict(members=MEMBERS, scores=digest(output / "legacy.npz"))
    if args.warm:
        net = Visual(ARMS["rgb"])
        net.initialize(args.warm)
        prior = predict(net.cuda().to(memory_format=torch.channels_last), panel, "cuda")
        score = np.clip(prior, -10.0, 10.0) - np.array(V23_CUTS)[panel.heads]
        original = args.models / "matched" / "v23-dev.npz"
        provenance["v23"] = emit(output, panel, "v23", score, original if dev else None)
        del net
    size = 128
    for name, directory in sorted(variants, key=lambda pair: specs[pair[0]]["side"]):
        if specs[name]["side"] != size:
            size = specs[name]["side"]
            expected = panel.digest
            del panel
            panel = samples(args.manifest, args.geometry, args.split, streams=STREAMS, side=size)
            require(panel.digest == expected, "Different observations across resolutions")
        folder = output / name.split("/")[0]
        folder.mkdir(exist_ok=True)
        net = restore(directory / "reader.pt", "cuda")
        score = predict(net, panel, "cuda")
        provenance[name] = emit(output, panel, name, score, directory / "dev.npz" if dev else None)
        provenance[name]["aux"] = measure(net, panel, name, output)
        print(name, "replay delta", provenance[name]["real_replay_max_abs"], flush=True)
        del net
    save(
        output / "receipt.json",
        dict(
            panel=panel.digest,
            split=args.split,
            audit=digest(args.audit),
            groups=args.groups,
            scores=provenance,
            legacy=legacy,
            models=specs,
            commitment=args.commitment,
            torch=str(torch.__version__),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "geometry", "audit", "models", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--warm", type=Path)
    cli.add_argument(
        "--legacy", type=Path, help="Optional folder for the older three-network endpoint replay"
    )
    cli.add_argument("--groups", nargs="+", default=["matched"])
    cli.add_argument("--split", choices=["dev", "test", "prospective"], required=True)
    cli.add_argument("--lock", type=Path)
    cli.add_argument("--commitment")
    args = cli.parse_args()
    if args.split != "dev" and not (args.lock and args.commitment):
        cli.error("Supply --lock and its precommitted SHA-256 for held analyses")
    infer(args)
