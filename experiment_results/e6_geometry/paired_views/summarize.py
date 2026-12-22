"""Aggregate the fixed-state views without publishing any individual outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/e6_geometry"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from appearance import DRAWS, SEED, matrix
from blind_panel import read_predictions
from cohorts import digest, load, require, save
from samples import HEADS

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "numbers"
SUITES = ("idb", "ood")
READERS = ("combined", "hardq")


def collect(manifest, frames, ids, rows):
    """Order is archived image, ordinary render, then Plus render."""
    checks = []
    for i in ids:
        source = SUITES.index(rows[i]["suite"])
        pair = []
        hashes = []
        for s in SUITES:
            f = frames / s / f"{i:05d}.npz"
            hashes.append(digest(f))
            with np.load(f, allow_pickle=False) as z:
                require(
                    str(z["receipt"]) == rows[i]["check"]
                    and str(z["source"]) == digest(HERE / "render.py"),
                    "Render source",
                )
                require(z["offsets"].tolist() == [5, 4, 1, 0], "Clock mismatch")
                pair.append({k: z[k] for k in z.files})
        a, b = pair
        n = pair[source]
        require(
            np.array_equal(a["truth"], b["truth"]) and np.array_equal(a["original"], b["original"]),
            "Reference changed",
        )
        require(np.array_equal(a["coordinates"], b["coordinates"]), "Different joint coordinates")
        pos = max(float(v["position"].max()) for v in pair)
        shown = float(np.abs(a["shown"] - b["shown"]).max())
        same = all(np.array_equal(v["cached"], v["truth"]) for v in pair)
        expected = n["truth"][-2:].all(1)
        require(not expected[0], "Unexpected success")
        truth = n["truth"][-2:]
        forward = n["forward"][-2:]
        delta = np.abs(n["frames"].astype(float) - n["original"]).mean(axis=(1, 2, 3))
        gap = np.abs(a["frames"].astype(float) - b["frames"]).mean(axis=(1, 2, 3))
        require(np.isfinite([pos, shown, *n["hand"], *delta, *gap]).all(), "Nonfinite error")
        checks.append(
            dict(
                files=hashes,
                success=expected[1],
                native_mae=delta,
                change=gap,
                position=pos,
                shown=shown,
                hand=n["hand"],
                cached=same,
                measured=expected,
                direct=forward.all(1),
                predicates=truth.size,
                flips=int((forward != truth).sum()),
            )
        )
    return {k: np.asarray([v[k] for v in checks]) for k in checks[0]}


def limits(values):
    return dict(count=int(values.size), mean=float(values.mean()), maximum=float(values.max()))


def report(v, mask):
    s = v["success"] & mask
    f = v["direct"][mask]
    return dict(
        attempts=int(mask.sum()),
        successes=int(s.sum()),
        native_image_mae=limits(v["native_mae"][mask]),
        cross_image_mae=limits(v["change"][mask]),
        exact_native_images=int((v["native_mae"][mask] == 0).sum()),
        changed_images=int((v["change"][mask] > 0).sum()),
        position_max_m=float(v["position"][mask].max()),
        hand_error_m=limits(v["hand"][mask]),
        shown_max_m=float(v["shown"][mask].max()),
        labels_agree=int(v["cached"][mask].sum()),
        direct_predicate_flips=int(v["flips"][mask].sum()),
        predicate_count=int(v["predicates"][mask].sum()),
        observed_vs_forward=matrix(np.stack([v["measured"][mask], f], axis=-1).reshape(-1, 2)),
        direct_pair=matrix(v["direct"][s]),
        direct_yes_on_timeout=int(v["direct"][mask & ~s, 1].sum()),
    )


def summarize(v, mask, yes, source):
    prev, end = yes[:, :, 0], yes[:, :, 1]
    success = mask & v["success"]
    timeout = mask & ~v["success"]
    hit = end & ~prev
    native = yes[np.arange(len(source)), 1 + source]
    return dict(
        attempts=int(mask.sum()),
        successes=int(success.sum()),
        archived_pair=matrix(yes[success, 0]),
        ordinary_pair=matrix(yes[success, 1]),
        plus_pair=matrix(yes[success, 2]),
        exact=matrix(hit[success, 1:]),
        timeout=matrix(end[timeout, 1:]),
        archived_vs_native=matrix(np.stack([yes[mask, 0], native[mask]], axis=-1).reshape(-1, 2)),
        archived_vs_native_exact=matrix(
            np.stack([hit[success, 0], (native[success, 1] & ~native[success, 0])], axis=1)
        ),
    )


def interval(v, mask, yes, grouped):
    success = v["success"] & mask
    hits = yes[:, :, 1] & ~yes[:, :, 0]
    delta = hits[:, 2].astype(int) - hits[:, 1].astype(int)
    blocks = np.stack(
        [
            np.bincount(grouped[success], minlength=30),
            np.bincount(grouped[success], weights=delta[success], minlength=30).astype(int),
        ],
        -1,
    )
    rng = np.random.default_rng(SEED)
    ix = rng.integers(3, size=(DRAWS, 10, 3)) + 3 * np.arange(10)[None, :, None]
    n, d = blocks[ix.reshape(DRAWS, -1)].sum(1).T
    good = n > 0
    return dict(
        blocks=blocks.reshape(10, 3, 2).tolist(),
        contributing=int((blocks[:, 0] > 0).sum()),
        usable=int(good.sum()),
        interval=np.quantile(d[good] / n[good], [0.025, 0.975]).tolist() if good.any() else None,
    )


def check_blind(folder, reader, ids, values, rows, lock):
    key = load(folder / "private-key.json")
    require(key["lock"] == lock, "Wrong blind panel")
    lookup = key["lookup"]
    calls = read_predictions(folder / (reader + ".jsonl"), lookup)
    names = {(e[0], e[2]): name for name, e in lookup.items() if e[3] == "prospective"}
    n = changed = 0
    for j, i in enumerate(ids):
        count = len(HEADS[rows[i]["task"]])
        for offset in (0, 1):
            x = calls[names[i, offset]]
            y = values[j, 0, 1 - offset, :count] > 0
            require(len(x) == len(y), "Missing question")
            changed += int((y != x).sum())
            n += count
    return dict(questions=n, changed=changed)


def main(args):
    path = args.manifest / "index.json"
    require(digest(path) == load(DATA / "full_targets.json")["manifest"], "Wrong manifest")
    rows = load(path)
    ids = [i for i, r in enumerate(rows) if r["split"] == "prospective"]
    require(len(ids) == 300, "Panel size")
    lock = digest(DATA / "lock.json")
    v = collect(args.manifest, args.frames, ids, rows)
    source = np.array([SUITES.index(rows[i]["suite"]) for i in ids])
    grouped = np.array([3 * rows[i]["task"] + rows[i]["slot"] for i in ids])
    styles = {rows[i]["start"]: rows[i]["setting"] for i in ids if rows[i]["suite"] == "ood"}
    category = np.array([styles[rows[i]["start"]] for i in ids])
    require(len(styles) == 30 and len(set(category)) == 3, "Appearance pairing")
    geometry = (v["position"] < 1e-6) & (v["shown"] < 1e-6) & v["cached"]
    pixels = (v["native_mae"] <= 1).all(1)
    accepted = geometry & pixels
    result = dict(
        commitment=lock,
        post_hoc=True,
        draws=DRAWS,
        seed=SEED,
        sources={name: digest(HERE / name) for name in ("DESIGN.md", "render.py", "score.py")},
        audit=report(v, np.ones(len(source), bool)),
        by_source={},
        readers={},
    )
    for k, suite in enumerate(SUITES):
        sel = source == k
        require(np.all(np.bincount(grouped[sel], minlength=30) == 5), "Missing start")
        result["by_source"][suite] = dict(
            **report(v, sel),
            geometry=int((geometry & sel).sum()),
            pixels=int((pixels & sel).sum()),
            qualified=int((accepted & sel).sum()),
        )
    print("All", result["audit"], flush=True)
    for name in READERS:
        score_file = args.scores / (name + ".npz")
        with np.load(score_file, allow_pickle=False) as z:
            require(
                str(z["reader"]) == name and str(z["source"]) == digest(HERE / "score.py"), "Reader changed"
            )
            require(
                str(z["lock"]) == lock and str(z["manifest"]) == digest(path), "Lock or manifest changed"
            )
            require(
                np.array_equal(z["ids"], ids) and np.array_equal(z["files"], v["files"]),
                "Image order mismatch",
            )
            vals = z["scores"]
            device = str(z["device"])
        require(vals.shape == (300, 3, 2, 2) and np.isfinite(vals).all(), "Incomplete decisions")
        valid = np.array([[True, len(HEADS[rows[i]["task"]]) == 2] for i in ids])
        yes = ((vals > 0) | ~valid[:, None, None, :]).all(-1)
        record = dict(device=device, original=check_blind(args.blind, name, ids, vals, rows, lock))
        for k, suite in enumerate(SUITES):
            select = source == k
            cohorts = {"all": select, "qualified": select & accepted}
            stats = {}
            for label, mask in cohorts.items():
                stats[label] = {**summarize(v, mask, yes, source), **interval(v, mask, yes, grouped)}
            stats["styles"] = {
                str(c): summarize(v, select & (category == c), yes, source) for c in sorted(set(category))
            }
            record[suite] = stats
            print(
                name,
                suite,
                record["original"],
                stats["all"]["exact"],
                stats["all"]["interval"],
                stats["qualified"]["exact"],
                flush=True,
            )
        result["readers"][name] = record
    save(args.out, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest", "frames", "scores", "blind", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    main(p.parse_args())
