"""Export a private blind benchmark and re-score arbitrary image readers.

Labels and pairing keys stay in a separate file. Never commit either output,
the images, or the returned per-image predictions. Running the benchmark
requires no simulator, policy, model ID, episode order or image source label.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import secrets
from zipfile import ZipFile

import numpy as np
from PIL import Image

from cohorts import digest, load, require, save
from samples import HEADS, samples


def encode(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def export(args):
    require(
        not args.out.resolve().is_relative_to(Path(__file__).resolve().parents[1]), "Use a private volume"
    )
    require(digest(args.lock) == args.commitment, "Wrong scoring lock")
    lock = load(args.lock)
    roots = load(args.manifest / "roots.json")
    require(
        digest(Path(roots["prospective"]) / "cohort-lock.json") == lock["prospective_assignment"],
        "Wrong prospective panel",
    )
    args.out.mkdir(parents=True, exist_ok=False)
    cases = []
    images = []
    for split in ("test", "prospective"):
        panel = samples(args.manifest, args.geometry, split)
        ix = np.flatnonzero(panel.key[:, 5] >= 0)
        for i in ix:
            case, task, _, stream, _, before = map(int, panel.key[i])
            require(stream == 0, "Expected an execution image")
            r = panel.index[case]
            truth = panel.y[i, : len(HEADS[task])].tolist()
            cases.append([case, task, before, split, r["model"], r["suite"], truth])
        images.append(panel.pixels[ix].copy())
        del panel
    pixels = np.concatenate(images)
    del images
    require(len(cases) == len(pixels) == 2500, "Missing or duplicate tails")
    blind = args.out / "queries.zip"
    key = {}
    queries = []
    order = list(range(len(pixels)))
    secrets.SystemRandom().shuffle(order)
    with ZipFile(blind, "x") as z:
        for i in order:
            tag = secrets.token_hex(16)
            require(tag not in key, "Duplicate ID")
            key[tag] = cases[i]
            queries.append(dict(id=tag, task=cases[i][1], question_ids=list(HEADS[cases[i][1]])))
            # Constant ZIP timestamps prevent leaking the collection order.
            from zipfile import ZipInfo

            for name, frame in zip(("previous", "current"), pixels[i], strict=True):
                z.writestr(ZipInfo(f"{tag}/{name}.png"), encode(frame))
        z.writestr("queries.json", json.dumps(queries))
        z.writestr("questions.json", Path(__file__).with_name("questions.json").read_bytes())
    with ZipFile(blind) as z:
        require(z.testzip() is None, "Corrupt blind archive")
        for row, i in zip(queries, order, strict=True):
            for name, raw in zip(("previous", "current"), pixels[i], strict=True):
                with Image.open(io.BytesIO(z.read(row["id"] + "/" + name + ".png"))) as img:
                    require(np.array_equal(np.asarray(img), raw), "Nonidentical PNG")
    save(args.out / "private-key.json", dict(lock=args.commitment, archive=digest(blind), lookup=key))
    print("Verified", len(queries), "blind queries with two lossless RGB inputs each")


def run(args):
    import torch
    from predict import GoalReader

    torch.set_num_threads(3)
    if args.reader == "hardq":
        from predict_qwen import HardQReader

        require(args.base is not None and args.device == "cuda", "Set --base and --device cuda")
        model = HardQReader(args.models, args.base, args.lock, args.commitment)
    else:
        model = GoalReader(args.models, args.lock, args.commitment, args.device)
    with ZipFile(args.queries) as z, args.out.open("x", encoding="utf-8") as out:
        rows = json.loads(z.read("queries.json"))
        for start in range(0, len(rows), 64):
            batch = rows[start : start + 64]
            images, heads = [], []
            for r in batch:
                q = HEADS[r["task"]]
                require(list(q) == r["question_ids"], "Question mismatch")
                heads.append([*q] + [0] * (2 - len(q)))
                pair = []
                for name in ("previous", "current"):
                    with Image.open(io.BytesIO(z.read(r["id"] + "/" + name + ".png"))) as img:
                        require(img.size == (128, 128) and img.mode == "RGB", "Image format")
                        pair.append(np.array(img))
                images.append(pair)
            if args.reader == "combined":
                scores = model.margins(np.asarray(images), np.asarray(heads))
            else:
                scores = [
                    model.read(r["task"], x[1])["raw_margins"] for r, x in zip(batch, images, strict=True)
                ]
            for r, s in zip(batch, scores, strict=True):
                value = np.asarray(s)[: len(r["question_ids"])].tolist()
                print(json.dumps(dict(id=r["id"], margins=value), allow_nan=False), file=out)
    print("Predicted", len(rows), "images")


def read_predictions(path, lookup):
    pred = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            obj = json.loads(line)
            tag = obj["id"]
            require(tag in lookup and tag not in pred, "Unexpected or repeated ID")
            n = len(lookup[tag][-1])
            x = np.asarray(obj["margins"])
            require(
                x.dtype.kind in "iuf" and x.shape == (n,) and np.isfinite(x).all(),
                "Expected a finite margin per question",
            )
            pred[tag] = x > 0
    require(set(pred) == set(lookup), "Reader did not return every query")
    return pred


def score(key, predictions):
    episodes = {}
    for tag, (case, task, offset, split, policy, suite, truth) in key.items():
        record = episodes.setdefault(case, {})
        require(offset not in record, "Duplicate position")
        record[offset] = (split, task, policy, suite, truth, predictions[tag])
    result = {}
    for episode in episodes.values():
        require(set(episode) == set(range(5)), "Missing ending")
        split, task, policy, suite = episode[0][:4]
        require(all(row[:4] == episode[0][:4] for row in episode.values()), "Mixed episode")
        success = int(all(episode[0][4]))
        require(not any(all(episode[i][4]) for i in range(1, 5)), "Earlier success")
        goal = [int(np.all(episode[k][5])) for k in range(5)]
        for field in ("all", "policy/" + policy, "suite/" + suite, "task/" + str(task)):
            d = result.setdefault(split, {}).setdefault(
                field,
                dict(
                    pair=[[0, 0], [0, 0]],
                    terminal=[[0, 0], [0, 0]],
                    questions=[[0, 0], [0, 0]],
                    correct_first=0,
                    episodes=0,
                ),
            )
            d["episodes"] += 1
            d["terminal"][success][goal[0]] += 1
            if success:
                d["pair"][goal[1]][goal[0]] += 1
                d["correct_first"] += int(goal[0] == 1 and sum(goal[1:]) == 0)
            for *_, y, answer in episode.values():
                for valid, yes in zip(y, answer, strict=True):
                    d["questions"][valid][int(yes)] += 1
    return result


def grade(args):
    key = load(args.key)
    require(key["archive"] == digest(args.queries), "Unexpected query archive")
    given = read_predictions(args.predictions, key["lookup"])
    groups = score(key["lookup"], given)
    save(args.out, dict(lock=key["lock"], results=groups))
    for split in groups:
        print(split, groups[split]["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(required=True)
    for name, func, files in (
        ("export", export, ("manifest", "geometry", "lock")),
        ("run", run, ("queries", "models", "lock")),
        ("grade", grade, ("queries", "key", "predictions")),
    ):
        c = cmd.add_parser(name)
        c.set_defaults(command=func)
        for field in (*files, "out"):
            c.add_argument("--" + field, required=True, type=Path)
        if name != "grade":
            c.add_argument("--commitment", required=True)
        if name == "run":
            c.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
            c.add_argument("--reader", choices=("combined", "hardq"), default="combined")
            c.add_argument("--base", type=Path)
    options = p.parse_args()
    options.command(options)
