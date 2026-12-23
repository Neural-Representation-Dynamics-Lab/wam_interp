"""Optional replay of the two independent public paired tests.

Use local benchmark snapshots and RoboJudge-9B. Only public Rapidata MP4 files
can be fetched, and only with explicit --fetch-rapid. Video paths never enter
the chat text. The primary measurement weights each eligible input equally.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import io
from itertools import product
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean
import tempfile
import time
from urllib.parse import urlsplit

from replay_robojudge import checked, dialog, predict, templates

RP = "cebe51dac746d7d8001986948e6aa90725e20daa"
RAPID = "5320c25548ae6bc560a9e50b7c3e08157c2dd5e3"
RP_METADATA = "a20ea34d580be63d498d537e8a89d85c69a9cea6cef08473fcb3e0aee0f23b96"
RAPID_METADATA = "0a1a2db65fea6fe0cd87f7833dfe7c7fe8576e59369c0b977eee87b6664d44b9"
VOTES = [f"weighted_results_video{side}_instruction_following" for side in (1, 2)]
COLUMNS = ["prompt", "prompt_tags", "video1", "video2", "model1", "model2", *VOTES]
LAWS = ["contact", "persistence", "solidity", "robot_deformation", "object_deformation"]


def key(revision, name):
    return sha256((revision + "|" + name).encode()).hexdigest()


def physical(root):
    contents = checked(root / "annotations_891.csv", RP_METADATA)
    clips = {}
    groups = defaultdict(lambda: [[], []])
    for r in csv.DictReader(io.StringIO(contents.decode("utf-8-sig"))):
        name = r["video_id"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or ".." in name:
            raise ValueError("Invalid video identifier")
        filename = "videos/" + name + ".mp4"
        tag = key(RP, filename)
        clips[tag] = (root / filename, None, None)
        if r["generator"] == "ground_truth" or r["agent_mismatch"] != "0":
            continue
        if r["cps_unsure"] == "1" or r["robot_unsure"] == "1" or any(not r[k] for k in LAWS):
            continue
        violation = int(any(r[k] == "1" for k in LAWS))
        groups[r["dataset"], r["clip"]][violation].append(tag)
    if len(clips) != 891:
        raise ValueError("Expected all 891 RP-Bench rows")
    # An unflagged clip should have the higher physical-adherence score.
    pairs = {k: [(a, b, 1.) for a, b in product(*v)] for k, v in groups.items() if all(v)}
    return clips, pairs


def rapid_rows(root):
    import pyarrow.parquet as pq
    data = []
    for j in range(81):
        path = root / "data" / f"train-{j:05}.parquet"
        data.extend(pq.read_table(path, columns=COLUMNS).to_pylist())
    return data


def preferences(rows, cache):
    record = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if sha256(record).hexdigest() != RAPID_METADATA:
        raise ValueError("Unexpected metadata projection or ordering")
    clips, edges = {}, {}
    neighbors = defaultdict(set)
    for row in rows:
        ids = []
        for side in (1, 2):
            link = row[f"video{side}"]
            u = urlsplit(link)
            if u.scheme != "https" or u.netloc != "assets.rapidata.ai" or not u.path.endswith(".mp4"):
                raise ValueError("Unexpected public video location")
            k = key(RAPID, link)
            item = (cache / (k + ".mp4"), row["prompt"], link)
            if clips.setdefault(k, item) != item:
                raise ValueError("Conflicting instructions for the same video")
            ids.append(k)
        a, b = ids
        edge = tuple(sorted(ids))
        if a == b or edge in edges:
            raise ValueError("Duplicate vote pair")
        x, y = (float(row[v]) for v in VOTES)
        if min(x, y) < 0 or x + y <= 0 or not math.isfinite(x + y):
            raise ValueError("Invalid aggregate vote weights")
        edges[edge] = (a, b, x / (x + y))
        neighbors[a].add(b)
        neighbors[b].add(a)
    # Components separate two inputs with the same instruction string.
    groups = defaultdict(list)
    component = {a: frozenset({a} | v) for a, v in neighbors.items()}
    for a, b, score in edges.values():
        if component[a] != component[b]:
            raise ValueError("Incomplete pair group")
        groups[min(component[a])].append((a, b, score))
    if (len(clips), len(groups), len(edges)) != (3256, 126, 40455):
        raise ValueError("Unexpected Rapidata release")
    return clips, groups


def summarize(groups, estimates):
    results = []
    count = skipped = 0
    for group in groups.values():
        rows = []
        for left, right, vote in group:
            a, b = estimates[left], estimates[right]
            if a is None or b is None:
                skipped += 1
                rows.append((.5, .5))
                continue
            rows.append(tuple(vote if x > y else 1 - vote if x < y else .5
                              for x, y in zip(a, b, strict=True)))
        if rows:
            results.append([fmean(x) for x in zip(*rows, strict=True)])
            count += len(rows)
    if not results:
        raise ValueError("No paired inputs")
    hard, soft = (fmean(x) for x in zip(*results, strict=True))
    return dict(groups=len(results), pairs=count, unscored=skipped,
                greedy=hard, expectation=soft, difference=soft - hard)


def video(path, url, allow_fetch):
    if path.is_file():
        return
    if not allow_fetch or not url:
        raise FileNotFoundError(path)
    import requests
    path.parent.mkdir(parents=True, exist_ok=True)
    limit = 160 * 1024 * 1024
    for i in range(5):
        with requests.get(url, stream=True, timeout=(15, 60), allow_redirects=False) as response:
            if response.status_code == 429:
                delay = response.headers.get("Retry-After", "60")
                time.sleep(int(delay) if delay.isdecimal() else 60)
                continue
            if response.status_code != 200:
                raise ValueError(f"Cannot retrieve clip, HTTP {response.status_code}")
            with tempfile.TemporaryDirectory(dir=path.parent) as folder:
                temp = Path(folder) / path.name
                with temp.open("wb") as dest:
                    for block in response.iter_content(1 << 20):
                        if dest.tell() + len(block) > limit:
                            raise ValueError("Video exceeds file size limit")
                        dest.write(block)
                n = int(response.headers.get("Content-Length", 0))
                if n and n != temp.stat().st_size:
                    raise ValueError("Truncated video")
                with temp.open("rb") as fp:
                    if b"ftyp" not in fp.read(50):
                        raise ValueError("Expected an MP4 container")
                temp.replace(path)
                return
    raise ValueError("Rate limit persisted. Retry later.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("rp", "rapid"))
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--inference", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("rapid-media"))
    parser.add_argument("--fetch-rapid", action="store_true", help="Download missing public MP4s")
    parser.add_argument("--check-index", action="store_true", help="Read metadata only")
    args = parser.parse_args()
    if args.study == "rp":
        clips, groups = physical(args.benchmark)
        axis = "PA"
    else:
        rows = rapid_rows(args.benchmark)
        clips, groups = preferences(rows, args.cache)
        axis = "IA"
    print(len(clips), "videos,", len(groups), "groups,", sum(map(len, groups.values())), "pairs")
    if args.check_index:
        return
    if not args.model or not args.inference:
        parser.error("GPU runs need --model and --inference")
    cfg = templates(args.inference)
    keys = sorted(clips)
    for k in keys:
        path, _, url = clips[k]
        video(path, url, args.fetch_rapid)
    os.environ["FORCE_QWENVL_VIDEO_READER"] = "decord"
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa", use_kernels=False,
    ).eval()
    estimates = {}
    for start in range(0, len(keys), 16):
        ids = keys[start:start + 16]
        prompts = [dialog(cfg, axis, (str(clips[i][0]), clips[i][1])) for i in ids]
        out = predict(processor, model, prompts, axis)
        estimates.update(zip(ids, out, strict=True))
        if start % 80 == 0:
            print(len(estimates), "processed", flush=True)
    print(json.dumps(summarize(groups, estimates), indent=2, allow_nan=False))
    if args.study == "rapid" and all(v is not None for v in estimates.values()):
        from preference_match import inputs, analyze
        print(json.dumps(analyze(inputs(rows, groups, estimates)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
