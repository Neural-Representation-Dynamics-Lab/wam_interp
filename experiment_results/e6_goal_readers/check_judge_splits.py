"""Check canonical RoboJudge splits using public file metadata.

The data repository contains assets from multiple splits. Only the paths
actually indexed in the two canonical training manifests count as training.
The optional network operation requests metadata for those public paths.
It sends no observations, scores or model outputs.
"""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import time

from replay_robojudge import PREFIX, checked, manifest
from rewardbench import check

REPO = "HuggingFriends/RoboJudge-Train"
REV = "7ba7a753d5c4644bbcc0a926cc1e7a46678aa54b"
SOURCES = {
    "pa": ("train/physical_adherence.json", "def35bf16596a175a370268743a726d538b40a561b14ee0390cdbd969831d738"),
    "ia": ("train/instruction_alignment.json", "f43491bbcd9abee88135715bc040af9ebc9fcbec38ea317fa7bc3a167b93d582"),
    "test": ("test/final800.jsonl", "65315b722a3dff92d88e370e351d4518f0ca6ab42d74e4fd69bee50047e66bef"),
}
TRAIN = "e3837fb80de804a01b349b71036a653a00c0807747ee5d2ea5cd69b0c0275cae"
TEST = "8570ea2c02bb6feb69fea86ee60cd914b320655eb881fed813c3833bea5d4298"


def lookup(rows):
    tree = sorted(rows)
    files = {}
    import requests

    api = f"https://huggingface.co/api/datasets/{REPO}/paths-info/{REV}"
    with requests.Session() as session:
        for i in range(0, len(tree), 40):
            paths = tree[i:i+40]
            for attempt in range(5):
                try:
                    response = session.post(api, data={"paths": paths}, timeout=45)
                    response.raise_for_status()
                    block = {r["path"]: r["lfs"]["oid"] for r in response.json()}
                    check(block.keys() == set(paths), "Incomplete metadata")
                    files.update(block)
                    break
                except requests.RequestException as error:
                    if attempt == 4:
                        raise
                    delay = 2**attempt
                    if error.response is not None and error.response.status_code == 429:
                        wait = error.response.headers.get("Retry-After", "")
                        delay = int(wait) if wait.isdigit() else 75
                    time.sleep(delay)
    return files


def check_release(data, directory, index, fetch=False):
    parts = {name: checked(directory/k, digest) for name, (k, digest) in SOURCES.items()}
    truth = {v["item_id"]: v for v in map(json.loads, parts["test"].splitlines())}
    trials = manifest(data)
    check(len(truth) == len(trials) == 800, "Benchmark size")
    paths, digests = [], []
    for record in trials:
        row = truth[record["item_id"]]
        for k, value in row.items():
            if k in ("video_url", "init_frame_url"):
                check(record[k].startswith(PREFIX), "Test URL format")
                check(value.split("/resolve/main/")[-1] == record[k][len(PREFIX):], "Different asset")
            else:
                check(record[k] == value, "Metadata discrepancy")
        path = record["video_url"][len(PREFIX):]
        paths.append(path)
        digests.append(sha256((data/path).read_bytes()).hexdigest())
    check(len(set(paths)) == 800 and sha256("\n".join(digests).encode()).hexdigest() == TEST,
          "Changed benchmark movie bytes or order")

    training = {}
    for key, n in (("pa", 12351), ("ia", 11520)):
        rows = json.loads(parts[key])
        check(len(rows) == n and all(len(r["videos"]) == 1 for r in rows), "Training manifest changed")
        training[key] = {r["videos"][0].removeprefix("data_root/") for r in rows}
    names = training["pa"] | training["ia"]
    check(len(names) == 12351 and names.isdisjoint(paths), "Unexpected path overlap")
    if index.exists():
        mapping = json.loads(index.read_bytes())
    else:
        check(fetch, "Supply the training file metadata cache or pass --fetch-hashes")
        mapping = lookup(names)
    raw = json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()
    check(mapping.keys() == names and sha256(raw).hexdigest() == TRAIN, "Changed training movie index")
    if not index.exists():
        with index.open("xb") as sink:
            sink.write(raw)
    hashes = set(mapping.values())
    exclude = [value in hashes for value in digests]
    check(len(hashes) == 12324 and sum(exclude) == 1, "Different training overlap")
    print("800 canonical labels and media references verified. One movie hash in the training lists.")
    return trials, exclude


def options(p):
    p.add_argument("--data", type=Path, required=True, help="Root of the RoboJudge-Bench snapshot")
    p.add_argument("--metadata", type=Path, required=True, help="The pinned robojudge_release directory")
    p.add_argument("--index", type=Path, required=True, help="Local cache outside the code checkout")
    p.add_argument("--fetch-hashes", action="store_true", help="Query public training file metadata if absent")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    options(parser)
    parser.add_argument("--check-colocation", action="store_true", help="Query the 800 public test assets too")
    args = parser.parse_args()
    test, _ = check_release(args.data, args.metadata, args.index, args.fetch_hashes)
    if args.check_colocation:
        files = lookup([r["video_url"][len(PREFIX):] for r in test])
        check(len(files) == 800 and all(sha256((args.data/k).read_bytes()).hexdigest() == v
                                      for k, v in files.items()), "Test asset set differs")
        print("800/800 test movies are hosted in the same public data repository.")
