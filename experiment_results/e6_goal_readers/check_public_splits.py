"""Optional check of exact file reuse in the pinned RoboReward release.

Provide the Hub API metadata JSON via --manifest, or request it explicitly
with --fetch-index. The check needs no video downloads or login.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import urllib.request

from rewardbench import REPO, REV, check, digest, videos


def exposure(data):
    check(data["sha"] == REV, "Unexpected dataset revision")
    blobs = videos(data["siblings"])
    result = {}
    groups = {}
    for subset in ("train", "val", "test"):
        names = sorted(r["lfs"]["sha256"] for r in data["siblings"]
                       if r["rfilename"].startswith(subset+"/") and r["rfilename"].endswith(".mp4"))
        groups[subset] = set(names)
        result[subset] = dict(clips=len(names), unique=len(set(names)), commitment=digest("\n".join(names).encode()))
    check(groups["test"] == set(blobs.values()), "Test manifest changed")
    for subset in ("train", "val"):
        result[subset]["test_intersection"] = len(groups["test"] & groups[subset])
    result["triple"] = len(groups["train"] & groups["val"] & groups["test"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--manifest", type=Path)
    group.add_argument("--fetch-index", action="store_true")
    args = p.parse_args()
    if args.fetch_index:
        url = f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}?blobs=true"
        with urllib.request.urlopen(url, timeout=120) as response:
            data = json.load(response)
    else:
        data = json.loads(args.manifest.read_bytes())
    summary = exposure(data)
    report = Path(__file__).resolve().parent / "numbers" / "reward-overlap.json"
    check(json.loads(report.read_bytes()) == summary, "Different comparison")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
