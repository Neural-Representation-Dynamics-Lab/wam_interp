"""RoboRewardBench inputs, identity checks and dependence groups.

Use a local clone or the Hub test manifest. Only public test set metadata
enters here. The scorer receives the task and RGB, never the record or path.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

REPO = "teetone/RoboReward"
REV = "469b9af76e8539e8d2ac553b081307738fd92ca5"
META = "3901cea9a7981d2e2d9fde4225a4b2ff0ebf2f4af69fc96972a2cfbe557db0cd"
INDEX = "ed530c00a65e93c91a1a68e311e773501796a333a8165eb98f863b6d80c5f8c6"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(d):
    return json.dumps(d, sort_keys=True, separators=(",", ":")).encode()


def videos(index):
    """Canonical identity of all 2,831 records in the test tree."""
    blobs = {r["rfilename"][5:]: r["lfs"]["sha256"] for r in index
             if r["rfilename"].startswith("test/") and r["rfilename"].endswith(".mp4")}
    check(len(blobs) == 2831 and digest(encoded(blobs)) == INDEX, "Unexpected test release")
    check(len(set(blobs.values())) == 2551, "Unexpected distinct video count")
    return blobs


def family(name):
    if name.startswith("robo_arena/"):
        return name.split("/", 1)[1].split("_", 1)[0]
    return re.sub(r"(_attempt_\d+_score_\d+)?\.mp4$", "", name)


def records(metadata, blobs):
    """Keep all ratings. Tie together attempts, camera views and byte copies."""
    data = Path(metadata).read_bytes()
    check(digest(data) == META and digest(encoded(blobs)) == INDEX, "Unexpected test inputs")
    rows = []
    parent = {}

    def root(tag):
        while parent.setdefault(tag, tag) != tag:
            tag = parent[tag]
        return tag

    names = set()
    for line in data.splitlines():
        r = json.loads(line)
        name, text, target = r["file_name"], r["task"], r["reward"]
        check(name not in names and type(target) is int and 1 <= target <= 5, "Malformed record")
        names.add(name)
        sha = blobs[name]
        question = digest(encoded([sha, text]))
        tag = family(name)
        parent[root(sha)] = root(tag)
        rows.append(dict(id=question, video=sha, text=text, reference=target,
                         source=name.split("/")[0], group=tag))
    check(names == set(blobs), "Manifest does not match labels")
    for r in rows:
        r["group"] = root(r["group"])
    check(Counter(r["source"] for r in rows)["robo_arena"] == 1000, "Incorrect split")
    check(len({r["source"] for r in rows}) == 23, "Incorrect source count")
    return rows


def questions(rows):
    """A byte-identical movie with the same task is queried just once."""
    q = {}
    for r in rows:
        item = dict(id=r["id"], video=r["video"], task=r["text"])
        check(q.setdefault(r["id"], item) == item, "ID collision")
    check(len(q) == 2830, "Unexpected repeated input")
    return [q[k] for k in sorted(q)]


def from_tree(root):
    """Build the same input list from a pinned local dataset checkout."""
    test = Path(root) / "test"
    blobs = {str(p.relative_to(test).as_posix()): digest(p.read_bytes()) for p in test.rglob("*.mp4")}
    rows = records(test / "metadata.jsonl", blobs)
    files = {key: test / name for name, key in blobs.items()}
    return rows, files


def sample(file):
    """Count decoded frames first. Seek estimates can omit the last frame."""
    import av

    from r1_video import sample as frames

    with av.open(str(file)) as movie:
        movie.streams.video[0].thread_count = 1
        count = sum(1 for _ in movie.decode(video=0))
    return frames(file, count)
